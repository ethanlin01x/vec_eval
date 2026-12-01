"""End-to-end unit & integration tests for data pipelines, CPU/Memory monitor, workloads, and reporter."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from vec_eval.adapters.base import DocumentRecord, SearchHit, VectorDBAdapter
from vec_eval.adapters.sharded_router import ShardedAdapter
from vec_eval.data.augment_prod import run_prod_augmentation
from vec_eval.data.ground_truth import build_exact_ground_truth
from vec_eval.metrics.monitor import (
    ResourceMonitor,
    ResourceSample,
    parse_k8s_cpu_to_cores,
    parse_memory_to_gib,
)
from vec_eval.reports.reporter import generate_comparison_report
from vec_eval.reports.sharding_reporter import generate_sharding_report
from vec_eval.workloads.ingestion import run_a1_bulk_load, run_a2_incremental, run_a3_freshness
from vec_eval.workloads.retrieval import (
    load_query_bundle,
    run_b1_ann_pareto,
    run_b2_fts,
    run_b3_filtered,
    run_b4_concurrency_and_mixed,
)
from vec_eval.workloads.sharding import run_s3_hot_tenant_burst, run_s5_cross_shard_consistency


class InMemoryAdapter(VectorDBAdapter):
    """Lightweight reference adapter for testing all workloads end-to-end."""

    name = "inmemory"

    def __init__(self) -> None:
        self.docs: dict[str, DocumentRecord] = {}
        self._lock = threading.RLock()

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def reset_schema(
        self, dims: int, create_indexes_first: bool = False, quantization: str = "fp32"
    ) -> None:
        with self._lock:
            self.docs.clear()

    def bulk_insert(self, docs: Sequence[DocumentRecord]) -> None:
        with self._lock:
            for d in docs:
                self.docs[d.doc_id] = d

    def create_indexes(self, quantization: str = "fp32") -> dict[str, float]:
        return {"meta_index_sec": 0.01, "fts_index_sec": 0.02, "ann_index_sec": 0.05}

    def wait_until_searchable(
        self, expected_count: int | None = None, timeout_sec: float = 60.0
    ) -> float:
        return 0.0

    def upsert(self, docs: Sequence[DocumentRecord]) -> None:
        self.bulk_insert(docs)

    def delete(self, doc_ids: Sequence[str]) -> None:
        with self._lock:
            for did in doc_ids:
                self.docs.pop(did, None)

    def _matches(self, d: DocumentRecord, filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        if "status" in filters and d.status != filters["status"]:
            return False
        if "category" in filters and d.category != filters["category"]:
            return False
        if "category_in" in filters and d.category not in filters["category_in"]:
            return False
        if "tenant_id" in filters and d.tenant_id != filters["tenant_id"]:
            return False
        return True

    def search_ann(
        self,
        vector: Sequence[float],
        k: int,
        effort: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        q = np.asarray(vector, dtype=np.float32)
        with self._lock:
            snapshot = list(self.docs.values())
        scored: list[SearchHit] = []
        for d in snapshot:
            if not self._matches(d, filters):
                continue
            v = np.asarray(d.embedding, dtype=np.float32)
            score = float(np.dot(q, v))
            scored.append(SearchHit(doc_id=d.doc_id, score=score))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def search_fts(
        self,
        query_text: str,
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        tokens = [t.lower() for t in query_text.split() if t]
        with self._lock:
            snapshot = list(self.docs.values())
        scored: list[SearchHit] = []
        for d in snapshot:
            if not self._matches(d, filters):
                continue
            low = d.text.lower()
            hits = sum(1 for t in tokens if t in low)
            if hits > 0:
                scored.append(SearchHit(doc_id=d.doc_id, score=float(hits)))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def get_storage_stats(self) -> dict[str, Any]:
        return {"total_bytes": len(self.docs) * 4096, "total_gib": round(len(self.docs) * 4096 / (1024**3), 6)}

    def run_maintenance(self) -> dict[str, float]:
        return {"maintenance_sec": 0.01}


def _make_sample_csv(path: Path, n_rows: int = 80, dims: int = 64) -> None:
    rng = np.random.default_rng(123)
    rows = []
    for i in range(n_rows):
        vec = rng.normal(0.0, 1.0, size=dims).astype(np.float32)
        vec /= np.linalg.norm(vec)
        text = (
            f"這是第 {i} 筆系統文件，包含向量檢索與全文搜尋測試。 "
            f"ServiceModule_{i % 7} handles latency monitoring and Kubernetes deployment."
        )
        rows.append(
            {
                "chunk_content": text,
                "chunk_embedding": json.dumps([round(float(x), 5) for x in vec]),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_resource_monitor_parsers_and_summary(tmp_path: Path) -> None:
    assert abs(parse_memory_to_gib("4GiB") - 4.0) < 1e-6
    assert abs(parse_memory_to_gib("2048Mi") - 2.0) < 1e-6
    assert abs(parse_memory_to_gib("1048576Ki") - 1.0) < 1e-6
    assert abs(parse_k8s_cpu_to_cores("1500m") - 1.5) < 1e-6
    assert abs(parse_k8s_cpu_to_cores("2") - 2.0) < 1e-6

    mon = ResourceMonitor(mode="noop", db_name="mongodb", output_dir=tmp_path)
    samples = [
        ResourceSample(
            timestamp=1.0,
            phase="test",
            cpu_cores_total=2.1,
            mem_gib_total=8.0,
            containers={
                "vec-eval-mongod": {"cpu_cores": 0.6, "mem_gib": 2.0},
                "vec-eval-mongot": {"cpu_cores": 1.5, "mem_gib": 6.0},
            },
        ),
        ResourceSample(
            timestamp=2.0,
            phase="test",
            cpu_cores_total=3.4,
            mem_gib_total=12.0,
            containers={
                "vec-eval-mongod": {"cpu_cores": 1.0, "mem_gib": 3.0},
                "vec-eval-mongot": {"cpu_cores": 2.4, "mem_gib": 9.0},
            },
        ),
    ]
    summary = mon.summarize(samples, duration_sec=2.0)
    assert summary["samples"] == 2
    assert summary["cpu_cores_max"] == 3.4
    assert summary["mem_gib_max"] == 12.0
    assert summary["mem_pct_of_limit_max"] == 75.0
    assert summary["per_container_peak"]["vec-eval-mongot"]["mem_gib_max"] == 9.0


def test_full_track2_augmentation_gt_workloads_and_report(tmp_path: Path) -> None:
    dims = 64
    csv_path = tmp_path / "prod.csv"
    _make_sample_csv(csv_path, n_rows=80, dims=dims)

    out_dir = tmp_path / "processed"
    cfg = {
        "input": {
            "csv_path": str(csv_path),
            "content_column": "chunk_content",
            "embedding_column": "chunk_embedding",
            "expected_dims": dims,
        },
        "output": {
            "dir": str(out_dir),
            "raw_10k_parquet": str(out_dir / "docs_10k.parquet"),
            "aug_1m_parquet": str(out_dir / "docs_aug.parquet"),
            "queries_10k_parquet": str(out_dir / "queries_10k.parquet"),
            "queries_1m_parquet": str(out_dir / "queries_aug.parquet"),
            "validation_report": str(out_dir / "augmentation_report.json"),
        },
        "augmentation": {
            "seed": 42,
            "target_total_docs": 240,
            "knn_neighbors": 5,
            "mixup_alpha_min": 0.15,
            "mixup_alpha_max": 0.85,
            "gaussian_noise_std": 0.015,
            "recombine_segments_min": 2,
            "recombine_segments_max": 3,
            "num_queries": 30,
        },
        "metadata_synthesis": {
            "seed": 42,
            "status_active_ratio": 0.50,
            "num_categories": 10,
            "num_tenants": 50,
            "tenant_zipf_exponent": 1.05,
            "time_span_days": 365,
            "start_date": "2025-01-01T00:00:00Z",
        },
    }
    cfg_path = tmp_path / "dataset.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # 1. Run Track 2 augmentation
    aug_report = run_prod_augmentation(cfg_path, batch_size=80)
    assert aug_report["base_docs"] == 80
    assert aug_report["target_total_docs"] == 240
    assert aug_report["augmented_geometry"]["exact_duplicate_rate"] == 0.0
    assert pq.ParquetFile(out_dir / "docs_aug.parquet").metadata.num_rows == 240

    # 2. Build Exact KNN ground truth (unfiltered + 4 filters)
    gt_path = out_dir / "gt_aug.parquet"
    gt_stats = build_exact_ground_truth(
        out_dir / "docs_aug.parquet",
        out_dir / "queries_aug.parquet",
        gt_path,
        top_k=20,
        batch_size=100,
    )
    assert gt_stats["num_queries"] == 30
    assert "filter_50" in gt_stats["selectivity_actual"]

    # 3. Run all benchmark workloads against InMemoryAdapter
    adapter = InMemoryAdapter()
    mon = ResourceMonitor(mode="noop", db_name="inmemory", output_dir=tmp_path / "res_logs")
    a1 = run_a1_bulk_load(
        adapter, out_dir / "docs_aug.parquet", dims, "load_then_index", 100, "fp32", mon
    )
    assert a1["total_docs"] == 240

    a2 = run_a2_incremental(adapter, dims, total_ops=20, batch_sizes=[1, 5], monitor=mon)
    assert a2["batch_size_1"]["ops_done"] >= 1

    a3 = run_a3_freshness(
        adapter,
        dims,
        num_probes=3,
        bg_write_rates=[0],
        poll_interval_ms=10,
        timeout_sec=2.0,
        monitor=mon,
    )
    assert a3["bg_rate_0_dps"]["fts_timeout_count"] == 0
    assert a3["bg_rate_0_dps"]["ann_timeout_count"] == 0

    q_bundle = load_query_bundle(out_dir / "queries_aug.parquet", gt_path, limit=20)
    b1 = run_b1_ann_pareto(adapter, q_bundle, efforts=[20, 40], top_k_values=[10], warmup_queries=5, monitor=mon)
    assert b1["runs"][0]["recall_at_k"] == 1.0

    b2 = run_b2_fts(adapter, q_bundle, top_k_values=[10], warmup_queries=5, monitor=mon)
    assert b2["k_10"]["en"]["hit_rate"] > 0.0

    b3 = run_b3_filtered(adapter, q_bundle, ann_effort=40, k=10, monitor=mon)
    assert b3["ann_filtered"]["filter_50"]["recall_at_k"] == 1.0

    b4 = run_b4_concurrency_and_mixed(
        adapter,
        q_bundle,
        dims=dims,
        ann_effort=40,
        concurrency_levels=[1, 2],
        mixed_concurrency=2,
        mixed_write_rate_dps=5,
        mixed_duration_sec=1,
        monitor=mon,
    )
    assert b4["ann_concurrency"]["c_2"]["latency"]["count"] == 20

    # 4. Generate Markdown report & charts
    run_res_dir = tmp_path / "results" / "run1"
    run_res_dir.mkdir(parents=True)
    summary = {
        "run_name": "test",
        "db": "inmemory",
        "quantization": "fp32",
        "phases": {"a1": a1, "a2": a2, "a3": a3, "b1": b1, "b2": b2, "b3": b3, "b4": b4},
    }
    (run_res_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    rep_path = generate_comparison_report(tmp_path / "results", tmp_path / "reports")
    assert rep_path.exists()
    content = rep_path.read_text(encoding="utf-8")
    assert "Ingestion Summary" in content
    assert "Time-to-Visibility" in content
    assert (tmp_path / "reports" / "charts" / "ann_pareto.png").exists()


def test_sharded_router_skew_monitor_and_sharding_report(tmp_path: Path) -> None:
    # 1. Verify multi-pod shard skew calculation in ResourceMonitor (grouping mongod + mongot per pod)
    mon = ResourceMonitor(mode="noop", db_name="mongodb", shard_count=2, output_dir=tmp_path)
    sample = ResourceSample(
        timestamp=1.0,
        phase="S3_test",
        cpu_cores_total=5.0,
        mem_gib_total=20.0,
        containers={
            "vec-eval-mongodb-0/mongod": {"cpu_cores": 1.0, "mem_gib": 3.0},
            "vec-eval-mongodb-0/mongot": {"cpu_cores": 3.0, "mem_gib": 11.0},
            "vec-eval-mongodb-1/mongod": {"cpu_cores": 0.4, "mem_gib": 2.0},
            "vec-eval-mongodb-1/mongot": {"cpu_cores": 0.6, "mem_gib": 4.0},
        },
    )
    mon_summary = mon.summarize([sample], duration_sec=1.0)
    assert mon_summary["shard_count_observed"] == 2
    assert mon_summary["per_shard_peak"]["vec-eval-mongodb-0"]["cpu_cores_max"] == 4.0
    assert mon_summary["per_shard_peak"]["vec-eval-mongodb-1"]["cpu_cores_max"] == 1.0
    assert mon_summary["shard_cpu_skew_max_over_mean"] == 1.6  # 4.0 / 2.5

    # 2. Prepare small dataset + exact GT
    dims = 32
    csv_path = tmp_path / "prod_s.csv"
    _make_sample_csv(csv_path, n_rows=60, dims=dims)
    out_dir = tmp_path / "proc_s"
    cfg = {
        "input": {
            "csv_path": str(csv_path),
            "content_column": "chunk_content",
            "embedding_column": "chunk_embedding",
            "expected_dims": dims,
        },
        "output": {
            "dir": str(out_dir),
            "raw_10k_parquet": str(out_dir / "docs_base.parquet"),
            "aug_1m_parquet": str(out_dir / "docs_aug.parquet"),
            "queries_10k_parquet": str(out_dir / "q_base.parquet"),
            "queries_1m_parquet": str(out_dir / "q_aug.parquet"),
            "validation_report": str(out_dir / "aug_rep.json"),
        },
        "augmentation": {
            "seed": 7,
            "target_total_docs": 180,
            "knn_neighbors": 5,
            "mixup_alpha_min": 0.15,
            "mixup_alpha_max": 0.85,
            "gaussian_noise_std": 0.015,
            "recombine_segments_min": 2,
            "recombine_segments_max": 3,
            "num_queries": 20,
        },
        "metadata_synthesis": {
            "seed": 7,
            "status_active_ratio": 0.50,
            "num_categories": 8,
            "num_tenants": 30,
            "tenant_zipf_exponent": 1.1,
            "time_span_days": 365,
            "start_date": "2025-01-01T00:00:00Z",
        },
    }
    cfg_path = tmp_path / "ds_s.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_prod_augmentation(cfg_path, batch_size=60)
    gt_path = out_dir / "gt_aug.parquet"
    build_exact_ground_truth(
        out_dir / "docs_aug.parquet", out_dir / "q_aug.parquet", gt_path, top_k=20, batch_size=60
    )
    q_bundle = load_query_bundle(out_dir / "q_aug.parquet", gt_path, limit=15)

    # 3. Run 1-shard baseline + 4-shard (doc_id & tenant_id) and verify S3, S5 & sharding report
    res_root = tmp_path / "sharded_results"
    for sc, route in [(1, "doc_id"), (4, "doc_id"), (4, "tenant_id")]:
        shards = [InMemoryAdapter() for _ in range(sc)]
        adapter = ShardedAdapter(name="inmemory", shards=shards, routing_strategy=route)
        adapter.connect()
        try:
            a1 = run_a1_bulk_load(
                adapter, out_dir / "docs_aug.parquet", dims, "load_then_index", 60, "fp32", mon
            )
            b1 = run_b1_ann_pareto(adapter, q_bundle, efforts=[20], top_k_values=[10], warmup_queries=2, monitor=mon)
            assert b1["runs"][0]["recall_at_k"] == 1.0
            s3 = run_s3_hot_tenant_burst(
                adapter, q_bundle, ann_effort=20, concurrency=2, hot_tenant_ratio=0.5, total_queries=20, monitor=mon
            )
            assert s3["shard_distribution"]["shard_count"] == sc
            s5 = run_s5_cross_shard_consistency(
                adapter, q_bundle, ann_effort=20, multipliers=[1.0, 1.5], monitor=mon
            )
            assert len(s5["ann_oversampling_sweep"]) == 2
            assert s5["ann_oversampling_sweep"][0]["recall_at_10"] == 1.0
        finally:
            adapter.close()

        rdir = res_root / f"run_s{sc}_{route}"
        rdir.mkdir(parents=True)
        (rdir / "summary.json").write_text(
            json.dumps(
                {
                    "run_name": "sharding_test",
                    "db": "inmemory",
                    "shard_count": sc,
                    "routing_strategy": route,
                    "quantization": "fp32",
                    "phases": {"a1": a1, "b1": b1, "s3": s3, "s5": s5},
                }
            ),
            encoding="utf-8",
        )

    rep_path = generate_sharding_report(res_root, tmp_path / "sharded_reports")
    assert rep_path.exists()
    rep_text = rep_path.read_text(encoding="utf-8")
    assert "Strong / Weak Scaling Overview" in rep_text
    assert "Routing Strategy & Hot-Tenant Skew" in rep_text
    assert (tmp_path / "sharded_reports" / "charts" / "sharding_scaling.png").exists()
    assert (tmp_path / "sharded_reports" / "charts" / "sharding_skew.png").exists()
