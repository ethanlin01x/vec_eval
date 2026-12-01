"""End-to-end tests for Phase 1 (A1-A4, B1-B4), Phase 2 Sharding (S3, S5), and both reporters."""

from __future__ import annotations

import json
from pathlib import Path

from tests.conftest import InMemoryAdapter, build_mini_dataset
from vec_eval.adapters.sharded_router import ShardedAdapter
from vec_eval.metrics.monitor import ResourceMonitor
from vec_eval.reports.reporter import generate_comparison_report
from vec_eval.reports.sharding_reporter import generate_sharding_report
from vec_eval.workloads.ingestion import (
    run_a1_bulk_load,
    run_a2_incremental,
    run_a3_freshness,
    run_a4_post_churn,
)
from vec_eval.workloads.retrieval import (
    load_query_bundle,
    run_b1_ann_pareto,
    run_b2_fts,
    run_b3_filtered,
    run_b4_concurrency_and_mixed,
)
from vec_eval.workloads.sharding import run_s3_hot_tenant_burst, run_s5_cross_shard_consistency


def test_phase1_workloads_and_comparison_report(tmp_path: Path) -> None:
    ds = build_mini_dataset(tmp_path, n_base=60, target_total=180, dims=32, num_queries=20)
    dims = ds["dims"]

    adapter = InMemoryAdapter()
    mon = ResourceMonitor(mode="noop", db_name="inmemory", output_dir=tmp_path / "res_logs")

    a1 = run_a1_bulk_load(adapter, ds["docs_path"], dims, "load_then_index", 60, "fp32", mon)
    assert a1["total_docs"] == 180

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

    q_bundle = load_query_bundle(ds["queries_path"], ds["gt_path"], limit=15)
    b1 = run_b1_ann_pareto(adapter, q_bundle, efforts=[20, 40], top_k_values=[10], warmup_queries=3, monitor=mon)
    assert b1["runs"][0]["recall_at_k"] == 1.0

    b2 = run_b2_fts(adapter, q_bundle, top_k_values=[10], warmup_queries=3, monitor=mon)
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
        concurrency_duration_sec=1,
        sla_thresholds_ms=[50, 100, 200],
        open_loop_target_qps=[20],
        open_loop_duration_sec=1,
        open_loop_max_workers=8,
    )
    assert b4["ann_concurrency"]["c_2"]["latency"]["count"] > 0
    assert b4["ann_concurrency"]["c_2"]["latency"]["error_rate"] == 0.0
    assert "under_100ms" in b4["ann_concurrency"]["c_2"]["latency"]["sla_pass_rate"]
    assert b4["ann_filtered_concurrency"]["c_2"]["latency"]["count"] > 0
    assert b4["open_loop_ann"]["qps_20"]["achieved_qps"] > 0

    a4 = run_a4_post_churn(adapter, ds["docs_path"], q_bundle, dims, ann_effort=40, churn_ratio=0.1, monitor=mon)
    assert a4["deleted_docs"] == 18
    assert a4["updated_docs"] == 18

    run_res_dir = tmp_path / "results" / "run1"
    run_res_dir.mkdir(parents=True)
    summary = {
        "run_name": "phase1_test",
        "db": "inmemory",
        "quantization": "fp32",
        "phases": {"a1": a1, "a2": a2, "a3": a3, "a4": a4, "b1": b1, "b2": b2, "b3": b3, "b4": b4},
    }
    (run_res_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    rep_path = generate_comparison_report(tmp_path / "results", tmp_path / "reports")
    assert rep_path.exists()
    rep_content = rep_path.read_text(encoding="utf-8")
    assert "Ingestion Summary" in rep_content
    assert "Concurrent Requests Response" in rep_content
    assert "Open-Loop Target-QPS Saturation" in rep_content
    assert (tmp_path / "reports" / "charts" / "ann_pareto.png").exists()
    assert (tmp_path / "reports" / "charts" / "concurrency_response.png").exists()


def test_phase2_sharding_workloads_and_report(tmp_path: Path) -> None:
    ds = build_mini_dataset(tmp_path, n_base=60, target_total=180, dims=32, num_queries=20)
    dims = ds["dims"]
    q_bundle = load_query_bundle(ds["queries_path"], ds["gt_path"], limit=15)
    mon = ResourceMonitor(mode="noop", db_name="inmemory", shard_count=4, output_dir=tmp_path / "res")

    res_root = tmp_path / "sharded_results"
    for sc, route in [(1, "doc_id"), (4, "doc_id"), (4, "tenant_id")]:
        adapter = ShardedAdapter(
            name="inmemory",
            shards=[InMemoryAdapter() for _ in range(sc)],
            routing_strategy=route,
        )
        adapter.connect()
        try:
            a1 = run_a1_bulk_load(adapter, ds["docs_path"], dims, "load_then_index", 60, "fp32", mon)
            b1 = run_b1_ann_pareto(adapter, q_bundle, efforts=[20], top_k_values=[10], warmup_queries=2, monitor=mon)
            assert b1["runs"][0]["recall_at_k"] == 1.0
            s3 = run_s3_hot_tenant_burst(
                adapter, q_bundle, ann_effort=20, concurrency=2, hot_tenant_ratio=0.5, total_queries=20, monitor=mon
            )
            assert s3["shard_distribution"]["shard_count"] == sc
            s5 = run_s5_cross_shard_consistency(
                adapter, q_bundle, ann_effort=20, multipliers=[1.0, 1.5], monitor=mon
            )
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
