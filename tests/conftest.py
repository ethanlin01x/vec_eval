"""Shared pytest fixtures and thread-safe in-memory reference adapter."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from vec_eval.adapters.base import DocumentRecord, SearchHit, VectorDBAdapter
from vec_eval.data.augment_prod import run_prod_augmentation
from vec_eval.data.ground_truth import build_exact_ground_truth


class InMemoryAdapter(VectorDBAdapter):
    """Thread-safe exact reference adapter for deterministic end-to-end tests."""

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
        return not ("tenant_id" in filters and d.tenant_id != filters["tenant_id"])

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
            scored.append(SearchHit(doc_id=d.doc_id, score=float(np.dot(q, v))))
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
        with self._lock:
            n = len(self.docs)
        return {"total_bytes": n * 4096, "total_gib": round(n * 4096 / (1024**3), 6)}

    def run_maintenance(self) -> dict[str, float]:
        return {"maintenance_sec": 0.01}


def make_sample_csv(path: Path, n_rows: int = 80, dims: int = 64) -> None:
    """Create a 2-column production-style CSV (`chunk_content`, `chunk_embedding`)."""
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


def build_mini_dataset(
    root: Path,
    n_base: int = 60,
    target_total: int = 180,
    dims: int = 32,
    num_queries: int = 20,
) -> dict[str, Any]:
    """Generate a mini Track 2 dataset + exact KNN ground truth for fast integration tests."""
    csv_path = root / "prod.csv"
    make_sample_csv(csv_path, n_rows=n_base, dims=dims)
    out_dir = root / "processed"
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
            "queries_10k_parquet": str(out_dir / "queries_base.parquet"),
            "queries_1m_parquet": str(out_dir / "queries_aug.parquet"),
            "validation_report": str(out_dir / "augmentation_report.json"),
        },
        "augmentation": {
            "seed": 42,
            "target_total_docs": target_total,
            "knn_neighbors": 5,
            "mixup_alpha_min": 0.15,
            "mixup_alpha_max": 0.85,
            "gaussian_noise_std": 0.015,
            "recombine_segments_min": 2,
            "recombine_segments_max": 3,
            "num_queries": num_queries,
        },
        "metadata_synthesis": {
            "seed": 42,
            "status_active_ratio": 0.50,
            "num_categories": 10,
            "num_tenants": 40,
            "tenant_zipf_exponent": 1.05,
            "time_span_days": 365,
            "start_date": "2025-01-01T00:00:00Z",
        },
    }
    cfg_path = root / "dataset.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    aug_report = run_prod_augmentation(cfg_path, batch_size=n_base)

    gt_path = out_dir / "gt_aug.parquet"
    gt_stats = build_exact_ground_truth(
        out_dir / "docs_aug.parquet",
        out_dir / "queries_aug.parquet",
        gt_path,
        top_k=20,
        batch_size=n_base,
    )
    return {
        "dims": dims,
        "docs_path": out_dir / "docs_aug.parquet",
        "queries_path": out_dir / "queries_aug.parquet",
        "gt_path": gt_path,
        "aug_report": aug_report,
        "gt_stats": gt_stats,
    }
