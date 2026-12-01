"""Latency, Recall@K, NDCG@K, and MRR@K evaluation metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def summarize_latencies(latencies_ms: Sequence[float], duration_sec: float | None = None) -> dict[str, Any]:
    """Compute p50/p95/p99/mean/max latency (ms) and throughput (QPS)."""
    if not latencies_ms:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
            "qps": 0.0,
        }
    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_sec = duration_sec if (duration_sec and duration_sec > 0) else float(arr.sum() / 1000.0)
    qps = float(len(arr) / total_sec) if total_sec > 0 else 0.0
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "qps": round(qps, 2),
    }


def recall_at_k(retrieved: Sequence[str], ground_truth: Sequence[str], k: int) -> float:
    """Compute Recall@K against exact ground truth IDs."""
    gt_k = ground_truth[:k]
    if not gt_k:
        return 1.0
    ret_set = set(retrieved[:k])
    hits = sum(1 for doc_id in gt_k if doc_id in ret_set)
    return hits / len(gt_k)


def ndcg_at_k(retrieved: Sequence[str], qrels: dict[str, float], k: int) -> float:
    """Compute NDCG@K given relevance map {doc_id: relevance_grade}."""
    if not qrels:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        rel = qrels.get(doc_id, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)
    ideal_rels = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1.0) for rank, rel in enumerate(ideal_rels, start=1) if rel > 0)
    return (dcg / idcg) if idcg > 0 else 0.0


def mrr_at_k(retrieved: Sequence[str], qrels: dict[str, float], k: int) -> float:
    """Compute Reciprocal Rank@K."""
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if qrels.get(doc_id, 0.0) > 0:
            return 1.0 / rank
    return 0.0
