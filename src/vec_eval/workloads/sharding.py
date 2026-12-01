"""Phase 2 Sharding-specific workloads: S3 Hot-Tenant Burst & S5 Cross-Shard Consistency."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from vec_eval.adapters.base import VectorDBAdapter
from vec_eval.adapters.elasticsearch_adapter import ElasticsearchAdapter
from vec_eval.adapters.sharded_router import ShardedAdapter
from vec_eval.metrics.eval_metrics import recall_at_k, summarize_latencies
from vec_eval.metrics.monitor import ResourceMonitor


def run_s3_hot_tenant_burst(
    adapter: VectorDBAdapter,
    q_bundle: dict[str, Any],
    ann_effort: int,
    concurrency: int,
    hot_tenant_ratio: float,
    total_queries: int,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """S3: Simulate hot-tenant burst where `hot_tenant_ratio` of traffic hits the busiest tenant.

    Exposes the trade-off between Hash(doc_id) scatter-gather (even CPU across shards, higher fanout)
    vs Hash(tenant_id) targeted routing (fast single-shard hit, risk of hot-shard CPU saturation).
    """
    q_vecs = q_bundle["query_embedding"]
    q_en = q_bundle["query_text_en"]
    n_q = len(q_vecs)
    hot_filter = q_bundle["filters"].get("filter_1", {"tenant_id": "tenant_0000"})
    normal_filter = q_bundle["filters"].get("filter_10", {"status": "active"})

    rng = np.random.default_rng(2026)
    is_hot_flags = rng.random(total_queries) < hot_tenant_ratio

    ann_hot_lats: list[float] = []
    ann_norm_lats: list[float] = []
    fts_hot_lats: list[float] = []
    fts_norm_lats: list[float] = []
    lock = threading.Lock()

    def _run_ann(idx: int) -> None:
        is_hot = bool(is_hot_flags[idx])
        flt = hot_filter if is_hot else normal_filter
        qt0 = time.perf_counter()
        adapter.search_ann(q_vecs[idx % n_q], k=10, effort=ann_effort, filters=flt)
        dt = (time.perf_counter() - qt0) * 1000.0
        with lock:
            if is_hot:
                ann_hot_lats.append(dt)
            else:
                ann_norm_lats.append(dt)

    with monitor.track(f"S3_hot_tenant_ann_c{concurrency}") as res_ann:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            list(ex.map(_run_ann, range(total_queries)))
        ann_elapsed = time.perf_counter() - t0

    def _run_fts(idx: int) -> None:
        is_hot = bool(is_hot_flags[idx])
        flt = hot_filter if is_hot else normal_filter
        qt0 = time.perf_counter()
        adapter.search_fts(q_en[idx % n_q], k=10, filters=flt)
        dt = (time.perf_counter() - qt0) * 1000.0
        with lock:
            if is_hot:
                fts_hot_lats.append(dt)
            else:
                fts_norm_lats.append(dt)

    with monitor.track(f"S3_hot_tenant_fts_c{concurrency}") as res_fts:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            list(ex.map(_run_fts, range(total_queries)))
        fts_elapsed = time.perf_counter() - t0

    shard_dist = (
        adapter.get_shard_distribution()
        if hasattr(adapter, "get_shard_distribution")
        else {"shard_count": 1, "doc_skew_max_over_mean": 1.0}
    )

    return {
        "concurrency": concurrency,
        "hot_tenant_ratio": hot_tenant_ratio,
        "hot_filter": hot_filter,
        "shard_distribution": shard_dist,
        "ann_all": summarize_latencies(ann_hot_lats + ann_norm_lats, duration_sec=ann_elapsed),
        "ann_hot_tenant": summarize_latencies(ann_hot_lats),
        "ann_normal": summarize_latencies(ann_norm_lats),
        "ann_resources": res_ann,
        "fts_all": summarize_latencies(fts_hot_lats + fts_norm_lats, duration_sec=fts_elapsed),
        "fts_hot_tenant": summarize_latencies(fts_hot_lats),
        "fts_normal": summarize_latencies(fts_norm_lats),
        "fts_resources": res_fts,
    }


def run_s5_cross_shard_consistency(
    adapter: VectorDBAdapter,
    q_bundle: dict[str, Any],
    ann_effort: int,
    multipliers: list[float],
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """S5: Measure cross-shard ANN oversampling recall trade-off & ES BM25 DFS IDF drift."""
    q_vecs = q_bundle["query_embedding"]
    q_mixed = q_bundle["query_text_mixed"]
    gt_unfiltered = q_bundle["ground_truth"].get("unfiltered", [])
    n_q = len(q_vecs)

    ann_sweep: list[dict[str, Any]] = []
    orig_mult = getattr(adapter, "per_shard_k_multiplier", 1.0)

    if isinstance(adapter, ShardedAdapter):
        for mult in multipliers:
            adapter.per_shard_k_multiplier = float(mult)
            lats: list[float] = []
            recalls: list[float] = []
            with monitor.track(f"S5_ann_mult_{mult}") as res_stats:
                t0 = time.perf_counter()
                for i in range(n_q):
                    qt0 = time.perf_counter()
                    hits = adapter.search_ann(q_vecs[i], k=10, effort=ann_effort)
                    lats.append((time.perf_counter() - qt0) * 1000.0)
                    if i < len(gt_unfiltered):
                        recalls.append(recall_at_k([h.doc_id for h in hits], gt_unfiltered[i], 10))
                elapsed = time.perf_counter() - t0
            ann_sweep.append(
                {
                    "per_shard_k_multiplier": mult,
                    "recall_at_10": round(float(np.mean(recalls)), 4) if recalls else None,
                    "latency": summarize_latencies(lats, duration_sec=elapsed),
                    "resources": res_stats,
                }
            )
        adapter.per_shard_k_multiplier = orig_mult

    # Elasticsearch distributed BM25 local-IDF vs global DFS-IDF comparison
    es_bm25_drift: dict[str, Any] | None = None
    if isinstance(adapter, ElasticsearchAdapter) and adapter.number_of_shards > 1:
        orig_st = adapter.fts_search_type
        qtf_ids: list[list[str]] = []
        dfs_ids: list[list[str]] = []
        qtf_lats: list[float] = []
        dfs_lats: list[float] = []

        adapter.fts_search_type = "query_then_fetch"
        with monitor.track("S5_es_bm25_qtf") as res_qtf:
            t0 = time.perf_counter()
            for i in range(n_q):
                qt0 = time.perf_counter()
                hits = adapter.search_fts(q_mixed[i], k=10)
                qtf_lats.append((time.perf_counter() - qt0) * 1000.0)
                qtf_ids.append([h.doc_id for h in hits])
            qtf_elapsed = time.perf_counter() - t0

        adapter.fts_search_type = "dfs_query_then_fetch"
        with monitor.track("S5_es_bm25_dfs") as res_dfs:
            t0 = time.perf_counter()
            for i in range(n_q):
                qt0 = time.perf_counter()
                hits = adapter.search_fts(q_mixed[i], k=10)
                dfs_lats.append((time.perf_counter() - qt0) * 1000.0)
                dfs_ids.append([h.doc_id for h in hits])
            dfs_elapsed = time.perf_counter() - t0

        adapter.fts_search_type = orig_st

        overlaps = [
            len(set(a) & set(b)) / max(1, len(b))
            for a, b in zip(qtf_ids, dfs_ids, strict=False)
            if b
        ]
        es_bm25_drift = {
            "top10_overlap_qtf_vs_dfs": round(float(np.mean(overlaps)), 4) if overlaps else None,
            "query_then_fetch_latency": summarize_latencies(qtf_lats, duration_sec=qtf_elapsed),
            "dfs_query_then_fetch_latency": summarize_latencies(dfs_lats, duration_sec=dfs_elapsed),
            "qtf_resources": res_qtf,
            "dfs_resources": res_dfs,
        }

    return {
        "ann_oversampling_sweep": ann_sweep,
        "es_bm25_idf_drift": es_bm25_drift,
    }
