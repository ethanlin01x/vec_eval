"""Part B: Retrieval workloads (B1 ANN Pareto, B2 FTS En/Zh/Mixed, B3 Filtered, B4 Concurrency)."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from vec_eval.adapters.base import VectorDBAdapter
from vec_eval.metrics.eval_metrics import recall_at_k, summarize_latencies
from vec_eval.metrics.monitor import ResourceMonitor
from vec_eval.workloads.ingestion import _make_probe_doc


def load_query_bundle(
    queries_parquet: str | Path,
    ground_truth_parquet: str | Path | None,
    limit: int | None = None,
) -> dict[str, Any]:
    q_tbl = pq.read_table(queries_parquet)
    n = q_tbl.num_rows
    if limit is not None:
        n = min(n, limit)
    q_tbl = q_tbl.slice(0, n)

    bundle: dict[str, Any] = {
        "query_id": q_tbl["query_id"].to_pylist(),
        "query_embedding": [
            [float(x) for x in row] for row in q_tbl["query_embedding"].to_pylist()
        ],
        "query_text_en": q_tbl["query_text_en"].to_pylist(),
        "query_text_zh": q_tbl["query_text_zh"].to_pylist(),
        "query_text_mixed": q_tbl["query_text_mixed"].to_pylist(),
        "filters": {
            "filter_50": json.loads(q_tbl["filter_50"][0].as_py()),
            "filter_10": json.loads(q_tbl["filter_10"][0].as_py()),
            "filter_1": json.loads(q_tbl["filter_1"][0].as_py()),
            "filter_0_1": json.loads(q_tbl["filter_0_1"][0].as_py()),
        },
        "ground_truth": {},
    }

    if ground_truth_parquet and Path(ground_truth_parquet).exists():
        gt_tbl = pq.read_table(ground_truth_parquet).slice(0, n)
        for key in ("unfiltered", "filter_50", "filter_10", "filter_1", "filter_0_1"):
            col_name = f"gt_{key}_ids"
            if col_name in gt_tbl.column_names:
                bundle["ground_truth"][key] = gt_tbl[col_name].to_pylist()
    return bundle


def run_b1_ann_pareto(
    adapter: VectorDBAdapter,
    q_bundle: dict[str, Any],
    efforts: list[int],
    top_k_values: list[int],
    warmup_queries: int,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """B1: Pure ANN Recall@K vs Latency & QPS sweep across search effort values."""
    q_vecs = q_bundle["query_embedding"]
    gt_unfiltered = q_bundle["ground_truth"].get("unfiltered", [])
    n_q = len(q_vecs)

    # Warmup
    warm_eff = efforts[0]
    for i in range(min(warmup_queries, n_q)):
        adapter.search_ann(q_vecs[i], k=top_k_values[0], effort=warm_eff)

    results: list[dict[str, Any]] = []
    for k in top_k_values:
        for eff in efforts:
            latencies_ms: list[float] = []
            recalls: list[float] = []
            underfills = 0

            with monitor.track(f"B1_ann_k{k}_eff{eff}") as res_stats:
                t0 = time.perf_counter()
                for i in range(n_q):
                    qt0 = time.perf_counter()
                    hits = adapter.search_ann(q_vecs[i], k=k, effort=eff)
                    latencies_ms.append((time.perf_counter() - qt0) * 1000.0)
                    if len(hits) < k:
                        underfills += 1
                    if i < len(gt_unfiltered):
                        recalls.append(recall_at_k([h.doc_id for h in hits], gt_unfiltered[i], k))
                elapsed = time.perf_counter() - t0

            results.append(
                {
                    "k": k,
                    "effort": eff,
                    "recall_at_k": round(float(np.mean(recalls)), 4) if recalls else None,
                    "underfill_rate": round(underfills / max(1, n_q), 4),
                    "latency": summarize_latencies(latencies_ms, duration_sec=elapsed),
                    "resources": res_stats,
                }
            )
    return {"runs": results}


def run_b2_fts(
    adapter: VectorDBAdapter,
    q_bundle: dict[str, Any],
    top_k_values: list[int],
    warmup_queries: int,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """B2: Pure FTS/BM25 on raw text split into English, Chinese, and Mixed query strata."""
    strata = [
        ("en", q_bundle["query_text_en"]),
        ("zh", q_bundle["query_text_zh"]),
        ("mixed", q_bundle["query_text_mixed"]),
    ]

    # Warmup
    for i in range(min(warmup_queries, len(q_bundle["query_text_mixed"]))):
        adapter.search_fts(q_bundle["query_text_mixed"][i], k=top_k_values[0])

    results: dict[str, Any] = {}
    for k in top_k_values:
        k_bucket: dict[str, Any] = {}
        for label, queries in strata:
            n_q = len(queries)
            latencies_ms: list[float] = []
            non_empty = 0
            hit_counts: list[int] = []

            with monitor.track(f"B2_fts_k{k}_{label}") as res_stats:
                t0 = time.perf_counter()
                for q_text in queries:
                    qt0 = time.perf_counter()
                    hits = adapter.search_fts(q_text, k=k)
                    latencies_ms.append((time.perf_counter() - qt0) * 1000.0)
                    if hits:
                        non_empty += 1
                    hit_counts.append(len(hits))
                elapsed = time.perf_counter() - t0

            k_bucket[label] = {
                "k": k,
                "stratum": label,
                "hit_rate": round(non_empty / max(1, n_q), 4),
                "avg_hits_returned": round(float(np.mean(hit_counts)), 2) if hit_counts else 0.0,
                "latency": summarize_latencies(latencies_ms, duration_sec=elapsed),
                "resources": res_stats,
            }
        results[f"k_{k}"] = k_bucket
    return results


def run_b3_filtered(
    adapter: VectorDBAdapter,
    q_bundle: dict[str, Any],
    ann_effort: int,
    k: int,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """B3: Filtered ANN and Filtered FTS across 50%, 10%, 1%, and 0.1% selectivity."""
    q_vecs = q_bundle["query_embedding"]
    q_mixed = q_bundle["query_text_mixed"]
    q_en = q_bundle["query_text_en"]
    n_q = len(q_vecs)

    ann_results: dict[str, Any] = {}
    fts_results: dict[str, Any] = {}

    for sel_key, flt in q_bundle["filters"].items():
        gt_list = q_bundle["ground_truth"].get(sel_key, [])

        # Filtered ANN
        lat_ann: list[float] = []
        recalls: list[float] = []
        underfills = 0
        with monitor.track(f"B3_ann_{sel_key}") as res_ann:
            t0 = time.perf_counter()
            for i in range(n_q):
                qt0 = time.perf_counter()
                hits = adapter.search_ann(q_vecs[i], k=k, effort=ann_effort, filters=flt)
                lat_ann.append((time.perf_counter() - qt0) * 1000.0)
                if len(hits) < k:
                    underfills += 1
                if i < len(gt_list):
                    recalls.append(recall_at_k([h.doc_id for h in hits], gt_list[i], k))
            elapsed = time.perf_counter() - t0

        ann_results[sel_key] = {
            "filter": flt,
            "k": k,
            "effort": ann_effort,
            "recall_at_k": round(float(np.mean(recalls)), 4) if recalls else None,
            "underfill_rate": round(underfills / max(1, n_q), 4),
            "latency": summarize_latencies(lat_ann, duration_sec=elapsed),
            "resources": res_ann,
        }

        # Filtered FTS (run on mixed + en queries)
        lat_fts: list[float] = []
        non_empty = 0
        with monitor.track(f"B3_fts_{sel_key}") as res_fts:
            t0 = time.perf_counter()
            for i in range(n_q):
                q_str = q_en[i] if (i % 2 == 0) else q_mixed[i]
                qt0 = time.perf_counter()
                hits = adapter.search_fts(q_str, k=k, filters=flt)
                lat_fts.append((time.perf_counter() - qt0) * 1000.0)
                if hits:
                    non_empty += 1
            elapsed = time.perf_counter() - t0

        fts_results[sel_key] = {
            "filter": flt,
            "k": k,
            "hit_rate": round(non_empty / max(1, n_q), 4),
            "latency": summarize_latencies(lat_fts, duration_sec=elapsed),
            "resources": res_fts,
        }

    return {"ann_filtered": ann_results, "fts_filtered": fts_results}


def run_b4_concurrency_and_mixed(
    adapter: VectorDBAdapter,
    q_bundle: dict[str, Any],
    dims: int,
    ann_effort: int,
    concurrency_levels: list[int],
    mixed_concurrency: int,
    mixed_write_rate_dps: int,
    mixed_duration_sec: int,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """B4: Multi-client concurrent read saturation + mixed concurrent read/write jitter."""
    q_vecs = q_bundle["query_embedding"]
    q_mixed = q_bundle["query_text_mixed"]
    n_q = len(q_vecs)

    ann_conc: dict[str, Any] = {}
    fts_conc: dict[str, Any] = {}

    for c in concurrency_levels:
        # Concurrent ANN
        latencies: list[float] = []
        lock = threading.Lock()

        def _ann_task(
            idx: int,
            out_lats: list[float] = latencies,
            out_lock: threading.Lock = lock,
        ) -> None:
            qt0 = time.perf_counter()
            adapter.search_ann(q_vecs[idx % n_q], k=10, effort=ann_effort)
            dt = (time.perf_counter() - qt0) * 1000.0
            with out_lock:
                out_lats.append(dt)

        with monitor.track(f"B4_ann_c{c}") as res_stats:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_ann_task, range(n_q)))
            elapsed = time.perf_counter() - t0
        ann_conc[f"c_{c}"] = {
            "concurrency": c,
            "latency": summarize_latencies(latencies, duration_sec=elapsed),
            "resources": res_stats,
        }

        # Concurrent FTS
        lat_fts: list[float] = []

        def _fts_task(
            idx: int,
            out_lats: list[float] = lat_fts,
            out_lock: threading.Lock = lock,
        ) -> None:
            qt0 = time.perf_counter()
            adapter.search_fts(q_mixed[idx % n_q], k=10)
            dt = (time.perf_counter() - qt0) * 1000.0
            with out_lock:
                out_lats.append(dt)

        with monitor.track(f"B4_fts_c{c}") as res_fts:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_fts_task, range(n_q)))
            elapsed = time.perf_counter() - t0
        fts_conc[f"c_{c}"] = {
            "concurrency": c,
            "latency": summarize_latencies(lat_fts, duration_sec=elapsed),
            "resources": res_fts,
        }

    # Mixed read + sustained background write workload
    stop_ev = threading.Event()
    mixed_ann_lats: list[float] = []
    mixed_fts_lats: list[float] = []
    bg_written_ids: list[str] = []
    m_lock = threading.Lock()

    def _bg_writer() -> None:
        rng = np.random.default_rng(4242)
        batch_sz = min(20, max(1, mixed_write_rate_dps // 5))
        interval = batch_sz / float(max(1, mixed_write_rate_dps))
        seq = 0
        while not stop_ev.is_set():
            lt0 = time.perf_counter()
            docs = [
                _make_probe_doc(f"mix_{seq}_{j}", f"mixtok_{seq}_{j}", dims, rng)
                for j in range(batch_sz)
            ]
            try:
                adapter.upsert(docs)
                with m_lock:
                    bg_written_ids.extend(d.doc_id for d in docs)
            except Exception:
                pass
            seq += 1
            rem = interval - (time.perf_counter() - lt0)
            if rem > 0:
                stop_ev.wait(rem)

    def _mixed_reader(worker_id: int) -> None:
        i = worker_id
        while not stop_ev.is_set():
            if i % 2 == 0:
                qt0 = time.perf_counter()
                adapter.search_ann(q_vecs[i % n_q], k=10, effort=ann_effort)
                dt = (time.perf_counter() - qt0) * 1000.0
                with m_lock:
                    mixed_ann_lats.append(dt)
            else:
                qt0 = time.perf_counter()
                adapter.search_fts(q_mixed[i % n_q], k=10)
                dt = (time.perf_counter() - qt0) * 1000.0
                with m_lock:
                    mixed_fts_lats.append(dt)
            i += mixed_concurrency

    with monitor.track(f"B4_mixed_c{mixed_concurrency}_w{mixed_write_rate_dps}") as res_mixed:
        writer_t = threading.Thread(target=_bg_writer, name="mixed-writer", daemon=True)
        writer_t.start()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=mixed_concurrency) as ex:
            futs = [ex.submit(_mixed_reader, w) for w in range(mixed_concurrency)]
            time.sleep(mixed_duration_sec)
            stop_ev.set()
            for f in futs:
                f.result()
        elapsed = time.perf_counter() - t0
        writer_t.join(timeout=5.0)

    # Cleanup mixed-write docs
    for start in range(0, len(bg_written_ids), 500):
        adapter.delete(bg_written_ids[start : start + 500])

    return {
        "ann_concurrency": ann_conc,
        "fts_concurrency": fts_conc,
        "mixed_workload": {
            "concurrency": mixed_concurrency,
            "target_write_rate_dps": mixed_write_rate_dps,
            "actual_docs_written": len(bg_written_ids),
            "duration_sec": round(elapsed, 3),
            "ann_latency": summarize_latencies(mixed_ann_lats, duration_sec=elapsed),
            "fts_latency": summarize_latencies(mixed_fts_lats, duration_sec=elapsed),
            "resources": res_mixed,
        },
    }
