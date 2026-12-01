"""Part A: Ingestion workloads (A1 Bulk Load, A2 Incremental Ops, A3 Time-to-Visibility)."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from vec_eval.adapters.base import DocumentRecord, VectorDBAdapter
from vec_eval.metrics.eval_metrics import summarize_latencies
from vec_eval.metrics.monitor import ResourceMonitor


def _batch_to_records(batch_dict: dict[str, list[Any]]) -> list[DocumentRecord]:
    n = len(batch_dict["doc_id"])
    return [
        DocumentRecord(
            doc_id=str(batch_dict["doc_id"][i]),
            text=str(batch_dict["text"][i]),
            embedding=[float(x) for x in batch_dict["embedding"][i]],
            status=str(batch_dict["status"][i]),
            category=str(batch_dict["category"][i]),
            tenant_id=str(batch_dict["tenant_id"][i]),
            created_at=str(batch_dict["created_at"][i]),
            created_at_ts=int(batch_dict["created_at_ts"][i]),
        )
        for i in range(n)
    ]


def _make_probe_doc(doc_id: str, unique_token: str, dims: int, rng: np.random.Generator) -> DocumentRecord:
    vec = rng.normal(0.0, 1.0, size=dims).astype(np.float32)
    vec /= max(1e-9, float(np.linalg.norm(vec)))
    now = datetime.now(UTC)
    return DocumentRecord(
        doc_id=doc_id,
        text=f"Freshness probe document {unique_token} 測試即時寫入可見性",
        embedding=vec.tolist(),
        status="active",
        category="cat_00",
        tenant_id="tenant_0000",
        created_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        created_at_ts=int(now.timestamp()),
    )


def run_a1_bulk_load(
    adapter: VectorDBAdapter,
    docs_parquet: str | Path,
    dims: int,
    mode: str,
    batch_size: int,
    quantization: str,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """A1: Full dataset bulk ingestion (load_then_index or index_while_loading)."""
    create_first = mode == "index_while_loading"
    adapter.reset_schema(dims=dims, create_indexes_first=create_first, quantization=quantization)

    pf = pq.ParquetFile(docs_parquet)
    total_rows = pf.metadata.num_rows
    batch_latencies_ms: list[float] = []

    with monitor.track(f"A1_bulk_write_{mode}") as write_res:
        t0 = time.perf_counter()
        pbar = tqdm(total=total_rows, desc=f"[{adapter.name}] A1 Bulk Write ({mode})", unit="docs")
        for batch in pf.iter_batches(batch_size=batch_size):
            recs = _batch_to_records(batch.to_pydict())
            bt0 = time.perf_counter()
            adapter.bulk_insert(recs)
            batch_latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
            pbar.update(len(recs))
        pbar.close()
        write_sec = time.perf_counter() - t0

    index_timings: dict[str, float] = {}
    with monitor.track(f"A1_index_build_{mode}") as index_res:
        if not create_first:
            index_timings = adapter.create_indexes(quantization=quantization)
        wait_sec = adapter.wait_until_searchable(expected_count=total_rows)

    storage = adapter.get_storage_stats()
    return {
        "mode": mode,
        "quantization": quantization,
        "total_docs": total_rows,
        "batch_size": batch_size,
        "write_sec": round(write_sec, 3),
        "write_docs_per_sec": round(total_rows / max(1e-6, write_sec), 2),
        "batch_latency": summarize_latencies(batch_latencies_ms, duration_sec=write_sec),
        "index_timings_sec": index_timings,
        "wait_searchable_sec": wait_sec,
        "total_ingest_and_index_sec": round(
            write_sec + sum(index_timings.values()) + wait_sec, 3
        ),
        "storage": storage,
        "resources_write": write_res,
        "resources_index": index_res,
    }


def run_a2_incremental(
    adapter: VectorDBAdapter,
    dims: int,
    total_ops: int,
    batch_sizes: list[int],
    monitor: ResourceMonitor,
    seed: int = 777,
) -> dict[str, Any]:
    """A2: Incremental streaming Upsert (Insert/Update) & Delete across batch sizes."""
    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {}

    for bs in batch_sizes:
        n_batches = max(1, total_ops // max(1, bs))
        created_ids: list[str] = []
        latencies_ms: list[float] = []
        ops_done = 0

        with monitor.track(f"A2_incremental_bs{bs}") as res_stats:
            t0 = time.perf_counter()
            for b_idx in range(n_batches):
                # 60% insert, 30% update, 10% delete
                r = b_idx % 10
                if r < 6 or len(created_ids) < bs:
                    batch_docs = [
                        _make_probe_doc(
                            f"inc_{bs}_{b_idx}_{j}",
                            f"inctok_{bs}_{b_idx}_{j}",
                            dims,
                            rng,
                        )
                        for j in range(bs)
                    ]
                    op_t0 = time.perf_counter()
                    adapter.upsert(batch_docs)
                    latencies_ms.append((time.perf_counter() - op_t0) * 1000.0)
                    created_ids.extend(d.doc_id for d in batch_docs)
                    ops_done += len(batch_docs)
                elif r < 9:
                    target_ids = created_ids[:bs]
                    batch_docs = [
                        _make_probe_doc(tid, f"updtok_{bs}_{b_idx}_{j}", dims, rng)
                        for j, tid in enumerate(target_ids)
                    ]
                    op_t0 = time.perf_counter()
                    adapter.upsert(batch_docs)
                    latencies_ms.append((time.perf_counter() - op_t0) * 1000.0)
                    ops_done += len(batch_docs)
                else:
                    del_ids = created_ids[:bs]
                    created_ids = created_ids[bs:]
                    op_t0 = time.perf_counter()
                    adapter.delete(del_ids)
                    latencies_ms.append((time.perf_counter() - op_t0) * 1000.0)
                    ops_done += len(del_ids)
            elapsed = time.perf_counter() - t0

        # Cleanup remaining synthetic incremental docs
        if created_ids:
            for start in range(0, len(created_ids), 500):
                adapter.delete(created_ids[start : start + 500])

        results[f"batch_size_{bs}"] = {
            "batch_size": bs,
            "ops_done": ops_done,
            "elapsed_sec": round(elapsed, 3),
            "ops_per_sec": round(ops_done / max(1e-6, elapsed), 2),
            "batch_latency": summarize_latencies(latencies_ms, duration_sec=elapsed),
            "resources": res_stats,
        }

    return results


def run_a3_freshness(
    adapter: VectorDBAdapter,
    dims: int,
    num_probes: int,
    bg_write_rates: list[int],
    poll_interval_ms: int,
    timeout_sec: float,
    monitor: ResourceMonitor,
    seed: int = 999,
) -> dict[str, Any]:
    """A3: Time-to-Visibility (Freshness) for both FTS and ANN under idle & sustained write load."""
    rng = np.random.default_rng(seed)
    poll_sec = max(0.01, poll_interval_ms / 1000.0)
    results: dict[str, Any] = {}

    for bg_rate in bg_write_rates:
        stop_bg = threading.Event()
        bg_ids: list[str] = []
        bg_lock = threading.Lock()

        def _bg_writer(
            rate: int,
            stop_ev: threading.Event,
            ids_out: list[str],
            ids_lock: threading.Lock,
        ) -> None:
            local_rng = np.random.default_rng(seed + rate + 1)
            batch_sz = min(25, max(1, rate // 4))
            interval = batch_sz / float(rate)
            seq = 0
            while not stop_ev.is_set():
                loop_t0 = time.perf_counter()
                docs = [
                    _make_probe_doc(
                        f"bgfresh_{rate}_{seq}_{j}",
                        f"bgf_{rate}_{seq}_{j}",
                        dims,
                        local_rng,
                    )
                    for j in range(batch_sz)
                ]
                try:
                    adapter.upsert(docs)
                    with ids_lock:
                        ids_out.extend(d.doc_id for d in docs)
                except Exception:
                    pass
                seq += 1
                remain = interval - (time.perf_counter() - loop_t0)
                if remain > 0:
                    stop_ev.wait(remain)

        bg_thread: threading.Thread | None = None
        if bg_rate > 0:
            bg_thread = threading.Thread(
                target=_bg_writer,
                args=(bg_rate, stop_bg, bg_ids, bg_lock),
                name=f"fresh-bg-{bg_rate}",
                daemon=True,
            )
            bg_thread.start()
            time.sleep(1.0)  # Let background load stabilize

        fts_vis_ms: list[float] = []
        ann_vis_ms: list[float] = []
        fts_timeouts = 0
        ann_timeouts = 0
        probe_ids: list[str] = []

        with monitor.track(f"A3_freshness_bg{bg_rate}") as res_stats:
            for p_idx in range(num_probes):
                tok = f"vprobe{uuid.uuid4().hex[:12]}"
                doc_id = f"probe_{bg_rate}_{p_idx}_{tok}"
                doc = _make_probe_doc(doc_id, tok, dims, rng)
                probe_ids.append(doc_id)

                adapter.upsert([doc])
                ack_t = time.perf_counter()

                fts_found = False
                ann_found = False
                while time.perf_counter() - ack_t < timeout_sec:
                    if not fts_found:
                        hits = adapter.search_fts(tok, k=10)
                        if any(h.doc_id == doc_id for h in hits):
                            fts_vis_ms.append((time.perf_counter() - ack_t) * 1000.0)
                            fts_found = True
                    if not ann_found:
                        hits = adapter.search_ann(doc.embedding, k=10, effort=64)
                        if any(h.doc_id == doc_id for h in hits):
                            ann_vis_ms.append((time.perf_counter() - ack_t) * 1000.0)
                            ann_found = True
                    if fts_found and ann_found:
                        break
                    time.sleep(poll_sec)

                if not fts_found:
                    fts_timeouts += 1
                if not ann_found:
                    ann_timeouts += 1

        if bg_thread is not None:
            stop_bg.set()
            bg_thread.join(timeout=5.0)

        # Clean up probe and background docs
        all_cleanup = probe_ids + bg_ids
        for start in range(0, len(all_cleanup), 500):
            adapter.delete(all_cleanup[start : start + 500])

        results[f"bg_rate_{bg_rate}_dps"] = {
            "bg_write_rate_dps": bg_rate,
            "num_probes": num_probes,
            "fts_visibility_ms": summarize_latencies(fts_vis_ms),
            "fts_timeout_count": fts_timeouts,
            "ann_visibility_ms": summarize_latencies(ann_vis_ms),
            "ann_timeout_count": ann_timeouts,
            "resources": res_stats,
        }

    return results
