"""Streaming Exact KNN ground-truth builder (unfiltered + 4 metadata filter selectivities)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from vec_eval.data.metadata import apply_filter_mask


def _extract_matrix(emb_col: pa.ChunkedArray | pa.Array, dims: int) -> np.ndarray:
    if isinstance(emb_col, pa.ChunkedArray):
        emb_col = emb_col.combine_chunks()
    flat = emb_col.values.to_numpy(zero_copy_only=False)
    return flat.reshape(-1, dims).astype(np.float32, copy=False)


def _merge_topk(
    cur_scores: np.ndarray,
    cur_ids: np.ndarray,
    new_scores: np.ndarray,
    new_ids: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge running top-k scores & string IDs with a new batch's top-k per query."""
    comb_scores = np.concatenate([cur_scores, new_scores], axis=1)
    comb_ids = np.concatenate([cur_ids, new_ids], axis=1)
    k_eff = min(k, comb_scores.shape[1])
    part = np.argpartition(-comb_scores, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(comb_scores.shape[0])[:, None]
    sel_scores = comb_scores[rows, part]
    sel_ids = comb_ids[rows, part]
    order = np.argsort(-sel_scores, axis=1)
    return sel_scores[rows, order], sel_ids[rows, order]


def _batch_topk(
    q_vecs: np.ndarray,
    doc_vecs: np.ndarray,
    doc_ids: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact inner-product top-k for a batch of documents (uses FAISS if available)."""
    n_q = q_vecs.shape[0]
    n_d = doc_vecs.shape[0]
    if n_d == 0:
        return (
            np.full((n_q, 0), -np.inf, dtype=np.float32),
            np.empty((n_q, 0), dtype=object),
        )
    k_eff = min(k, n_d)
    try:
        import faiss  # type: ignore

        index = faiss.IndexFlatIP(doc_vecs.shape[1])
        index.add(np.ascontiguousarray(doc_vecs, dtype=np.float32))
        scores, idxs = index.search(np.ascontiguousarray(q_vecs, dtype=np.float32), k_eff)
        matched_ids = doc_ids[idxs]
        return scores.astype(np.float32), matched_ids
    except ImportError:
        sims = q_vecs @ doc_vecs.T  # (Q, D)
        part = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(n_q)[:, None]
        scores = sims[rows, part]
        matched_ids = doc_ids[part]
        return scores.astype(np.float32), matched_ids


def build_exact_ground_truth(
    docs_parquet: str | Path,
    queries_parquet: str | Path,
    output_parquet: str | Path,
    top_k: int = 100,
    batch_size: int = 50_000,
) -> dict[str, Any]:
    """Stream through docs Parquet to compute exact Top-K for unfiltered + 4 selectivity filters."""
    q_tbl = pq.read_table(queries_parquet)
    q_ids = q_tbl["query_id"].to_pylist()
    dims = q_tbl.schema.field("query_embedding").type.list_size
    q_vecs = _extract_matrix(q_tbl["query_embedding"], dims)
    n_q = len(q_ids)

    # All queries share the calibrated filter templates stored in row 0
    filter_specs: dict[str, dict[str, Any] | None] = {
        "unfiltered": None,
        "filter_50": json.loads(q_tbl["filter_50"][0].as_py()),
        "filter_10": json.loads(q_tbl["filter_10"][0].as_py()),
        "filter_1": json.loads(q_tbl["filter_1"][0].as_py()),
        "filter_0_1": json.loads(q_tbl["filter_0_1"][0].as_py()),
    }

    running_scores: dict[str, np.ndarray] = {
        name: np.full((n_q, 0), -np.inf, dtype=np.float32) for name in filter_specs
    }
    running_ids: dict[str, np.ndarray] = {
        name: np.empty((n_q, 0), dtype=object) for name in filter_specs
    }
    matched_counts: dict[str, int] = {name: 0 for name in filter_specs}

    pf = pq.ParquetFile(docs_parquet)
    total_rows = pf.metadata.num_rows
    pbar = tqdm(total=total_rows, desc="Building Exact KNN Ground Truth", unit="docs")

    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["doc_id", "embedding", "status", "category", "tenant_id", "created_at_ts"],
    ):
        tbl = pa.Table.from_batches([batch])
        doc_ids = np.array(tbl["doc_id"].to_pylist(), dtype=object)
        doc_vecs = _extract_matrix(tbl["embedding"], dims)
        meta_df = pd.DataFrame(
            {
                "status": tbl["status"].to_pylist(),
                "category": tbl["category"].to_pylist(),
                "tenant_id": tbl["tenant_id"].to_pylist(),
                "created_at_ts": tbl["created_at_ts"].to_numpy(),
            }
        )

        for name, flt in filter_specs.items():
            mask = apply_filter_mask(meta_df, flt)
            cnt = int(mask.sum())
            matched_counts[name] += cnt
            if cnt == 0:
                continue
            sub_vecs = doc_vecs[mask]
            sub_ids = doc_ids[mask]
            b_scores, b_ids = _batch_topk(q_vecs, sub_vecs, sub_ids, top_k)
            running_scores[name], running_ids[name] = _merge_topk(
                running_scores[name], running_ids[name], b_scores, b_ids, top_k
            )
        pbar.update(len(doc_ids))
    pbar.close()

    columns: dict[str, Any] = {"query_id": pa.array(q_ids, type=pa.string())}
    for name in filter_specs:
        columns[f"gt_{name}_ids"] = pa.array(
            [row.tolist() for row in running_ids[name]], type=pa.list_(pa.string())
        )
        columns[f"gt_{name}_scores"] = pa.array(
            [row.tolist() for row in running_scores[name]], type=pa.list_(pa.float32())
        )

    out_path = Path(output_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), out_path, compression="zstd")

    return {
        "output_parquet": str(out_path),
        "total_docs": total_rows,
        "num_queries": n_q,
        "top_k": top_k,
        "selectivity_actual": {
            name: round(cnt / max(1, total_rows), 5) for name, cnt in matched_counts.items()
        },
    }
