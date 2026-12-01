"""Track 2: Production 2-column CSV (chunk_content, chunk_embedding) loader & 10K -> 1M augmenter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm

from vec_eval.data.common import (
    build_parquet_schema,
    l2_normalize,
    split_segments,
    to_arrow_table,
    write_queries_parquet,
)
from vec_eval.data.metadata import (
    MetadataConfig,
    calibrate_filter_templates,
    synthesize_metadata_batch,
    zipf_probs,
)


def parse_embedding_cell(raw: Any, expected_dims: int) -> np.ndarray:
    """Parse a 1024-dim embedding stored as JSON list, bracketed string, or delimited floats."""
    if isinstance(raw, (list, tuple, np.ndarray)):
        arr = np.asarray(raw, dtype=np.float32)
    elif isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                arr = np.asarray(json.loads(s), dtype=np.float32)
            except json.JSONDecodeError:
                s_inner = s[1:-1].replace(",", " ")
                arr = np.fromstring(s_inner, sep=" ", dtype=np.float32)
        else:
            sep = "," if "," in s else " "
            arr = np.fromstring(s, sep=sep, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported embedding cell type: {type(raw)}")

    if arr.shape != (expected_dims,):
        raise ValueError(f"Expected embedding shape ({expected_dims},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding contains NaN or Inf values.")
    return arr


def _compute_knn_indices(vectors: np.ndarray, k: int, batch_size: int = 1024) -> np.ndarray:
    """Compute top-k cosine neighbors (excluding self) for base 10K vectors."""
    n = vectors.shape[0]
    k_eff = min(k, max(1, n - 1))
    neighbors = np.empty((n, k_eff), dtype=np.int32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        sims = vectors[start:end] @ vectors.T
        for row_offset, idx in enumerate(range(start, end)):
            sims[row_offset, idx] = -np.inf
        part = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
        neighbors[start:end] = part
    return neighbors


def _geometry_summary(vecs: np.ndarray, sample_size: int = 2000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = min(sample_size, len(vecs))
    idx = rng.choice(len(vecs), size=n, replace=False)
    sub = vecs[idx]
    sims = sub @ sub.T
    np.fill_diagonal(sims, -np.inf)
    nn1 = sims.max(axis=1)
    centered = sub - sub.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    var = (s**2) / max(1e-12, float(np.sum(s**2)))
    return {
        "sample_size": int(n),
        "nn1_cosine_p10": float(np.percentile(nn1, 10)),
        "nn1_cosine_p50": float(np.percentile(nn1, 50)),
        "nn1_cosine_p90": float(np.percentile(nn1, 90)),
        "nn1_cosine_max": float(np.max(nn1)),
        "exact_duplicate_rate": float(np.mean(nn1 > 0.99995)),
        "pca_top10_cum_var": float(np.sum(var[:10])),
    }


def _build_perturbed_queries(
    base_texts: list[str],
    base_vecs: np.ndarray,
    knn_idx: np.ndarray,
    filter_templates: dict[str, dict[str, Any]],
    num_queries: int,
    noise_std: float,
    out_path: Path,
    rng: np.random.Generator,
) -> None:
    """Create realistic query set with perturbed query vectors + raw En/Zh/Mixed queries."""
    n_base = len(base_texts)
    q_count = min(num_queries, n_base) if n_base < num_queries else num_queries
    anchors = rng.integers(0, n_base, size=q_count)
    nbr_cols = rng.integers(0, knn_idx.shape[1], size=q_count)
    nbrs = knn_idx[anchors, nbr_cols]

    alpha = rng.uniform(0.65, 0.90, size=(q_count, 1)).astype(np.float32)
    noise = rng.normal(0.0, noise_std * 1.5, size=(q_count, base_vecs.shape[1])).astype(np.float32)
    q_vecs = l2_normalize(alpha * base_vecs[anchors] + (1.0 - alpha) * base_vecs[nbrs] + noise)
    sampled_texts = [base_texts[int(i)] for i in anchors]

    write_queries_parquet(
        query_prefix="q",
        query_vecs=q_vecs,
        sampled_texts=sampled_texts,
        filter_templates=filter_templates,
        out_path=out_path,
        rng=rng,
    )


def run_prod_augmentation(
    config_path: str | Path,
    csv_override: str | Path | None = None,
    target_total_override: int | None = None,
    batch_size: int = 50_000,
) -> dict[str, Any]:
    """Load 2-column production CSV (chunk_content, chunk_embedding) and produce Track 2a & 2b."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    csv_path = Path(csv_override or cfg["input"]["csv_path"])
    content_col = cfg["input"]["content_column"]
    emb_col = cfg["input"]["embedding_column"]
    dims = int(cfg["input"]["expected_dims"])

    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_10k_path = Path(cfg["output"]["raw_10k_parquet"])
    aug_1m_path = Path(cfg["output"]["aug_1m_parquet"])
    q_10k_path = Path(cfg["output"]["queries_10k_parquet"])
    q_1m_path = Path(cfg["output"]["queries_1m_parquet"])
    report_path = Path(cfg["output"]["validation_report"])

    aug_cfg = cfg["augmentation"]
    seed = int(aug_cfg["seed"])
    target_total = int(target_total_override or aug_cfg["target_total_docs"])
    knn_k = int(aug_cfg["knn_neighbors"])
    alpha_min = float(aug_cfg["mixup_alpha_min"])
    alpha_max = float(aug_cfg["mixup_alpha_max"])
    noise_std = float(aug_cfg["gaussian_noise_std"])
    seg_min = int(aug_cfg["recombine_segments_min"])
    seg_max = int(aug_cfg["recombine_segments_max"])
    num_queries = int(aug_cfg["num_queries"])

    meta_raw = cfg["metadata_synthesis"]
    meta_cfg = MetadataConfig(
        seed=int(meta_raw["seed"]),
        status_active_ratio=float(meta_raw["status_active_ratio"]),
        num_categories=int(meta_raw["num_categories"]),
        num_tenants=int(meta_raw["num_tenants"]),
        tenant_zipf_exponent=float(meta_raw["tenant_zipf_exponent"]),
        time_span_days=int(meta_raw["time_span_days"]),
        start_date=str(meta_raw["start_date"]),
    )

    if not csv_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {csv_path}")

    if csv_path.suffix.lower() == ".parquet":
        tbl_in = pq.read_table(csv_path)
        cols = set(tbl_in.column_names)
        t_col = content_col if content_col in cols else "text"
        e_col = emb_col if emb_col in cols else "embedding"
        base_texts = [str(x) if x is not None else "" for x in tbl_in[t_col].to_pylist()]
        emb_col_arr = tbl_in[e_col].combine_chunks()
        base_vecs = l2_normalize(
            emb_col_arr.values.to_numpy(zero_copy_only=False)
            .reshape(-1, dims)
            .astype(np.float32, copy=False)
        )
    else:
        df = pd.read_csv(csv_path)
        for col in (content_col, emb_col):
            if col not in df.columns:
                raise KeyError(f"Column '{col}' missing in CSV. Found: {list(df.columns)}")
        base_texts = [str(x) if pd.notna(x) else "" for x in df[content_col].tolist()]
        base_vecs = l2_normalize(
            np.vstack([parse_embedding_cell(v, dims) for v in df[emb_col].tolist()])
        )
    n_base = len(base_texts)

    rng = np.random.default_rng(seed)
    meta_rng = np.random.default_rng(meta_cfg.seed)
    tenant_probs = zipf_probs(meta_cfg.num_tenants, meta_cfg.tenant_zipf_exponent)
    schema = build_parquet_schema(dims)

    # Track 2a (raw 10K)
    base_doc_ids = [f"prod_{i:06d}" for i in range(n_base)]
    base_meta = synthesize_metadata_batch(n_base, meta_rng, meta_cfg, tenant_probs)
    base_table = to_arrow_table(
        base_doc_ids,
        base_texts,
        base_vecs,
        base_meta,
        np.ones(n_base, dtype=bool),
        schema,
    )
    pq.write_table(base_table, raw_10k_path, compression="zstd")

    base_meta_df = pd.DataFrame(
        {
            "status": base_meta["status"],
            "category": base_meta["category"],
            "tenant_id": base_meta["tenant_id"],
            "created_at_ts": base_meta["created_at_ts"],
        }
    )
    filter_templates_10k = calibrate_filter_templates(base_meta_df)
    knn_idx = _compute_knn_indices(base_vecs, k=knn_k)

    _build_perturbed_queries(
        base_texts=base_texts,
        base_vecs=base_vecs,
        knn_idx=knn_idx,
        filter_templates=filter_templates_10k,
        num_queries=min(num_queries, n_base),
        noise_std=noise_std,
        out_path=q_10k_path,
        rng=np.random.default_rng(seed + 101),
    )

    # Track 2b (original base + augmented up to target_total)
    base_segments = [split_segments(t) for t in base_texts]
    n_aug_needed = max(0, target_total - n_base)

    aug_sample_vecs: list[np.ndarray] = []
    aug_sample_lens: list[int] = []
    meta_sample_frames: list[pd.DataFrame] = [base_meta_df]

    with pq.ParquetWriter(aug_1m_path, schema, compression="zstd") as writer:
        writer.write_table(base_table)
        written = 0
        pbar = tqdm(total=n_aug_needed, desc="Augmenting Track 2b", unit="docs")
        while written < n_aug_needed:
            cur = min(batch_size, n_aug_needed - written)
            anchors = rng.integers(0, n_base, size=cur)
            nbr_col = rng.integers(0, knn_idx.shape[1], size=cur)
            nbrs = knn_idx[anchors, nbr_col]

            alphas = rng.uniform(alpha_min, alpha_max, size=(cur, 1)).astype(np.float32)
            noise = rng.normal(0.0, noise_std, size=(cur, dims)).astype(np.float32)
            aug_vecs = l2_normalize(
                alphas * base_vecs[anchors] + (1.0 - alphas) * base_vecs[nbrs] + noise
            )

            aug_texts: list[str] = []
            seg_counts = rng.integers(seg_min, seg_max + 1, size=cur)
            for idx_in_batch in range(cur):
                pool = base_segments[int(anchors[idx_in_batch])] + base_segments[int(nbrs[idx_in_batch])]
                chosen_idx = rng.integers(0, len(pool), size=int(seg_counts[idx_in_batch]))
                aug_texts.append(" ".join(pool[j] for j in chosen_idx).strip())

            doc_ids = [f"aug_{written + j:07d}" for j in range(cur)]
            batch_meta = synthesize_metadata_batch(cur, meta_rng, meta_cfg, tenant_probs)
            writer.write_table(
                to_arrow_table(
                    doc_ids,
                    aug_texts,
                    aug_vecs,
                    batch_meta,
                    np.zeros(cur, dtype=bool),
                    schema,
                )
            )

            if len(aug_sample_vecs) < 4:
                take = min(500, cur)
                aug_sample_vecs.append(aug_vecs[:take])
                aug_sample_lens.extend(len(t) for t in aug_texts[:take])
            if len(meta_sample_frames) < 5:
                meta_sample_frames.append(
                    pd.DataFrame(
                        {
                            "status": batch_meta["status"],
                            "category": batch_meta["category"],
                            "tenant_id": batch_meta["tenant_id"],
                            "created_at_ts": batch_meta["created_at_ts"],
                        }
                    )
                )

            written += cur
            pbar.update(cur)
        pbar.close()

    sample_meta_df = pd.concat(meta_sample_frames, ignore_index=True)
    filter_templates_1m = calibrate_filter_templates(sample_meta_df)
    _build_perturbed_queries(
        base_texts=base_texts,
        base_vecs=base_vecs,
        knn_idx=knn_idx,
        filter_templates=filter_templates_1m,
        num_queries=num_queries,
        noise_std=noise_std,
        out_path=q_1m_path,
        rng=np.random.default_rng(seed + 202),
    )

    base_lens = np.array([len(t) for t in base_texts], dtype=np.float64)
    aug_lens = np.array(aug_sample_lens if aug_sample_lens else [0], dtype=np.float64)
    report: dict[str, Any] = {
        "input_csv": str(csv_path),
        "base_docs": n_base,
        "target_total_docs": n_base + n_aug_needed,
        "dims": dims,
        "base_geometry": _geometry_summary(base_vecs, sample_size=min(2000, n_base), seed=seed),
        "augmented_geometry": (
            _geometry_summary(np.vstack(aug_sample_vecs), sample_size=2000, seed=seed + 1)
            if aug_sample_vecs
            else None
        ),
        "base_text_len_quantiles": {
            "p10": float(np.percentile(base_lens, 10)),
            "p50": float(np.percentile(base_lens, 50)),
            "p90": float(np.percentile(base_lens, 90)),
        },
        "augmented_text_len_quantiles": {
            "p10": float(np.percentile(aug_lens, 10)),
            "p50": float(np.percentile(aug_lens, 50)),
            "p90": float(np.percentile(aug_lens, 90)),
        },
        "filter_templates_1m": filter_templates_1m,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
