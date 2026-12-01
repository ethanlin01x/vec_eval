"""Shared vector normalization, Parquet schema, and query extraction helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s*")
EN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{2,}")
ZH_SEQ_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 matrix safely without division by zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def split_segments(text: str) -> list[str]:
    """Split mixed Chinese/English text into non-empty sentence segments."""
    segs = [s.strip() for s in SENTENCE_SPLIT_RE.split(text or "") if s.strip()]
    if not segs:
        return [text.strip()] if text and text.strip() else [""]
    return segs


def extract_query_variants(texts: list[str], rng: np.random.Generator) -> dict[str, list[str]]:
    """Extract English, Chinese, and mixed raw query strings from corpus texts."""
    en_queries: list[str] = []
    zh_queries: list[str] = []
    mixed_queries: list[str] = []

    all_en: list[str] = []
    all_zh: list[str] = []
    for t in texts:
        all_en.extend(EN_TOKEN_RE.findall(t))
        for seq in ZH_SEQ_RE.findall(t):
            if len(seq) >= 2:
                all_zh.append(seq[: min(4, len(seq))])

    fallback_en = all_en if all_en else ["vector", "search", "database"]
    fallback_zh = all_zh if all_zh else ["向量", "檢索", "系統"]

    for t in texts:
        en_toks = EN_TOKEN_RE.findall(t)
        zh_seqs = ZH_SEQ_RE.findall(t)

        if len(en_toks) >= 2:
            en_q = " ".join(en_toks[: min(3, len(en_toks))])
        elif len(en_toks) == 1:
            en_q = en_toks[0]
        else:
            en_q = " ".join(rng.choice(fallback_en, size=2).tolist())

        if zh_seqs:
            seq = zh_seqs[int(rng.integers(0, len(zh_seqs)))]
            start = int(rng.integers(0, max(1, len(seq) - 2)))
            zh_q = seq[start : start + min(4, len(seq) - start)]
        else:
            zh_q = str(rng.choice(fallback_zh))

        segs = split_segments(t)
        snippet = segs[0][:60].strip() if segs and segs[0] else f"{zh_q} {en_q}"
        if not EN_TOKEN_RE.search(snippet) or not ZH_SEQ_RE.search(snippet):
            snippet = f"{zh_q} {en_q}"

        en_queries.append(en_q)
        zh_queries.append(zh_q)
        mixed_queries.append(snippet)

    return {
        "query_text_en": en_queries,
        "query_text_zh": zh_queries,
        "query_text_mixed": mixed_queries,
    }


def build_parquet_schema(dims: int) -> pa.Schema:
    """Return standardized Arrow schema shared by Track 1 and Track 2 datasets."""
    return pa.schema(
        [
            ("doc_id", pa.string()),
            ("text", pa.string()),
            ("embedding", pa.list_(pa.float32(), dims)),
            ("status", pa.string()),
            ("category", pa.string()),
            ("tenant_id", pa.string()),
            ("created_at", pa.string()),
            ("created_at_ts", pa.int64()),
            ("is_original", pa.bool_()),
        ]
    )


def to_arrow_table(
    doc_ids: list[str],
    texts: list[str],
    embeddings: np.ndarray,
    meta: dict[str, Any],
    is_original: np.ndarray,
    schema: pa.Schema,
) -> pa.Table:
    """Convert numpy/python document batch into a standardized Arrow table."""
    dims = embeddings.shape[1]
    flat = pa.array(embeddings.reshape(-1), type=pa.float32())
    emb_arr = pa.FixedSizeListArray.from_arrays(flat, dims)
    return pa.table(
        {
            "doc_id": pa.array(doc_ids, type=pa.string()),
            "text": pa.array(texts, type=pa.string()),
            "embedding": emb_arr,
            "status": pa.array(meta["status"].tolist(), type=pa.string()),
            "category": pa.array(meta["category"].tolist(), type=pa.string()),
            "tenant_id": pa.array(meta["tenant_id"].tolist(), type=pa.string()),
            "created_at": pa.array(meta["created_at"].tolist(), type=pa.string()),
            "created_at_ts": pa.array(meta["created_at_ts"], type=pa.int64()),
            "is_original": pa.array(is_original, type=pa.bool_()),
        },
        schema=schema,
    )


def write_queries_parquet(
    query_prefix: str,
    query_vecs: np.ndarray,
    sampled_texts: list[str],
    filter_templates: dict[str, dict[str, Any]],
    out_path: Path,
    rng: np.random.Generator,
) -> None:
    """Write standardized queries Parquet with 1024d vectors, En/Zh/Mixed text, and 4 filter specs."""
    q_count, dims = query_vecs.shape
    variants = extract_query_variants(sampled_texts, rng)
    q_tbl = pa.table(
        {
            "query_id": pa.array(
                [f"{query_prefix}_{i:05d}" for i in range(q_count)], type=pa.string()
            ),
            "query_embedding": pa.FixedSizeListArray.from_arrays(
                pa.array(query_vecs.reshape(-1), type=pa.float32()), dims
            ),
            "query_text_en": pa.array(variants["query_text_en"], type=pa.string()),
            "query_text_zh": pa.array(variants["query_text_zh"], type=pa.string()),
            "query_text_mixed": pa.array(variants["query_text_mixed"], type=pa.string()),
            "filter_50": pa.array(
                [json.dumps(filter_templates["selectivity_50"])] * q_count, type=pa.string()
            ),
            "filter_10": pa.array(
                [json.dumps(filter_templates["selectivity_10"])] * q_count, type=pa.string()
            ),
            "filter_1": pa.array(
                [json.dumps(filter_templates["selectivity_1"])] * q_count, type=pa.string()
            ),
            "filter_0_1": pa.array(
                [json.dumps(filter_templates["selectivity_0_1"])] * q_count, type=pa.string()
            ),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(q_tbl, out_path, compression="zstd")
