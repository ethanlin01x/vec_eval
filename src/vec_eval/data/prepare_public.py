"""Track 1: Public mixed Chinese + English 1024d dataset preparation.

Supports two modes:
1. `preembedded` (default, zero GPU): Streams `CohereLabs/wikipedia-2023-11-embed-multilingual-v3`
   (`zh` + `en` subsets, native 1024-dim float32 embeddings, >44M total passages).
2. `bge-m3` (optional `[ml]` extra): Streams `wikimedia/wikipedia` (`zh` + `en`) and encodes
   locally with `BAAI/bge-m3` (1024-dim).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm

from vec_eval.data.augment_prod import (
    _build_parquet_schema,
    _extract_query_variants,
    _to_arrow_table,
    l2_normalize,
)
from vec_eval.data.metadata import (
    MetadataConfig,
    _zipf_probs,
    calibrate_filter_templates,
    synthesize_metadata_batch,
)


def _format_size_tag(total_docs: int) -> str:
    if total_docs % 1_000_000 == 0:
        return f"{total_docs // 1_000_000}m"
    if total_docs % 1_000 == 0:
        return f"{total_docs // 1_000}k"
    return str(total_docs)


def _write_public_queries(
    query_vecs: np.ndarray,
    corpus_sample_texts: list[str],
    filter_templates: dict[str, dict[str, Any]],
    out_path: Path,
    rng: np.random.Generator,
) -> None:
    """Write standardized public queries Parquet with held-out 1024d vectors + En/Zh/Mixed text."""
    q_count, dims = query_vecs.shape
    chosen_idx = rng.integers(0, len(corpus_sample_texts), size=q_count)
    sampled_texts = [corpus_sample_texts[int(i)] for i in chosen_idx]
    variants = _extract_query_variants(sampled_texts, rng)

    q_tbl = pa.table(
        {
            "query_id": pa.array([f"pubq_{i:05d}" for i in range(q_count)], type=pa.string()),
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


def prepare_public_dataset(
    output_dir: str | Path = "data/processed/track1_public",
    total_docs: int = 10_000,
    zh_ratio: float = 0.65,
    source: str = "preembedded",
    hf_dataset: str = "CohereLabs/wikipedia-2023-11-embed-multilingual-v3",
    model_name: str = "BAAI/bge-m3",
    encode_batch_size: int = 128,
    write_batch_size: int = 5_000,
    num_queries: int = 1_000,
    seed: int = 42,
    meta_cfg: MetadataConfig | None = None,
) -> dict[str, Any]:
    """Stream mixed zh + en public Wikipedia passages into standardized 1024d Parquet files."""
    from datasets import load_dataset

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = _format_size_tag(total_docs)
    docs_path = out_dir / f"docs_{tag}.parquet"
    queries_path = out_dir / f"queries_{tag}.parquet"

    rng = np.random.default_rng(seed)
    meta_cfg = meta_cfg or MetadataConfig(seed=seed)
    tenant_probs = _zipf_probs(meta_cfg.num_tenants, meta_cfg.tenant_zipf_exponent)

    n_zh_target = int(total_docs * zh_ratio)
    n_en_target = total_docs - n_zh_target
    zh_taken = 0
    en_taken = 0

    corpus_sample_texts: list[str] = []
    meta_sample_frames: list[pd.DataFrame] = []

    if source == "preembedded":
        dims = 1024
        schema = _build_parquet_schema(dims)
        zh_stream = iter(load_dataset(hf_dataset, "zh", split="train", streaming=True))
        en_stream = iter(load_dataset(hf_dataset, "en", split="train", streaming=True))

        def _next_preembedded(lang: str) -> tuple[str, np.ndarray]:
            stream = zh_stream if lang == "zh" else en_stream
            while True:
                row = next(stream)
                title = str(row.get("title", "")).strip()
                body = str(row.get("text", "")).strip()
                emb = row.get("emb")
                if not body or emb is None or len(emb) != dims:
                    continue
                full_text = f"{title}\n{body}" if title else body
                return full_text, np.asarray(emb, dtype=np.float32)

        with pq.ParquetWriter(docs_path, schema, compression="zstd") as writer:
            written = 0
            pbar = tqdm(
                total=total_docs,
                desc=f"Streaming Track 1 ({hf_dataset}, {tag})",
                unit="docs",
            )
            while written < total_docs:
                cur = min(write_batch_size, total_docs - written)
                texts: list[str] = []
                vecs = np.empty((cur, dims), dtype=np.float32)
                for i in range(cur):
                    if zh_taken < n_zh_target and (
                        en_taken >= n_en_target or rng.random() < zh_ratio
                    ):
                        txt, v = _next_preembedded("zh")
                        zh_taken += 1
                    else:
                        txt, v = _next_preembedded("en")
                        en_taken += 1
                    texts.append(txt)
                    vecs[i] = v

                vecs = l2_normalize(vecs)
                doc_ids = [f"pub_{written + i:07d}" for i in range(cur)]
                meta = synthesize_metadata_batch(cur, rng, meta_cfg, tenant_probs)
                tbl = _to_arrow_table(
                    doc_ids,
                    texts,
                    vecs,
                    meta,
                    np.ones(cur, dtype=bool),
                    schema,
                )
                writer.write_table(tbl)

                if len(corpus_sample_texts) < max(num_queries * 2, 2000):
                    corpus_sample_texts.extend(texts[: min(500, cur)])
                if len(meta_sample_frames) < 5:
                    meta_sample_frames.append(
                        pd.DataFrame(
                            {
                                "status": meta["status"],
                                "category": meta["category"],
                                "tenant_id": meta["tenant_id"],
                                "created_at_ts": meta["created_at_ts"],
                            }
                        )
                    )

                written += cur
                pbar.update(cur)
            pbar.close()

        # Stream separate held-out passages as realistic query vectors (never identical to indexed docs)
        q_count = min(num_queries, total_docs)
        q_vecs = np.empty((q_count, dims), dtype=np.float32)
        for i in tqdm(range(q_count), desc="Streaming held-out query vectors", unit="queries"):
            lang = "zh" if rng.random() < zh_ratio else "en"
            _, v = _next_preembedded(lang)
            q_vecs[i] = v
        q_vecs = l2_normalize(q_vecs)

        sample_meta_df = pd.concat(meta_sample_frames, ignore_index=True)
        filter_templates = calibrate_filter_templates(sample_meta_df)
        _write_public_queries(
            query_vecs=q_vecs,
            corpus_sample_texts=corpus_sample_texts,
            filter_templates=filter_templates,
            out_path=queries_path,
            rng=np.random.default_rng(seed + 303),
        )

        return {
            "source": source,
            "hf_dataset": hf_dataset,
            "docs_path": str(docs_path),
            "queries_path": str(queries_path),
            "total_docs": written,
            "zh_docs": zh_taken,
            "en_docs": en_taken,
            "num_queries": q_count,
            "dims": dims,
            "filter_templates": filter_templates,
        }

    if source == "bge-m3":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "source='bge-m3' requires optional ML dependencies: pip install -r requirements-ml.txt"
            ) from exc

        model = SentenceTransformer(model_name)
        dims = int(model.get_sentence_embedding_dimension())
        schema = _build_parquet_schema(dims)

        zh_stream = iter(
            load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)
        )
        en_stream = iter(
            load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        )

        def _next_wiki(lang: str) -> str:
            stream = zh_stream if lang == "zh" else en_stream
            while True:
                row = next(stream)
                title = str(row.get("title", "")).strip()
                body = str(row.get("text", "")).strip()[:800]
                if len(body) >= 40:
                    return f"{title}\n{body}" if title else body

        with pq.ParquetWriter(docs_path, schema, compression="zstd") as writer:
            written = 0
            pbar = tqdm(total=total_docs, desc=f"Encoding Track 1 ({model_name})", unit="docs")
            while written < total_docs:
                cur = min(write_batch_size, total_docs - written)
                texts = []
                for _ in range(cur):
                    if zh_taken < n_zh_target and (
                        en_taken >= n_en_target or rng.random() < zh_ratio
                    ):
                        texts.append(_next_wiki("zh"))
                        zh_taken += 1
                    else:
                        texts.append(_next_wiki("en"))
                        en_taken += 1

                embs = model.encode(
                    texts,
                    batch_size=encode_batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ).astype(np.float32)
                embs = l2_normalize(embs)

                doc_ids = [f"pub_{written + i:07d}" for i in range(cur)]
                meta = synthesize_metadata_batch(cur, rng, meta_cfg, tenant_probs)
                tbl = _to_arrow_table(
                    doc_ids,
                    texts,
                    embs,
                    meta,
                    np.ones(cur, dtype=bool),
                    schema,
                )
                writer.write_table(tbl)

                if len(corpus_sample_texts) < max(num_queries * 2, 2000):
                    corpus_sample_texts.extend(texts[: min(500, cur)])
                if len(meta_sample_frames) < 5:
                    meta_sample_frames.append(
                        pd.DataFrame(
                            {
                                "status": meta["status"],
                                "category": meta["category"],
                                "tenant_id": meta["tenant_id"],
                                "created_at_ts": meta["created_at_ts"],
                            }
                        )
                    )
                written += cur
                pbar.update(cur)
            pbar.close()

        q_count = min(num_queries, total_docs)
        held_out_texts = [
            _next_wiki("zh" if rng.random() < zh_ratio else "en") for _ in range(q_count)
        ]
        q_vecs = l2_normalize(
            model.encode(
                held_out_texts,
                batch_size=encode_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
        )
        sample_meta_df = pd.concat(meta_sample_frames, ignore_index=True)
        filter_templates = calibrate_filter_templates(sample_meta_df)
        _write_public_queries(
            query_vecs=q_vecs,
            corpus_sample_texts=corpus_sample_texts,
            filter_templates=filter_templates,
            out_path=queries_path,
            rng=np.random.default_rng(seed + 303),
        )
        return {
            "source": source,
            "model": model_name,
            "docs_path": str(docs_path),
            "queries_path": str(queries_path),
            "total_docs": written,
            "zh_docs": zh_taken,
            "en_docs": en_taken,
            "num_queries": q_count,
            "dims": dims,
            "filter_templates": filter_templates,
        }

    raise ValueError(f"Unsupported public dataset source '{source}'. Use 'preembedded' or 'bge-m3'.")


def run_public_from_config(
    config_path: str | Path,
    total_docs_override: int | None = None,
    source_override: str | None = None,
) -> dict[str, Any]:
    """Run Track 1 preparation from a YAML config file."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pub = cfg["public_dataset"]
    meta_raw = cfg.get("metadata_synthesis", {})
    meta_cfg = MetadataConfig(
        seed=int(meta_raw.get("seed", 42)),
        status_active_ratio=float(meta_raw.get("status_active_ratio", 0.50)),
        num_categories=int(meta_raw.get("num_categories", 20)),
        num_tenants=int(meta_raw.get("num_tenants", 1000)),
        tenant_zipf_exponent=float(meta_raw.get("tenant_zipf_exponent", 1.05)),
        time_span_days=int(meta_raw.get("time_span_days", 365)),
        start_date=str(meta_raw.get("start_date", "2025-01-01T00:00:00Z")),
    )
    return prepare_public_dataset(
        output_dir=pub["output_dir"],
        total_docs=int(total_docs_override or pub["total_docs"]),
        zh_ratio=float(pub.get("zh_ratio", 0.65)),
        source=str(source_override or pub.get("source", "preembedded")),
        hf_dataset=str(pub.get("hf_dataset", "CohereLabs/wikipedia-2023-11-embed-multilingual-v3")),
        model_name=str(pub.get("model_name", "BAAI/bge-m3")),
        write_batch_size=int(pub.get("write_batch_size", 5000)),
        num_queries=int(pub.get("num_queries", 1000)),
        seed=int(pub.get("seed", 42)),
        meta_cfg=meta_cfg,
    )
