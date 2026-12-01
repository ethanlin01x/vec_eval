"""Shared workload record builders."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np

from vec_eval.adapters.base import DocumentRecord


def batch_to_records(batch_dict: dict[str, list[Any]]) -> list[DocumentRecord]:
    """Convert an Arrow pydict batch into a list of immutable DocumentRecord objects."""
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


def make_probe_doc(
    doc_id: str,
    unique_token: str,
    dims: int,
    rng: np.random.Generator,
) -> DocumentRecord:
    """Create a normalized synthetic document with a unique FTS token for incremental/freshness probes."""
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
