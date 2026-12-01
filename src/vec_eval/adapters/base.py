"""Abstract base adapter defining unified ingestion and retrieval contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    text: str
    embedding: list[float]
    status: str
    category: str
    tenant_id: str
    created_at: str
    created_at_ts: int


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float


class VectorDBAdapter(ABC):
    """Unified interface implemented by PostgreSQL, MongoDB, and Elasticsearch adapters."""

    name: str

    @abstractmethod
    def connect(self) -> None:
        """Open connection / pool and verify DB health."""

    @abstractmethod
    def close(self) -> None:
        """Release all client connections."""

    @abstractmethod
    def reset_schema(
        self,
        dims: int,
        create_indexes_first: bool = False,
        quantization: str = "fp32",
    ) -> None:
        """Drop and recreate table/collection/index cleanly."""

    @abstractmethod
    def bulk_insert(self, docs: Sequence[DocumentRecord]) -> None:
        """Insert a batch of documents (optimized for bulk load)."""

    @abstractmethod
    def create_indexes(self, quantization: str = "fp32") -> dict[str, float]:
        """Build FTS, ANN, and metadata indexes and return per-index build times (sec)."""

    @abstractmethod
    def wait_until_searchable(self, expected_count: int | None = None, timeout_sec: float = 600.0) -> float:
        """Wait until all ingested docs and indexes are queryable; returns wait seconds."""

    @abstractmethod
    def upsert(self, docs: Sequence[DocumentRecord]) -> None:
        """Insert or update documents (incremental streaming)."""

    @abstractmethod
    def delete(self, doc_ids: Sequence[str]) -> None:
        """Delete documents by doc_id."""

    @abstractmethod
    def search_ann(
        self,
        vector: Sequence[float],
        k: int,
        effort: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Execute Approximate Nearest Neighbor search with optional metadata filters."""

    @abstractmethod
    def search_fts(
        self,
        query_text: str,
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Execute Full-Text Search (tsvector / BM25) on raw text with optional metadata filters."""

    @abstractmethod
    def get_storage_stats(self) -> dict[str, Any]:
        """Return disk footprint breakdown (data, fts_index, ann_index, total) in bytes."""

    @abstractmethod
    def run_maintenance(self) -> dict[str, float]:
        """Run engine-specific post-churn maintenance (VACUUM / _forcemerge / compact)."""
