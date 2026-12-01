"""Multi-shard Scatter-Gather and Tenant-Targeted Router adapter for PostgreSQL & MongoDB."""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from vec_eval.adapters.base import DocumentRecord, SearchHit, VectorDBAdapter


def consistent_shard_index(key: str, shard_count: int) -> int:
    """Deterministic hash routing using blake2b."""
    if shard_count <= 1:
        return 0
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % shard_count


class ShardedAdapter(VectorDBAdapter):
    """Wraps S independent shard adapters with Scatter-Gather or Tenant-Targeted routing.

    Supports:
    - routing_strategy="doc_id": uniform write distribution; every query fans out to all S shards.
    - routing_strategy="tenant_id": writes partitioned by tenant_id; queries with filters["tenant_id"]
      route directly to 1 shard (Targeted Routing), while unfiltered queries scatter-gather all S shards.
    """

    def __init__(
        self,
        name: str,
        shards: Sequence[VectorDBAdapter],
        routing_strategy: str = "doc_id",
        per_shard_k_multiplier: float = 1.0,
        max_fanout_workers: int | None = None,
    ) -> None:
        if not shards:
            raise ValueError("ShardedAdapter requires at least 1 shard adapter.")
        if routing_strategy not in ("doc_id", "tenant_id"):
            raise ValueError("routing_strategy must be 'doc_id' or 'tenant_id'.")
        self.name = name
        self.shards = list(shards)
        self.shard_count = len(self.shards)
        self.routing_strategy = routing_strategy
        self.per_shard_k_multiplier = max(1.0, float(per_shard_k_multiplier))
        self._executor = ThreadPoolExecutor(
            max_workers=max_fanout_workers or max(4, self.shard_count * 4)
        )
        self._doc_counts: list[int] = [0] * self.shard_count
        self._count_lock = threading.Lock()

    def _shard_for_doc(self, doc: DocumentRecord) -> int:
        key = doc.tenant_id if self.routing_strategy == "tenant_id" else doc.doc_id
        return consistent_shard_index(key, self.shard_count)

    def _target_shards_for_query(self, filters: dict[str, Any] | None) -> list[int]:
        if self.routing_strategy == "tenant_id" and filters and "tenant_id" in filters:
            return [consistent_shard_index(str(filters["tenant_id"]), self.shard_count)]
        return list(range(self.shard_count))

    def connect(self) -> None:
        futs = [self._executor.submit(s.connect) for s in self.shards]
        for f in futs:
            f.result()

    def close(self) -> None:
        for s in self.shards:
            s.close()
        self._executor.shutdown(wait=False)

    def reset_schema(
        self,
        dims: int,
        create_indexes_first: bool = False,
        quantization: str = "fp32",
    ) -> None:
        with self._count_lock:
            self._doc_counts = [0] * self.shard_count
        futs = [
            self._executor.submit(s.reset_schema, dims, create_indexes_first, quantization)
            for s in self.shards
        ]
        for f in futs:
            f.result()

    def bulk_insert(self, docs: Sequence[DocumentRecord]) -> None:
        if not docs:
            return
        buckets: list[list[DocumentRecord]] = [[] for _ in range(self.shard_count)]
        for d in docs:
            buckets[self._shard_for_doc(d)].append(d)

        futs = []
        for idx, b in enumerate(buckets):
            if b:
                futs.append((idx, len(b), self._executor.submit(self.shards[idx].bulk_insert, b)))
        for idx, cnt, f in futs:
            f.result()
            with self._count_lock:
                self._doc_counts[idx] += cnt

    def create_indexes(self, quantization: str = "fp32") -> dict[str, float]:
        futs = [self._executor.submit(s.create_indexes, quantization) for s in self.shards]
        per_shard = [f.result() for f in futs]
        # Parallel build wall-clock time is governed by the slowest shard (max)
        keys = set().union(*(d.keys() for d in per_shard))
        return {k: round(max(d.get(k, 0.0) for d in per_shard), 3) for k in sorted(keys)}

    def wait_until_searchable(
        self, expected_count: int | None = None, timeout_sec: float = 600.0
    ) -> float:
        futs = [
            self._executor.submit(s.wait_until_searchable, None, timeout_sec)
            for s in self.shards
        ]
        waits = [f.result() for f in futs]
        return round(max(waits) if waits else 0.0, 3)

    def upsert(self, docs: Sequence[DocumentRecord]) -> None:
        if not docs:
            return
        buckets: list[list[DocumentRecord]] = [[] for _ in range(self.shard_count)]
        for d in docs:
            buckets[self._shard_for_doc(d)].append(d)
        futs = [
            self._executor.submit(self.shards[idx].upsert, b)
            for idx, b in enumerate(buckets)
            if b
        ]
        for f in futs:
            f.result()

    def delete(self, doc_ids: Sequence[str]) -> None:
        if not doc_ids:
            return
        if self.routing_strategy == "doc_id":
            buckets: list[list[str]] = [[] for _ in range(self.shard_count)]
            for did in doc_ids:
                buckets[consistent_shard_index(did, self.shard_count)].append(did)
            futs = [
                self._executor.submit(self.shards[idx].delete, b)
                for idx, b in enumerate(buckets)
                if b
            ]
        else:
            # When sharded by tenant_id, delete-by-id fans out across all shards
            futs = [self._executor.submit(s.delete, doc_ids) for s in self.shards]
        for f in futs:
            f.result()

    def search_ann(
        self,
        vector: Sequence[float],
        k: int,
        effort: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        targets = self._target_shards_for_query(filters)
        if len(targets) == 1:
            return self.shards[targets[0]].search_ann(vector, k=k, effort=effort, filters=filters)

        shard_k = int(math.ceil(k * self.per_shard_k_multiplier))
        futs = [
            self._executor.submit(
                self.shards[idx].search_ann, vector, shard_k, effort, filters
            )
            for idx in targets
        ]
        merged: list[SearchHit] = []
        for f in futs:
            merged.extend(f.result())
        merged.sort(key=lambda h: h.score, reverse=True)
        return merged[:k]

    def search_fts(
        self,
        query_text: str,
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        targets = self._target_shards_for_query(filters)
        if len(targets) == 1:
            return self.shards[targets[0]].search_fts(query_text, k=k, filters=filters)

        shard_k = int(math.ceil(k * self.per_shard_k_multiplier))
        futs = [
            self._executor.submit(self.shards[idx].search_fts, query_text, shard_k, filters)
            for idx in targets
        ]
        merged: list[SearchHit] = []
        for f in futs:
            merged.extend(f.result())
        merged.sort(key=lambda h: h.score, reverse=True)
        return merged[:k]

    def get_shard_distribution(self) -> dict[str, Any]:
        with self._count_lock:
            counts = list(self._doc_counts)
        per_shard = {f"shard_{i}": counts[i] for i in range(self.shard_count)}
        mean_cnt = sum(counts) / len(counts) if counts else 0.0
        skew = round(max(counts) / mean_cnt, 3) if mean_cnt > 0 else 1.0
        return {
            "shard_count": self.shard_count,
            "routing_strategy": self.routing_strategy,
            "per_shard_docs": per_shard,
            "doc_skew_max_over_mean": skew,
        }

    def get_storage_stats(self) -> dict[str, Any]:
        futs = [self._executor.submit(s.get_storage_stats) for s in self.shards]
        per_shard_stats = [f.result() for f in futs]
        total_bytes = sum(
            int(st.get("total_bytes", st.get("total_mongod_bytes", 0))) for st in per_shard_stats
        )
        return {
            "shard_count": self.shard_count,
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 4),
            "shard_distribution": self.get_shard_distribution(),
            "per_shard": per_shard_stats,
        }

    def run_maintenance(self) -> dict[str, float]:
        futs = [self._executor.submit(s.run_maintenance) for s in self.shards]
        per_shard = [f.result() for f in futs]
        keys = set().union(*(d.keys() for d in per_shard))
        return {k: round(max(d.get(k, 0.0) for d in per_shard), 3) for k in sorted(keys)}
