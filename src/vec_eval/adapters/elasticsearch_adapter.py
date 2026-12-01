"""Elasticsearch 8.x (free Basic) HNSW + BM25 (cjk analyzer) adapter."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from elasticsearch import Elasticsearch, helpers

from vec_eval.adapters.base import DocumentRecord, SearchHit, VectorDBAdapter


class ElasticsearchAdapter(VectorDBAdapter):
    name = "elasticsearch"

    def __init__(
        self,
        url: str = "http://127.0.0.1:9200",
        index_name: str = "documents",
        refresh_interval: str = "1s",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 128,
        pool_maxsize: int = 64,
        number_of_shards: int = 1,
        routing_strategy: str = "doc_id",
        fts_search_type: str = "query_then_fetch",
    ) -> None:
        self.url = url
        self.index_name = index_name
        self.refresh_interval = refresh_interval
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.pool_maxsize = pool_maxsize
        self.number_of_shards = max(1, int(number_of_shards))
        self.routing_strategy = routing_strategy
        self.fts_search_type = fts_search_type
        self.client: Elasticsearch | None = None
        self.dims: int = 1024
        self.quantization: str = "fp32"

    def connect(self) -> None:
        self.client = Elasticsearch(
            self.url,
            max_retries=3,
            retry_on_timeout=True,
            request_timeout=120,
            connections_per_node=self.pool_maxsize,
        )
        if not self.client.ping():
            raise ConnectionError(f"Unable to reach Elasticsearch at {self.url}")

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def _es_index_type(self, quantization: str) -> str:
        mapping = {
            "fp32": "hnsw",
            "fp16": "int8_hnsw",  # ES uses int8_hnsw / bbq_hnsw for quantized HNSW
            "int8": "int8_hnsw",
            "binary": "bbq_hnsw",
        }
        return mapping.get(quantization, "hnsw")

    def reset_schema(
        self,
        dims: int,
        create_indexes_first: bool = False,
        quantization: str = "fp32",
    ) -> None:
        assert self.client is not None
        self.dims = dims
        self.quantization = quantization
        if self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)

        # In load_then_index mode, disable refresh during bulk load, then re-enable in create_indexes()
        initial_refresh = self.refresh_interval if create_indexes_first else "-1"
        vec_index_type = self._es_index_type(quantization)

        body = {
            "settings": {
                "number_of_shards": self.number_of_shards,
                "number_of_replicas": 0,
                "refresh_interval": initial_refresh,
            },
            "mappings": {
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "text": {"type": "text", "analyzer": "cjk"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": dims,
                        "index": True,
                        "similarity": "cosine",
                        "index_options": {
                            "type": vec_index_type,
                            "m": self.hnsw_m,
                            "ef_construction": self.hnsw_ef_construction,
                        },
                    },
                    "status": {"type": "keyword"},
                    "category": {"type": "keyword"},
                    "tenant_id": {"type": "keyword"},
                    "created_at": {"type": "date"},
                    "created_at_ts": {"type": "long"},
                }
            },
        }
        self.client.indices.create(index=self.index_name, body=body)

    def _to_action(self, d: DocumentRecord) -> dict[str, Any]:
        action: dict[str, Any] = {
            "_op_type": "index",
            "_index": self.index_name,
            "_id": d.doc_id,
            "_source": {
                "doc_id": d.doc_id,
                "text": d.text,
                "embedding": d.embedding,
                "status": d.status,
                "category": d.category,
                "tenant_id": d.tenant_id,
                "created_at": d.created_at,
                "created_at_ts": d.created_at_ts,
            },
        }
        if self.routing_strategy == "tenant_id":
            action["routing"] = d.tenant_id
        return action

    def bulk_insert(self, docs: Sequence[DocumentRecord]) -> None:
        assert self.client is not None
        if not docs:
            return
        actions = [self._to_action(d) for d in docs]
        if len(actions) >= 500:
            for ok, info in helpers.parallel_bulk(
                self.client, actions, thread_count=4, chunk_size=250, raise_on_error=True
            ):
                if not ok:
                    raise RuntimeError(f"Elasticsearch bulk error: {info}")
        else:
            helpers.bulk(self.client, actions, chunk_size=len(actions), raise_on_error=True)

    def create_indexes(self, quantization: str = "fp32") -> dict[str, float]:
        """Restore refresh_interval and force a refresh/flush so segments are searchable."""
        assert self.client is not None
        t0 = time.perf_counter()
        self.client.indices.put_settings(
            index=self.index_name,
            body={"index": {"refresh_interval": self.refresh_interval}},
        )
        self.client.indices.refresh(index=self.index_name)
        refresh_sec = round(time.perf_counter() - t0, 3)
        # ES builds inverted + HNSW segments incrementally during ingest + refresh
        return {"refresh_and_publish_sec": refresh_sec, "fts_index_sec": 0.0, "ann_index_sec": 0.0}

    def wait_until_searchable(
        self, expected_count: int | None = None, timeout_sec: float = 600.0
    ) -> float:
        assert self.client is not None
        t0 = time.perf_counter()
        self.client.indices.refresh(index=self.index_name)
        if expected_count is not None:
            while time.perf_counter() - t0 < timeout_sec:
                cnt = int(self.client.count(index=self.index_name)["count"])
                if cnt >= expected_count:
                    break
                time.sleep(0.5)
        return round(time.perf_counter() - t0, 3)

    def upsert(self, docs: Sequence[DocumentRecord]) -> None:
        assert self.client is not None
        if not docs:
            return
        if len(docs) == 1:
            d = docs[0]
            kwargs: dict[str, Any] = {
                "index": self.index_name,
                "id": d.doc_id,
                "document": self._to_action(d)["_source"],
            }
            if self.routing_strategy == "tenant_id":
                kwargs["routing"] = d.tenant_id
            self.client.index(**kwargs)
        else:
            self.bulk_insert(docs)

    def delete(self, doc_ids: Sequence[str]) -> None:
        assert self.client is not None
        if not doc_ids:
            return
        actions = [
            {"_op_type": "delete", "_index": self.index_name, "_id": did} for did in doc_ids
        ]
        helpers.bulk(self.client, actions, raise_on_error=False)

    def _build_es_filter(self, filters: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not filters:
            return []
        clauses: list[dict[str, Any]] = []
        if "status" in filters:
            clauses.append({"term": {"status": filters["status"]}})
        if "category" in filters:
            clauses.append({"term": {"category": filters["category"]}})
        if "category_in" in filters:
            clauses.append({"terms": {"category": list(filters["category_in"])}})
        if "tenant_id" in filters:
            clauses.append({"term": {"tenant_id": filters["tenant_id"]}})
        if "created_at_gte" in filters or "created_at_lte" in filters:
            rng: dict[str, int] = {}
            if "created_at_gte" in filters:
                rng["gte"] = int(filters["created_at_gte"])
            if "created_at_lte" in filters:
                rng["lte"] = int(filters["created_at_lte"])
            clauses.append({"range": {"created_at_ts": rng}})
        return clauses

    def search_ann(
        self,
        vector: Sequence[float],
        k: int,
        effort: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        assert self.client is not None
        num_candidates = max(int(effort), int(k))
        knn_query: dict[str, Any] = {
            "field": "embedding",
            "query_vector": list(vector),
            "k": int(k),
            "num_candidates": num_candidates,
        }
        filter_clauses = self._build_es_filter(filters)
        if filter_clauses:
            knn_query["filter"] = filter_clauses

        search_kwargs: dict[str, Any] = {
            "index": self.index_name,
            "body": {"size": int(k), "_source": False, "knn": knn_query},
        }
        if self.routing_strategy == "tenant_id" and filters and "tenant_id" in filters:
            search_kwargs["routing"] = str(filters["tenant_id"])

        resp = self.client.search(**search_kwargs)
        return [
            SearchHit(doc_id=str(h["_id"]), score=float(h["_score"] or 0.0))
            for h in resp["hits"]["hits"]
        ]

    def search_fts(
        self,
        query_text: str,
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        assert self.client is not None
        filter_clauses = self._build_es_filter(filters)
        bool_query: dict[str, Any] = {
            "must": [{"match": {"text": {"query": query_text}}}]
        }
        if filter_clauses:
            bool_query["filter"] = filter_clauses

        search_kwargs: dict[str, Any] = {
            "index": self.index_name,
            "search_type": self.fts_search_type,
            "body": {"size": int(k), "_source": False, "query": {"bool": bool_query}},
        }
        if self.routing_strategy == "tenant_id" and filters and "tenant_id" in filters:
            search_kwargs["routing"] = str(filters["tenant_id"])

        resp = self.client.search(**search_kwargs)
        return [
            SearchHit(doc_id=str(h["_id"]), score=float(h["_score"] or 0.0))
            for h in resp["hits"]["hits"]
        ]

    def get_shard_distribution(self) -> dict[str, Any]:
        """Return per-shard document counts and doc skew ratio from Elasticsearch _cat/shards."""
        assert self.client is not None
        shards = self.client.cat.shards(index=self.index_name, format="json")
        per_shard: dict[str, int] = {}
        for s in shards:
            if s.get("prirep") == "p":
                sid = f"shard_{s.get('shard', '0')}"
                per_shard[sid] = int(s.get("docs") or 0)
        counts = list(per_shard.values())
        mean_cnt = sum(counts) / len(counts) if counts else 0.0
        skew = round(max(counts) / mean_cnt, 3) if mean_cnt > 0 else 1.0
        return {
            "shard_count": len(per_shard),
            "routing_strategy": self.routing_strategy,
            "per_shard_docs": per_shard,
            "doc_skew_max_over_mean": skew,
        }

    def get_storage_stats(self) -> dict[str, Any]:
        assert self.client is not None
        stats = self.client.indices.stats(index=self.index_name, metric="store,segments,docs")
        primaries = stats["indices"][self.index_name]["primaries"]
        total_bytes = int(primaries["store"]["size_in_bytes"])
        return {
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 4),
            "docs_count": int(primaries["docs"]["count"]),
            "docs_deleted": int(primaries["docs"]["deleted"]),
            "segments_count": int(primaries["segments"]["count"]),
            "segments_memory_bytes": int(primaries["segments"]["memory_in_bytes"]),
        }

    def run_maintenance(self) -> dict[str, float]:
        assert self.client is not None
        t0 = time.perf_counter()
        self.client.indices.forcemerge(index=self.index_name, max_num_segments=1)
        return {"forcemerge_sec": round(time.perf_counter() - t0, 3)}
