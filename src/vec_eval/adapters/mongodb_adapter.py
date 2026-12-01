"""MongoDB Community 8.x + mongot Community Search ($vectorSearch + $search BM25) adapter."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from pymongo import MongoClient, ReplaceOne
from pymongo.collection import Collection
from pymongo.operations import SearchIndexModel

from vec_eval.adapters.base import DocumentRecord, SearchHit, VectorDBAdapter


class MongoDBAdapter(VectorDBAdapter):
    name = "mongodb"

    VECTOR_INDEX_NAME = "vec_eval_ann"
    FTS_INDEX_NAME = "vec_eval_fts"

    def __init__(
        self,
        uri: str = "mongodb://veceval:veceval@127.0.0.1:27017/?authSource=admin&directConnection=true",
        database: str = "veceval",
        collection: str = "documents",
        max_pool_size: int = 64,
    ) -> None:
        self.uri = uri
        self.database_name = database
        self.collection_name = collection
        self.max_pool_size = max_pool_size
        self.client: MongoClient | None = None
        self.col: Collection | None = None
        self.dims: int = 1024
        self.quantization: str = "fp32"

    def connect(self) -> None:
        self.client = MongoClient(self.uri, maxPoolSize=self.max_pool_size)
        self.client.admin.command("ping")
        self.col = self.client[self.database_name][self.collection_name]

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
            self.col = None

    def _mongo_quantization(self, quantization: str) -> str:
        mapping = {
            "fp32": "none",
            "fp16": "scalar",
            "int8": "scalar",
            "binary": "binary",
        }
        return mapping.get(quantization, "none")

    def reset_schema(
        self,
        dims: int,
        create_indexes_first: bool = False,
        quantization: str = "fp32",
    ) -> None:
        assert self.client is not None
        self.dims = dims
        self.quantization = quantization
        db = self.client[self.database_name]
        db.drop_collection(self.collection_name)
        db.create_collection(self.collection_name)
        self.col = db[self.collection_name]

        if create_indexes_first:
            self.create_indexes(quantization=quantization)

    def _to_doc(self, d: DocumentRecord) -> dict[str, Any]:
        return {
            "_id": d.doc_id,
            "doc_id": d.doc_id,
            "text": d.text,
            "embedding": d.embedding,
            "status": d.status,
            "category": d.category,
            "tenant_id": d.tenant_id,
            "created_at": d.created_at,
            "created_at_ts": int(d.created_at_ts),
        }

    def bulk_insert(self, docs: Sequence[DocumentRecord]) -> None:
        assert self.col is not None
        if not docs:
            return
        self.col.insert_many([self._to_doc(d) for d in docs], ordered=False)

    def _wait_search_index_ready(self, index_name: str, timeout_sec: float = 5400.0) -> float:
        assert self.col is not None
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_sec:
            indexes = list(self.col.list_search_indexes(name=index_name))
            if indexes:
                idx = indexes[0]
                if idx.get("queryable") is True or idx.get("status") == "READY":
                    return round(time.perf_counter() - t0, 3)
                if idx.get("status") == "FAILED":
                    raise RuntimeError(f"MongoDB search index '{index_name}' FAILED: {idx}")
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for MongoDB search index '{index_name}' to be READY.")

    def create_indexes(self, quantization: str = "fp32") -> dict[str, float]:
        assert self.col is not None
        self.quantization = quantization
        timings: dict[str, float] = {}

        # Standard B-Tree indexes on mongod for reference/deletes
        t0 = time.perf_counter()
        self.col.create_index("tenant_id")
        self.col.create_index("category")
        self.col.create_index("status")
        self.col.create_index("created_at_ts")
        timings["meta_index_sec"] = round(time.perf_counter() - t0, 3)

        # mongot FTS BM25 index (lucene.cjk directly consumes raw mixed zh/en text)
        fts_model = SearchIndexModel(
            name=self.FTS_INDEX_NAME,
            type="search",
            definition={
                "analyzer": "lucene.cjk",
                "searchAnalyzer": "lucene.cjk",
                "mappings": {
                    "dynamic": False,
                    "fields": {
                        "text": {"type": "string", "analyzer": "lucene.cjk"},
                        "status": {"type": "token"},
                        "category": {"type": "token"},
                        "tenant_id": {"type": "token"},
                        "created_at_ts": {"type": "number"},
                    },
                },
            },
        )
        t0 = time.perf_counter()
        self.col.create_search_index(model=fts_model)
        timings["fts_index_sec"] = self._wait_search_index_ready(self.FTS_INDEX_NAME)

        # mongot Vector Search HNSW index with filter fields & optional quantization
        vec_field: dict[str, Any] = {
            "type": "vector",
            "path": "embedding",
            "numDimensions": self.dims,
            "similarity": "cosine",
        }
        q_mode = self._mongo_quantization(quantization)
        if q_mode != "none":
            vec_field["quantization"] = q_mode

        vec_model = SearchIndexModel(
            name=self.VECTOR_INDEX_NAME,
            type="vectorSearch",
            definition={
                "fields": [
                    vec_field,
                    {"type": "filter", "path": "status"},
                    {"type": "filter", "path": "category"},
                    {"type": "filter", "path": "tenant_id"},
                    {"type": "filter", "path": "created_at_ts"},
                ]
            },
        )
        t0 = time.perf_counter()
        self.col.create_search_index(model=vec_model)
        timings["ann_index_sec"] = self._wait_search_index_ready(self.VECTOR_INDEX_NAME)

        return timings

    def wait_until_searchable(
        self, expected_count: int | None = None, timeout_sec: float = 600.0
    ) -> float:
        t0 = time.perf_counter()
        self._wait_search_index_ready(self.FTS_INDEX_NAME, timeout_sec=timeout_sec)
        self._wait_search_index_ready(self.VECTOR_INDEX_NAME, timeout_sec=timeout_sec)
        return round(time.perf_counter() - t0, 3)

    def upsert(self, docs: Sequence[DocumentRecord]) -> None:
        assert self.col is not None
        if not docs:
            return
        if len(docs) == 1:
            doc = self._to_doc(docs[0])
            self.col.replace_one({"_id": doc["_id"]}, doc, upsert=True)
        else:
            ops = [ReplaceOne({"_id": d.doc_id}, self._to_doc(d), upsert=True) for d in docs]
            self.col.bulk_write(ops, ordered=False)

    def delete(self, doc_ids: Sequence[str]) -> None:
        assert self.col is not None
        if not doc_ids:
            return
        self.col.delete_many({"_id": {"$in": list(doc_ids)}})

    def _build_vector_filter(self, filters: dict[str, Any] | None) -> dict[str, Any]:
        if not filters:
            return {}
        conds: dict[str, Any] = {}
        if "status" in filters:
            conds["status"] = {"$eq": filters["status"]}
        if "category" in filters:
            conds["category"] = {"$eq": filters["category"]}
        if "category_in" in filters:
            conds["category"] = {"$in": list(filters["category_in"])}
        if "tenant_id" in filters:
            conds["tenant_id"] = {"$eq": filters["tenant_id"]}
        if "created_at_gte" in filters or "created_at_lte" in filters:
            rng: dict[str, int] = {}
            if "created_at_gte" in filters:
                rng["$gte"] = int(filters["created_at_gte"])
            if "created_at_lte" in filters:
                rng["$lte"] = int(filters["created_at_lte"])
            conds["created_at_ts"] = rng
        return conds

    def _build_fts_filters(self, filters: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not filters:
            return []
        clauses: list[dict[str, Any]] = []
        if "status" in filters:
            clauses.append({"equals": {"path": "status", "value": filters["status"]}})
        if "category" in filters:
            clauses.append({"equals": {"path": "category", "value": filters["category"]}})
        if "category_in" in filters:
            clauses.append({"in": {"path": "category", "value": list(filters["category_in"])}})
        if "tenant_id" in filters:
            clauses.append({"equals": {"path": "tenant_id", "value": filters["tenant_id"]}})
        if "created_at_gte" in filters or "created_at_lte" in filters:
            rng: dict[str, Any] = {"path": "created_at_ts"}
            if "created_at_gte" in filters:
                rng["gte"] = int(filters["created_at_gte"])
            if "created_at_lte" in filters:
                rng["lte"] = int(filters["created_at_lte"])
            clauses.append({"range": rng})
        return clauses

    def search_ann(
        self,
        vector: Sequence[float],
        k: int,
        effort: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        assert self.col is not None
        vs_stage: dict[str, Any] = {
            "index": self.VECTOR_INDEX_NAME,
            "path": "embedding",
            "queryVector": list(vector),
            "numCandidates": max(int(effort), int(k)),
            "limit": int(k),
        }
        v_filter = self._build_vector_filter(filters)
        if v_filter:
            vs_stage["filter"] = v_filter

        pipeline = [
            {"$vectorSearch": vs_stage},
            {"$project": {"_id": 1, "score": {"$meta": "vectorSearchScore"}}},
        ]
        rows = list(self.col.aggregate(pipeline))
        return [SearchHit(doc_id=str(r["_id"]), score=float(r.get("score", 0.0))) for r in rows]

    def search_fts(
        self,
        query_text: str,
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        assert self.col is not None
        f_clauses = self._build_fts_filters(filters)
        if f_clauses:
            search_stage: dict[str, Any] = {
                "index": self.FTS_INDEX_NAME,
                "compound": {
                    "must": [{"text": {"query": query_text, "path": "text"}}],
                    "filter": f_clauses,
                },
            }
        else:
            search_stage = {
                "index": self.FTS_INDEX_NAME,
                "text": {"query": query_text, "path": "text"},
            }

        pipeline = [
            {"$search": search_stage},
            {"$limit": int(k)},
            {"$project": {"_id": 1, "score": {"$meta": "searchScore"}}},
        ]
        rows = list(self.col.aggregate(pipeline))
        return [SearchHit(doc_id=str(r["_id"]), score=float(r.get("score", 0.0))) for r in rows]

    def get_storage_stats(self) -> dict[str, Any]:
        assert self.client is not None
        db = self.client[self.database_name]
        stats = db.command("collStats", self.collection_name)
        storage_bytes = int(stats.get("storageSize", 0))
        index_bytes = int(stats.get("totalIndexSize", 0))
        total_bytes = storage_bytes + index_bytes
        return {
            "mongod_storage_bytes": storage_bytes,
            "mongod_index_bytes": index_bytes,
            "total_mongod_bytes": total_bytes,
            "total_mongod_gib": round(total_bytes / (1024**3), 4),
            "docs_count": int(stats.get("count", 0)),
        }

    def run_maintenance(self) -> dict[str, float]:
        assert self.client is not None
        t0 = time.perf_counter()
        self.client[self.database_name].command("compact", self.collection_name, force=True)
        return {"compact_sec": round(time.perf_counter() - t0, 3)}
