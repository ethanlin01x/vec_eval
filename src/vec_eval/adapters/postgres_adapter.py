"""PostgreSQL 17 + pgvector (HNSW) + native tsvector/GIN adapter."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import psycopg
from psycopg_pool import ConnectionPool

from vec_eval.adapters.base import DocumentRecord, SearchHit, VectorDBAdapter


def _vec_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _bit_literal(vec: Sequence[float]) -> str:
    return "".join("1" if x >= 0.0 else "0" for x in vec)


class PostgresAdapter(VectorDBAdapter):
    name = "postgres"

    def __init__(
        self,
        dsn: str,
        table_name: str = "documents",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 128,
        pool_max_size: int = 64,
    ) -> None:
        self.dsn = dsn
        self.table_name = table_name
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.pool_max_size = pool_max_size
        self.pool: ConnectionPool | None = None
        self.dims: int = 1024
        self.quantization: str = "fp32"

    def connect(self) -> None:
        self.pool = ConnectionPool(
            conninfo=self.dsn,
            min_size=2,
            max_size=self.pool_max_size,
            open=True,
        )
        with self.pool.connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool = None

    def _emb_col_type(self, dims: int, quantization: str) -> str:
        if quantization == "fp16":
            return f"halfvec({dims})"
        # For fp32 and binary (store fp32 for rescore + bit expression index for binary)
        return f"vector({dims})"

    def reset_schema(
        self,
        dims: int,
        create_indexes_first: bool = False,
        quantization: str = "fp32",
    ) -> None:
        assert self.pool is not None
        self.dims = dims
        self.quantization = quantization
        col_type = self._emb_col_type(dims, quantization)
        tbl = self.table_name

        with self.pool.connection() as conn:
            conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE;")
            conn.execute(
                f"""
                CREATE TABLE {tbl} (
                    doc_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    text_tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
                    embedding {col_type} NOT NULL,
                    status TEXT NOT NULL,
                    category TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    created_at_ts BIGINT NOT NULL
                );
                """
            )
            conn.commit()

        if create_indexes_first:
            self.create_indexes(quantization=quantization)

    def bulk_insert(self, docs: Sequence[DocumentRecord]) -> None:
        assert self.pool is not None
        if not docs:
            return
        tbl = self.table_name
        copy_sql = (
            f"COPY {tbl} (doc_id, text, embedding, status, category, tenant_id, created_at, created_at_ts) "
            f"FROM STDIN"
        )
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                with cur.copy(copy_sql) as copy:
                    for d in docs:
                        copy.write_row(
                            (
                                d.doc_id,
                                d.text,
                                _vec_literal(d.embedding),
                                d.status,
                                d.category,
                                d.tenant_id,
                                d.created_at,
                                d.created_at_ts,
                            )
                        )
            conn.commit()

    def create_indexes(self, quantization: str = "fp32") -> dict[str, float]:
        assert self.pool is not None
        self.quantization = quantization
        tbl = self.table_name
        timings: dict[str, float] = {}

        with self.pool.connection() as conn:
            conn.autocommit = True
            # Metadata B-Tree indexes
            t0 = time.perf_counter()
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_status ON {tbl} (status);")
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_category ON {tbl} (category);")
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_tenant ON {tbl} (tenant_id);")
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_created_ts ON {tbl} (created_at_ts);")
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{tbl}_tenant_cat ON {tbl} (tenant_id, category);"
            )
            timings["meta_index_sec"] = round(time.perf_counter() - t0, 3)

            # Native PostgreSQL FTS GIN index on stored tsvector
            t0 = time.perf_counter()
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{tbl}_fts_gin ON {tbl} USING gin (text_tsv);"
            )
            timings["fts_index_sec"] = round(time.perf_counter() - t0, 3)

            # pgvector HNSW index
            t0 = time.perf_counter()
            if quantization == "fp16":
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{tbl}_ann_hnsw ON {tbl} "
                    f"USING hnsw (embedding halfvec_cosine_ops) "
                    f"WITH (m = {self.hnsw_m}, ef_construction = {self.hnsw_ef_construction});"
                )
            elif quantization == "binary":
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{tbl}_ann_hnsw ON {tbl} "
                    f"USING hnsw ((binary_quantize(embedding)::bit({self.dims})) bit_hamming_ops) "
                    f"WITH (m = {self.hnsw_m}, ef_construction = {self.hnsw_ef_construction});"
                )
            else:
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{tbl}_ann_hnsw ON {tbl} "
                    f"USING hnsw (embedding vector_cosine_ops) "
                    f"WITH (m = {self.hnsw_m}, ef_construction = {self.hnsw_ef_construction});"
                )
            timings["ann_index_sec"] = round(time.perf_counter() - t0, 3)

            conn.execute(f"ANALYZE {tbl};")
            conn.autocommit = False

        return timings

    def wait_until_searchable(
        self, expected_count: int | None = None, timeout_sec: float = 600.0
    ) -> float:
        # PostgreSQL is strongly consistent upon commit
        return 0.0

    def upsert(self, docs: Sequence[DocumentRecord]) -> None:
        assert self.pool is not None
        if not docs:
            return
        tbl = self.table_name
        sql = f"""
            INSERT INTO {tbl} (doc_id, text, embedding, status, category, tenant_id, created_at, created_at_ts)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (doc_id) DO UPDATE SET
                text = EXCLUDED.text,
                embedding = EXCLUDED.embedding,
                status = EXCLUDED.status,
                category = EXCLUDED.category,
                tenant_id = EXCLUDED.tenant_id,
                created_at = EXCLUDED.created_at,
                created_at_ts = EXCLUDED.created_at_ts;
        """
        rows = [
            (
                d.doc_id,
                d.text,
                _vec_literal(d.embedding),
                d.status,
                d.category,
                d.tenant_id,
                d.created_at,
                d.created_at_ts,
            )
            for d in docs
        ]
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, rows)
            conn.commit()

    def delete(self, doc_ids: Sequence[str]) -> None:
        assert self.pool is not None
        if not doc_ids:
            return
        with self.pool.connection() as conn:
            conn.execute(
                f"DELETE FROM {self.table_name} WHERE doc_id = ANY(%s);", (list(doc_ids),)
            )
            conn.commit()

    def _build_where_clause(self, filters: dict[str, Any] | None) -> tuple[str, list[Any]]:
        if not filters:
            return "", []
        clauses: list[str] = []
        params: list[Any] = []
        if "status" in filters:
            clauses.append("status = %s")
            params.append(filters["status"])
        if "category" in filters:
            clauses.append("category = %s")
            params.append(filters["category"])
        if "category_in" in filters:
            clauses.append("category = ANY(%s)")
            params.append(list(filters["category_in"]))
        if "tenant_id" in filters:
            clauses.append("tenant_id = %s")
            params.append(filters["tenant_id"])
        if "created_at_gte" in filters:
            clauses.append("created_at_ts >= %s")
            params.append(int(filters["created_at_gte"]))
        if "created_at_lte" in filters:
            clauses.append("created_at_ts <= %s")
            params.append(int(filters["created_at_lte"]))
        if not clauses:
            return "", []
        return " AND ".join(clauses), params

    def search_ann(
        self,
        vector: Sequence[float],
        k: int,
        effort: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        assert self.pool is not None
        tbl = self.table_name
        where_sql, f_params = self._build_where_clause(filters)
        where_prefix = f"WHERE {where_sql}" if where_sql else ""
        vec_str = _vec_literal(vector)

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(effort)};")
                if filters:
                    # pgvector 0.8+ iterative index scan prevents filtered result starvation
                    try:
                        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
                    except psycopg.Error:
                        conn.rollback()
                        cur.execute(f"SET LOCAL hnsw.ef_search = {int(effort)};")

                if self.quantization == "binary":
                    bit_str = _bit_literal(vector)
                    oversample = max(k * 4, 40)
                    sql = f"""
                        WITH candidates AS (
                            SELECT doc_id, embedding
                            FROM {tbl}
                            {where_prefix}
                            ORDER BY (binary_quantize(embedding)::bit({self.dims})) <~> %s::bit({self.dims})
                            LIMIT %s
                        )
                        SELECT doc_id, 1.0 - (embedding <=> %s::vector) AS score
                        FROM candidates
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                    """
                    params = [*f_params, bit_str, oversample, vec_str, vec_str, int(k)]
                elif self.quantization == "fp16":
                    sql = f"""
                        SELECT doc_id, 1.0 - (embedding <=> %s::halfvec) AS score
                        FROM {tbl}
                        {where_prefix}
                        ORDER BY embedding <=> %s::halfvec
                        LIMIT %s;
                    """
                    params = [vec_str, *f_params, vec_str, int(k)]
                else:
                    sql = f"""
                        SELECT doc_id, 1.0 - (embedding <=> %s::vector) AS score
                        FROM {tbl}
                        {where_prefix}
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                    """
                    params = [vec_str, *f_params, vec_str, int(k)]

                cur.execute(sql, params)
                rows = cur.fetchall()
            conn.commit()
        return [SearchHit(doc_id=str(r[0]), score=float(r[1])) for r in rows]

    def search_fts(
        self,
        query_text: str,
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        assert self.pool is not None
        tbl = self.table_name
        where_sql, f_params = self._build_where_clause(filters)
        extra_where = f"AND {where_sql}" if where_sql else ""
        sql = f"""
            WITH q AS (SELECT plainto_tsquery('simple', %s) AS query)
            SELECT doc_id, ts_rank_cd(text_tsv, q.query) AS score
            FROM {tbl}, q
            WHERE text_tsv @@ q.query {extra_where}
            ORDER BY score DESC
            LIMIT %s;
        """
        params = [query_text, *f_params, int(k)]
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [SearchHit(doc_id=str(r[0]), score=float(r[1])) for r in rows]

    def get_storage_stats(self) -> dict[str, Any]:
        assert self.pool is not None
        tbl = self.table_name
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        pg_table_size(%s) AS table_bytes,
                        pg_indexes_size(%s) AS all_indexes_bytes,
                        pg_total_relation_size(%s) AS total_bytes,
                        COALESCE(pg_relation_size(to_regclass(%s)), 0) AS fts_index_bytes,
                        COALESCE(pg_relation_size(to_regclass(%s)), 0) AS ann_index_bytes;
                    """,
                    (tbl, tbl, tbl, f"idx_{tbl}_fts_gin", f"idx_{tbl}_ann_hnsw"),
                )
                row = cur.fetchone()
        if not row:
            return {}
        return {
            "table_bytes": int(row[0]),
            "all_indexes_bytes": int(row[1]),
            "total_bytes": int(row[2]),
            "fts_index_bytes": int(row[3]),
            "ann_index_bytes": int(row[4]),
            "total_gib": round(int(row[2]) / (1024**3), 4),
        }

    def run_maintenance(self) -> dict[str, float]:
        assert self.pool is not None
        t0 = time.perf_counter()
        with self.pool.connection() as conn:
            conn.autocommit = True
            conn.execute(f"VACUUM ANALYZE {self.table_name};")
            conn.autocommit = False
        return {"vacuum_analyze_sec": round(time.perf_counter() - t0, 3)}
