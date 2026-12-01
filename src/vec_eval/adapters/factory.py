"""Factory for constructing single-node or multi-shard DB adapters from BenchmarkConfig."""

from __future__ import annotations

from vec_eval.adapters.base import VectorDBAdapter
from vec_eval.adapters.elasticsearch_adapter import ElasticsearchAdapter
from vec_eval.adapters.mongodb_adapter import MongoDBAdapter
from vec_eval.adapters.postgres_adapter import PostgresAdapter
from vec_eval.adapters.sharded_router import ShardedAdapter
from vec_eval.config import BenchmarkConfig


def build_adapter(
    db: str,
    cfg: BenchmarkConfig,
    routing_override: str | None = None,
) -> tuple[VectorDBAdapter, int, str]:
    """Instantiate the target DB adapter (single-node or sharded) and return (adapter, shard_count, routing)."""
    shard_count = cfg.sharding.shard_count
    routing = routing_override or cfg.sharding.routing_strategy
    k_mult = cfg.sharding.per_shard_k_multiplier
    ret = cfg.workloads.retrieval
    pool_size = max(
        64,
        max(ret.concurrency_levels, default=16) + 16,
        ret.open_loop_max_workers,
    )

    if db == "postgres":
        c = cfg.connections.postgres
        if c.shard_dsns and len(c.shard_dsns) > 1:
            shards = [
                PostgresAdapter(
                    dsn=dsn,
                    table_name=c.table_name,
                    hnsw_m=c.hnsw_m,
                    hnsw_ef_construction=c.hnsw_ef_construction,
                    pool_max_size=pool_size,
                )
                for dsn in c.shard_dsns[:shard_count]
            ]
            return (
                ShardedAdapter(
                    name="postgres",
                    shards=shards,
                    routing_strategy=routing,
                    per_shard_k_multiplier=k_mult,
                ),
                len(shards),
                routing,
            )
        return (
            PostgresAdapter(
                dsn=c.dsn,
                table_name=c.table_name,
                hnsw_m=c.hnsw_m,
                hnsw_ef_construction=c.hnsw_ef_construction,
                pool_max_size=pool_size,
            ),
            1,
            routing,
        )

    if db == "mongodb":
        c = cfg.connections.mongodb
        if c.shard_uris and len(c.shard_uris) > 1:
            shards = [
                MongoDBAdapter(
                    uri=uri,
                    database=c.database,
                    collection=c.collection,
                    max_pool_size=pool_size,
                )
                for uri in c.shard_uris[:shard_count]
            ]
            return (
                ShardedAdapter(
                    name="mongodb",
                    shards=shards,
                    routing_strategy=routing,
                    per_shard_k_multiplier=k_mult,
                ),
                len(shards),
                routing,
            )
        return (
            MongoDBAdapter(
                uri=c.uri,
                database=c.database,
                collection=c.collection,
                max_pool_size=pool_size,
            ),
            1,
            routing,
        )

    if db == "elasticsearch":
        c = cfg.connections.elasticsearch
        return (
            ElasticsearchAdapter(
                url=c.url,
                index_name=c.index_name,
                refresh_interval=c.refresh_interval,
                hnsw_m=c.hnsw_m,
                hnsw_ef_construction=c.hnsw_ef_construction,
                pool_maxsize=pool_size,
                number_of_shards=shard_count,
                routing_strategy=routing,
            ),
            shard_count,
            routing,
        )

    raise ValueError(f"Unsupported db '{db}'. Choose from: postgres, mongodb, elasticsearch.")
