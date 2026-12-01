"""Typed Pydantic v2 configuration models and YAML loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ShardingConfig(BaseModel):
    shard_count: int = Field(default=1, ge=1)
    routing_strategy: Literal["doc_id", "tenant_id"] = "doc_id"
    per_shard_k_multiplier: float = Field(default=1.0, ge=1.0)
    s3_hot_tenant_concurrency: int = Field(default=16, ge=1)
    s3_hot_tenant_ratio: float = Field(default=0.50, ge=0.0, le=1.0)
    s3_total_queries: int = Field(default=500, ge=1)
    s5_k_multipliers: list[float] = Field(default_factory=lambda: [1.0, 1.5, 2.0])


class MonitorConfig(BaseModel):
    mode: Literal["docker", "k8s", "prometheus", "noop"] = "noop"
    interval_sec: float = Field(default=1.0, ge=0.2)
    cpu_limit_cores: float = Field(default=4.0, gt=0.0)
    mem_limit_gib: float = Field(default=16.0, gt=0.0)
    docker_containers: dict[str, list[str]] = Field(default_factory=dict)
    k8s_namespace: str = "vec-eval"
    k8s_pod_selectors: dict[str, str] = Field(default_factory=dict)
    prometheus_url: str = ""


class PostgresConnConfig(BaseModel):
    dsn: str = ""
    shard_dsns: list[str] = Field(default_factory=list)
    table_name: str = "documents"
    hnsw_m: int = Field(default=16, ge=4)
    hnsw_ef_construction: int = Field(default=128, ge=16)


class MongoConnConfig(BaseModel):
    uri: str = ""
    shard_uris: list[str] = Field(default_factory=list)
    database: str = "veceval"
    collection: str = "documents"


class ElasticsearchConnConfig(BaseModel):
    url: str = "http://127.0.0.1:9200"
    index_name: str = "documents"
    refresh_interval: str = "1s"
    hnsw_m: int = Field(default=16, ge=4)
    hnsw_ef_construction: int = Field(default=128, ge=16)


class ConnectionsConfig(BaseModel):
    postgres: PostgresConnConfig = Field(default_factory=PostgresConnConfig)
    mongodb: MongoConnConfig = Field(default_factory=MongoConnConfig)
    elasticsearch: ElasticsearchConnConfig = Field(default_factory=ElasticsearchConnConfig)


class IngestionWorkloadConfig(BaseModel):
    mode: Literal["load_then_index", "index_while_loading"] = "load_then_index"
    batch_size: int = Field(default=500, ge=1)
    incremental_ops: int = Field(default=500, ge=1)
    incremental_batch_sizes: list[int] = Field(default_factory=lambda: [1, 50])
    freshness_probes: int = Field(default=20, ge=1)
    freshness_bg_rates: list[int] = Field(default_factory=lambda: [0, 20])
    freshness_poll_ms: int = Field(default=50, ge=10)
    freshness_timeout_sec: float = Field(default=15.0, gt=0.0)
    churn_ratio: float = Field(default=0.10, gt=0.0, le=0.5)


class RetrievalWorkloadConfig(BaseModel):
    warmup_queries: int = Field(default=50, ge=0)
    eval_queries: int = Field(default=200, ge=1)
    top_k_values: list[int] = Field(default_factory=lambda: [10, 50])
    ann_efforts: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "postgres": [20, 40, 80, 120],
            "mongodb": [40, 100, 200, 400],
            "elasticsearch": [40, 100, 200, 400],
        }
    )
    concurrency_levels: list[int] = Field(default_factory=lambda: [1, 4, 8])
    concurrency_duration_sec: int = Field(default=10, ge=1)
    concurrency_sla_ms: list[int] = Field(default_factory=lambda: [50, 100, 200])
    open_loop_target_qps: list[int] = Field(default_factory=lambda: [10, 50, 100])
    open_loop_duration_sec: int = Field(default=10, ge=1)
    open_loop_max_workers: int = Field(default=128, ge=1)
    mixed_concurrency: int = Field(default=4, ge=1)
    mixed_write_rate_dps: int = Field(default=20, ge=1)
    mixed_duration_sec: int = Field(default=20, ge=1)


class WorkloadsConfig(BaseModel):
    ingestion: IngestionWorkloadConfig = Field(default_factory=IngestionWorkloadConfig)
    retrieval: RetrievalWorkloadConfig = Field(default_factory=RetrievalWorkloadConfig)


class BenchmarkConfig(BaseModel):
    run_name: str
    dataset_dir: str
    docs_file: str
    queries_file: str
    ground_truth_file: str
    results_dir: str = "results"
    vector_dims: int = Field(default=1024, ge=1)
    distance_metric: Literal["cosine", "dot_product"] = "cosine"
    quantization: Literal["fp32", "fp16", "int8", "binary"] = "fp32"
    sharding: ShardingConfig = Field(default_factory=ShardingConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)
    connections: ConnectionsConfig = Field(default_factory=ConnectionsConfig)
    workloads: WorkloadsConfig = Field(default_factory=WorkloadsConfig)


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    """Load and validate a benchmark YAML configuration file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return BenchmarkConfig.model_validate(raw)
