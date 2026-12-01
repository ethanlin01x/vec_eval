"""Tests for Pydantic config validation, adapter factory, and CPU/Memory skew monitoring."""

from __future__ import annotations

from pathlib import Path

import pytest

from vec_eval.adapters.elasticsearch_adapter import ElasticsearchAdapter
from vec_eval.adapters.factory import build_adapter
from vec_eval.adapters.mongodb_adapter import MongoDBAdapter
from vec_eval.adapters.postgres_adapter import PostgresAdapter
from vec_eval.adapters.sharded_router import ShardedAdapter
from vec_eval.config import load_benchmark_config
from vec_eval.metrics.monitor import (
    ResourceMonitor,
    ResourceSample,
    parse_k8s_cpu_to_cores,
    parse_memory_to_gib,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "cfg_name",
    [
        "benchmark_10k.yaml",
        "benchmark_1m.yaml",
        "benchmark_public_10k.yaml",
        "benchmark_public_1m.yaml",
        "benchmark_sharded_4x.yaml",
    ],
)
def test_all_benchmark_yaml_configs_validate(cfg_name: str) -> None:
    cfg = load_benchmark_config(REPO_ROOT / "configs" / cfg_name)
    assert cfg.vector_dims == 1024
    assert cfg.sharding.shard_count >= 1


def test_adapter_factory_single_and_sharded() -> None:
    cfg_single = load_benchmark_config(REPO_ROOT / "configs" / "benchmark_10k.yaml")
    pg, sc, _ = build_adapter("postgres", cfg_single)
    assert isinstance(pg, PostgresAdapter) and sc == 1
    mg, sc, _ = build_adapter("mongodb", cfg_single)
    assert isinstance(mg, MongoDBAdapter) and sc == 1
    es, sc, _ = build_adapter("elasticsearch", cfg_single)
    assert isinstance(es, ElasticsearchAdapter) and sc == 1

    cfg_sharded = load_benchmark_config(REPO_ROOT / "configs" / "benchmark_sharded_4x.yaml")
    pg_s, sc, route = build_adapter("postgres", cfg_sharded, routing_override="tenant_id")
    assert isinstance(pg_s, ShardedAdapter) and sc == 4 and route == "tenant_id"
    mg_s, sc, _ = build_adapter("mongodb", cfg_sharded)
    assert isinstance(mg_s, ShardedAdapter) and sc == 4
    es_s, sc, _ = build_adapter("elasticsearch", cfg_sharded, routing_override="tenant_id")
    assert isinstance(es_s, ElasticsearchAdapter) and sc == 4 and es_s.routing_strategy == "tenant_id"


def test_resource_monitor_parsers_and_multishard_skew(tmp_path: Path) -> None:
    assert abs(parse_memory_to_gib("4GiB") - 4.0) < 1e-6
    assert abs(parse_memory_to_gib("2048Mi") - 2.0) < 1e-6
    assert abs(parse_memory_to_gib("1048576Ki") - 1.0) < 1e-6
    assert abs(parse_k8s_cpu_to_cores("1500m") - 1.5) < 1e-6
    assert abs(parse_k8s_cpu_to_cores("2") - 2.0) < 1e-6

    mon = ResourceMonitor(mode="noop", db_name="mongodb", shard_count=2, output_dir=tmp_path)
    sample = ResourceSample(
        timestamp=1.0,
        phase="S3_test",
        cpu_cores_total=5.0,
        mem_gib_total=20.0,
        containers={
            "vec-eval-mongodb-0/mongod": {"cpu_cores": 1.0, "mem_gib": 3.0},
            "vec-eval-mongodb-0/mongot": {"cpu_cores": 3.0, "mem_gib": 11.0},
            "vec-eval-mongodb-1/mongod": {"cpu_cores": 0.4, "mem_gib": 2.0},
            "vec-eval-mongodb-1/mongot": {"cpu_cores": 0.6, "mem_gib": 4.0},
        },
    )
    summary = mon.summarize([sample], duration_sec=1.0)
    assert summary["shard_count_observed"] == 2
    assert summary["per_shard_peak"]["vec-eval-mongodb-0"]["cpu_cores_max"] == 4.0
    assert summary["per_shard_peak"]["vec-eval-mongodb-1"]["cpu_cores_max"] == 1.0
    assert summary["shard_cpu_skew_max_over_mean"] == 1.6
    assert summary["mem_pct_of_limit_max"] == 62.5  # 20 GiB / (2 * 16 GiB)
