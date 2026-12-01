"""End-to-end benchmark orchestrator decoupled from the CLI layer."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vec_eval.adapters.factory import build_adapter
from vec_eval.config import BenchmarkConfig
from vec_eval.metrics.monitor import ResourceMonitor
from vec_eval.workloads.ingestion import (
    run_a1_bulk_load,
    run_a2_incremental,
    run_a3_freshness,
    run_a4_post_churn,
)
from vec_eval.workloads.retrieval import (
    load_query_bundle,
    run_b1_ann_pareto,
    run_b2_fts,
    run_b3_filtered,
    run_b4_concurrency_and_mixed,
)
from vec_eval.workloads.sharding import run_s3_hot_tenant_burst, run_s5_cross_shard_consistency


def build_monitor(
    db: str,
    cfg: BenchmarkConfig,
    shard_count: int,
    out_dir: Path,
) -> ResourceMonitor:
    """Create a configured ResourceMonitor targeting Docker, K8s, Prometheus, or noop."""
    m = cfg.monitor
    return ResourceMonitor(
        mode=m.mode,
        db_name=db,
        interval_sec=m.interval_sec,
        mem_limit_gib=m.mem_limit_gib,
        cpu_limit_cores=m.cpu_limit_cores,
        shard_count=shard_count,
        docker_containers=m.docker_containers.get(db, []),
        k8s_namespace=m.k8s_namespace,
        k8s_pod_selector=m.k8s_pod_selectors.get(db, ""),
        prometheus_url=m.prometheus_url,
        output_dir=out_dir / "resources",
    )


def run_benchmark(
    cfg: BenchmarkConfig,
    db: str,
    phases: set[str],
    quantization_override: str | None = None,
    ingest_mode_override: str | None = None,
    routing_override: str | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Execute requested benchmark phases against `db` and persist `summary.json` + resource logs."""
    log = log_fn or (lambda _msg: None)
    quant = quantization_override or cfg.quantization
    dims = cfg.vector_dims

    adapter, shard_count, routing_strategy = build_adapter(db, cfg, routing_override=routing_override)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (
        Path(cfg.results_dir)
        / f"{cfg.run_name}_{db}_s{shard_count}_{routing_strategy}_{quant}_{ts}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    ds_dir = Path(cfg.dataset_dir)
    docs_path = ds_dir / cfg.docs_file
    queries_path = ds_dir / cfg.queries_file
    gt_path = ds_dir / cfg.ground_truth_file

    monitor = build_monitor(db, cfg, shard_count, run_dir)
    adapter.connect()

    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "db": db,
        "shard_count": shard_count,
        "routing_strategy": routing_strategy,
        "quantization": quant,
        "vector_dims": dims,
        "started_at_utc": ts,
        "monitor_mode": monitor.mode,
        "phases": {},
    }

    out_json = run_dir / "summary.json"

    def _checkpoint() -> None:
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        ing = cfg.workloads.ingestion
        ret = cfg.workloads.retrieval
        sh = cfg.sharding

        if "a1" in phases:
            log(f"Running A1 Bulk Load on {db} (S={shard_count}, {quant})...")
            summary["phases"]["a1"] = run_a1_bulk_load(
                adapter=adapter,
                docs_parquet=docs_path,
                dims=dims,
                mode=ingest_mode_override or ing.mode,
                batch_size=ing.batch_size,
                quantization=quant,
                monitor=monitor,
            )
            _checkpoint()

        if "a2" in phases:
            log(f"Running A2 Incremental Upsert/Delete on {db}...")
            summary["phases"]["a2"] = run_a2_incremental(
                adapter=adapter,
                dims=dims,
                total_ops=ing.incremental_ops,
                batch_sizes=ing.incremental_batch_sizes,
                monitor=monitor,
            )
            _checkpoint()

        if "a3" in phases:
            log(f"Running A3 Time-to-Visibility (Freshness) on {db}...")
            summary["phases"]["a3"] = run_a3_freshness(
                adapter=adapter,
                dims=dims,
                num_probes=ing.freshness_probes,
                bg_write_rates=ing.freshness_bg_rates,
                poll_interval_ms=ing.freshness_poll_ms,
                timeout_sec=ing.freshness_timeout_sec,
                monitor=monitor,
            )
            _checkpoint()

        q_bundle: dict[str, Any] | None = None
        if phases.intersection({"a4", "b1", "b2", "b3", "b4", "s3", "s5"}):
            q_bundle = load_query_bundle(
                queries_parquet=queries_path,
                ground_truth_parquet=gt_path,
                limit=ret.eval_queries,
            )

        efforts = ret.ann_efforts.get(db, [40, 100, 200])
        mid_effort = efforts[len(efforts) // 2]

        if "b1" in phases and q_bundle is not None:
            log(f"Running B1 Pure ANN Pareto on {db}...")
            summary["phases"]["b1"] = run_b1_ann_pareto(
                adapter=adapter,
                q_bundle=q_bundle,
                efforts=efforts,
                top_k_values=ret.top_k_values,
                warmup_queries=ret.warmup_queries,
                monitor=monitor,
            )
            _checkpoint()

        if "b2" in phases and q_bundle is not None:
            log(f"Running B2 Pure FTS/BM25 (En/Zh/Mixed) on {db}...")
            summary["phases"]["b2"] = run_b2_fts(
                adapter=adapter,
                q_bundle=q_bundle,
                top_k_values=ret.top_k_values,
                warmup_queries=ret.warmup_queries,
                monitor=monitor,
            )
            _checkpoint()

        if "b3" in phases and q_bundle is not None:
            log(f"Running B3 Metadata Filtered Search on {db}...")
            summary["phases"]["b3"] = run_b3_filtered(
                adapter=adapter,
                q_bundle=q_bundle,
                ann_effort=mid_effort,
                k=10,
                monitor=monitor,
            )
            _checkpoint()

        if "b4" in phases and q_bundle is not None:
            log(f"Running B4 Concurrent Requests (Closed-Loop + Open-Loop + Mixed) on {db}...")
            summary["phases"]["b4"] = run_b4_concurrency_and_mixed(
                adapter=adapter,
                q_bundle=q_bundle,
                dims=dims,
                ann_effort=mid_effort,
                concurrency_levels=ret.concurrency_levels,
                mixed_concurrency=ret.mixed_concurrency,
                mixed_write_rate_dps=ret.mixed_write_rate_dps,
                mixed_duration_sec=ret.mixed_duration_sec,
                monitor=monitor,
                concurrency_duration_sec=ret.concurrency_duration_sec,
                sla_thresholds_ms=ret.concurrency_sla_ms,
                open_loop_target_qps=ret.open_loop_target_qps,
                open_loop_duration_sec=ret.open_loop_duration_sec,
                open_loop_max_workers=ret.open_loop_max_workers,
            )
            _checkpoint()

        if "s3" in phases and q_bundle is not None:
            log(f"Running S3 Hot-Tenant Burst & Shard Skew on {db}...")
            summary["phases"]["s3"] = run_s3_hot_tenant_burst(
                adapter=adapter,
                q_bundle=q_bundle,
                ann_effort=mid_effort,
                concurrency=sh.s3_hot_tenant_concurrency,
                hot_tenant_ratio=sh.s3_hot_tenant_ratio,
                total_queries=sh.s3_total_queries,
                monitor=monitor,
            )
            _checkpoint()

        if "s5" in phases and q_bundle is not None:
            log(f"Running S5 Cross-Shard Recall & BM25 Drift on {db}...")
            summary["phases"]["s5"] = run_s5_cross_shard_consistency(
                adapter=adapter,
                q_bundle=q_bundle,
                ann_effort=mid_effort,
                multipliers=sh.s5_k_multipliers,
                monitor=monitor,
            )
            _checkpoint()

        # Run A4 last if requested because it intentionally mutates/deletes part of the corpus
        if "a4" in phases and q_bundle is not None:
            log(f"Running A4 Post-Churn Index Health & Maintenance on {db}...")
            summary["phases"]["a4"] = run_a4_post_churn(
                adapter=adapter,
                docs_parquet=docs_path,
                q_bundle=q_bundle,
                dims=dims,
                ann_effort=mid_effort,
                churn_ratio=ing.churn_ratio,
                monitor=monitor,
            )
            _checkpoint()
    finally:
        adapter.close()
        _checkpoint()

    return out_json, summary
