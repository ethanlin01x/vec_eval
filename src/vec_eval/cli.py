"""CLI entrypoint (`vec-eval`) for data prep, ground truth, benchmarking, and reporting."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console

from vec_eval.adapters.base import VectorDBAdapter
from vec_eval.adapters.elasticsearch_adapter import ElasticsearchAdapter
from vec_eval.adapters.mongodb_adapter import MongoDBAdapter
from vec_eval.adapters.postgres_adapter import PostgresAdapter
from vec_eval.data.augment_prod import run_prod_augmentation
from vec_eval.data.ground_truth import build_exact_ground_truth
from vec_eval.data.prepare_public import _format_size_tag, run_public_from_config
from vec_eval.metrics.monitor import ResourceMonitor
from vec_eval.reports.reporter import generate_comparison_report
from vec_eval.workloads.ingestion import run_a1_bulk_load, run_a2_incremental, run_a3_freshness
from vec_eval.workloads.retrieval import (
    load_query_bundle,
    run_b1_ann_pareto,
    run_b2_fts,
    run_b3_filtered,
    run_b4_concurrency_and_mixed,
)

app = typer.Typer(help="vec_eval: Vector (ANN) & Full-Text Search DB benchmark CLI")
console = Console()


def _create_adapter(db: str, cfg: dict[str, Any]) -> VectorDBAdapter:
    conns = cfg["connections"]
    if db == "postgres":
        c = conns["postgres"]
        return PostgresAdapter(
            dsn=c["dsn"],
            table_name=c.get("table_name", "documents"),
            hnsw_m=int(c.get("hnsw_m", 16)),
            hnsw_ef_construction=int(c.get("hnsw_ef_construction", 128)),
        )
    if db == "mongodb":
        c = conns["mongodb"]
        return MongoDBAdapter(
            uri=c["uri"],
            database=c.get("database", "veceval"),
            collection=c.get("collection", "documents"),
        )
    if db == "elasticsearch":
        c = conns["elasticsearch"]
        return ElasticsearchAdapter(
            url=c["url"],
            index_name=c.get("index_name", "documents"),
            refresh_interval=c.get("refresh_interval", "1s"),
            hnsw_m=int(c.get("hnsw_m", 16)),
            hnsw_ef_construction=int(c.get("hnsw_ef_construction", 128)),
        )
    raise typer.BadParameter(f"Unsupported db '{db}'. Choose from: postgres, mongodb, elasticsearch.")


def _create_monitor(db: str, cfg: dict[str, Any], out_dir: Path) -> ResourceMonitor:
    m_cfg = cfg.get("monitor", {})
    mode = m_cfg.get("mode", "noop")
    return ResourceMonitor(
        mode=mode,
        db_name=db,
        interval_sec=float(m_cfg.get("interval_sec", 1.0)),
        mem_limit_gib=float(m_cfg.get("mem_limit_gib", 16.0)),
        cpu_limit_cores=float(m_cfg.get("cpu_limit_cores", 4.0)),
        docker_containers=m_cfg.get("docker_containers", {}).get(db, []),
        k8s_namespace=m_cfg.get("k8s_namespace", "vec-eval"),
        k8s_pod_selector=m_cfg.get("k8s_pod_selectors", {}).get(db, ""),
        prometheus_url=m_cfg.get("prometheus_url", ""),
        output_dir=out_dir / "resources",
    )


@app.command("augment-prod")
def cmd_augment_prod(
    config: Path = typer.Option(Path("configs/dataset_prod.yaml"), help="Dataset config YAML"),
    csv_path: Path | None = typer.Option(None, help="Override path to 2-column prod CSV"),
    target_total: int | None = typer.Option(None, help="Override target augmented doc count"),
) -> None:
    """Track 2: Load 2-column production CSV (chunk_content, chunk_embedding) and augment to 1M."""
    report = run_prod_augmentation(
        config_path=config,
        csv_override=csv_path,
        target_total_override=target_total,
    )
    console.print_json(json.dumps(report, ensure_ascii=False))


@app.command("prepare-public")
def cmd_prepare_public(
    config: Path = typer.Option(Path("configs/dataset_public.yaml"), help="Public dataset config YAML"),
    total_docs: int | None = typer.Option(None, help="Override total docs (e.g. 10000, 100000, 1000000)"),
    source: str | None = typer.Option(None, help="Override source: preembedded | bge-m3"),
    build_gt: bool = typer.Option(True, help="Also compute exact KNN ground truth immediately"),
    gt_top_k: int = typer.Option(100, help="Top-K for exact ground truth"),
) -> None:
    """Track 1: Stream public mixed zh/en 1024d dataset (zero GPU by default) and optionally build GT."""
    res = run_public_from_config(
        config_path=config,
        total_docs_override=total_docs,
        source_override=source,
    )
    if build_gt:
        tag = _format_size_tag(int(res["total_docs"]))
        gt_path = Path(res["docs_path"]).parent / f"ground_truth_{tag}.parquet"
        console.print(f"[bold cyan]Computing exact KNN ground truth -> {gt_path}...[/]")
        res["ground_truth"] = build_exact_ground_truth(
            docs_parquet=res["docs_path"],
            queries_parquet=res["queries_path"],
            output_parquet=gt_path,
            top_k=gt_top_k,
        )
    console.print_json(json.dumps(res, ensure_ascii=False))


@app.command("build-gt")
def cmd_build_gt(
    docs: Path = typer.Option(..., help="Docs Parquet file"),
    queries: Path = typer.Option(..., help="Queries Parquet file"),
    output: Path = typer.Option(..., help="Output ground truth Parquet file"),
    top_k: int = typer.Option(100),
) -> None:
    """Build exact KNN ground truth for unfiltered + 4 selectivity metadata filters."""
    res = build_exact_ground_truth(docs, queries, output, top_k=top_k)
    console.print_json(json.dumps(res, ensure_ascii=False))


@app.command("run")
def cmd_run(
    config: Path = typer.Option(Path("configs/benchmark_10k.yaml"), help="Benchmark config YAML"),
    db: str = typer.Option(..., help="Target DB: postgres | mongodb | elasticsearch"),
    phases: str = typer.Option("a1,a2,a3,b1,b2,b3,b4", help="Comma-separated phases to execute"),
    quantization: str | None = typer.Option(None, help="Override quantization: fp32|fp16|int8|binary"),
    ingest_mode: str | None = typer.Option(None, help="Override A1 mode: load_then_index|index_while_loading"),
) -> None:
    """Execute ingestion & retrieval benchmark phases with 1s CPU/Memory monitoring."""
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    quant = quantization or cfg.get("quantization", "fp32")
    dims = int(cfg.get("vector_dims", 1024))
    phase_set = {p.strip().lower() for p in phases.split(",") if p.strip()}

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(cfg.get("results_dir", "results")) / f"{cfg['run_name']}_{db}_{quant}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    ds_dir = Path(cfg["dataset_dir"])
    docs_path = ds_dir / cfg["docs_file"]
    queries_path = ds_dir / cfg["queries_file"]
    gt_path = ds_dir / cfg["ground_truth_file"]

    adapter = _create_adapter(db, cfg)
    monitor = _create_monitor(db, cfg, run_dir)
    adapter.connect()

    summary: dict[str, Any] = {
        "run_name": cfg["run_name"],
        "db": db,
        "quantization": quant,
        "vector_dims": dims,
        "started_at_utc": ts,
        "monitor_mode": monitor.mode,
        "phases": {},
    }

    try:
        ing_cfg = cfg["workloads"]["ingestion"]
        ret_cfg = cfg["workloads"]["retrieval"]

        if "a1" in phase_set:
            console.print(f"[bold cyan]Running A1 Bulk Load on {db} ({quant})...[/]")
            summary["phases"]["a1"] = run_a1_bulk_load(
                adapter=adapter,
                docs_parquet=docs_path,
                dims=dims,
                mode=ingest_mode or ing_cfg["mode"],
                batch_size=int(ing_cfg["batch_size"]),
                quantization=quant,
                monitor=monitor,
            )

        if "a2" in phase_set:
            console.print(f"[bold cyan]Running A2 Incremental Upsert/Delete on {db}...[/]")
            summary["phases"]["a2"] = run_a2_incremental(
                adapter=adapter,
                dims=dims,
                total_ops=int(ing_cfg["incremental_ops"]),
                batch_sizes=[int(x) for x in ing_cfg["incremental_batch_sizes"]],
                monitor=monitor,
            )

        if "a3" in phase_set:
            console.print(f"[bold cyan]Running A3 Time-to-Visibility (Freshness) on {db}...[/]")
            summary["phases"]["a3"] = run_a3_freshness(
                adapter=adapter,
                dims=dims,
                num_probes=int(ing_cfg["freshness_probes"]),
                bg_write_rates=[int(x) for x in ing_cfg["freshness_bg_rates"]],
                poll_interval_ms=int(ing_cfg["freshness_poll_ms"]),
                timeout_sec=float(ing_cfg["freshness_timeout_sec"]),
                monitor=monitor,
            )

        if phase_set.intersection({"b1", "b2", "b3", "b4"}):
            q_bundle = load_query_bundle(
                queries_parquet=queries_path,
                ground_truth_parquet=gt_path,
                limit=int(ret_cfg["eval_queries"]),
            )
            efforts = [int(x) for x in ret_cfg["ann_efforts"][db]]
            mid_effort = efforts[len(efforts) // 2]

            if "b1" in phase_set:
                console.print(f"[bold cyan]Running B1 Pure ANN Pareto on {db}...[/]")
                summary["phases"]["b1"] = run_b1_ann_pareto(
                    adapter=adapter,
                    q_bundle=q_bundle,
                    efforts=efforts,
                    top_k_values=[int(x) for x in ret_cfg["top_k_values"]],
                    warmup_queries=int(ret_cfg["warmup_queries"]),
                    monitor=monitor,
                )

            if "b2" in phase_set:
                console.print(f"[bold cyan]Running B2 Pure FTS/BM25 (En/Zh/Mixed) on {db}...[/]")
                summary["phases"]["b2"] = run_b2_fts(
                    adapter=adapter,
                    q_bundle=q_bundle,
                    top_k_values=[int(x) for x in ret_cfg["top_k_values"]],
                    warmup_queries=int(ret_cfg["warmup_queries"]),
                    monitor=monitor,
                )

            if "b3" in phase_set:
                console.print(f"[bold cyan]Running B3 Metadata Filtered Search on {db}...[/]")
                summary["phases"]["b3"] = run_b3_filtered(
                    adapter=adapter,
                    q_bundle=q_bundle,
                    ann_effort=mid_effort,
                    k=10,
                    monitor=monitor,
                )

            if "b4" in phase_set:
                console.print(f"[bold cyan]Running B4 Concurrency & Mixed Read/Write on {db}...[/]")
                summary["phases"]["b4"] = run_b4_concurrency_and_mixed(
                    adapter=adapter,
                    q_bundle=q_bundle,
                    dims=dims,
                    ann_effort=mid_effort,
                    concurrency_levels=[int(x) for x in ret_cfg["concurrency_levels"]],
                    mixed_concurrency=int(ret_cfg["mixed_concurrency"]),
                    mixed_write_rate_dps=int(ret_cfg["mixed_write_rate_dps"]),
                    mixed_duration_sec=int(ret_cfg["mixed_duration_sec"]),
                    monitor=monitor,
                )
    finally:
        adapter.close()

    out_json = run_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[bold green]Completed! Results written to {out_json}[/]")


@app.command("report")
def cmd_report(
    results_dir: Path = typer.Option(Path("results"), help="Directory containing run folders"),
    output_dir: Path = typer.Option(Path("reports"), help="Output directory for report & charts"),
) -> None:
    """Aggregate benchmark results into comparison_report.md and PNG charts."""
    report_path = generate_comparison_report(results_dir=results_dir, output_dir=output_dir)
    console.print(f"[bold green]Report generated: {report_path}[/]")


if __name__ == "__main__":
    app()
