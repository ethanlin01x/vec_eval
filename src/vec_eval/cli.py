"""Thin CLI entrypoint (`vec-eval`) delegating to data, runner, and reporting modules."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from vec_eval.config import load_benchmark_config
from vec_eval.data.augment_prod import run_prod_augmentation
from vec_eval.data.ground_truth import build_exact_ground_truth
from vec_eval.data.prepare_public import format_size_tag, run_public_from_config
from vec_eval.reports.reporter import generate_comparison_report
from vec_eval.reports.sharding_reporter import generate_sharding_report
from vec_eval.runner import run_benchmark

app = typer.Typer(help="vec_eval: Vector (ANN) & Full-Text Search DB benchmark CLI")
console = Console()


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
        tag = format_size_tag(int(res["total_docs"]))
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
    phases: str = typer.Option(
        "a1,a2,a3,b1,b2,b3,b4",
        help="Comma-separated phases (Phase 1: a1,a2,a3,a4,b1,b2,b3,b4; Phase 2 adds: s3,s5)",
    ),
    quantization: str | None = typer.Option(None, help="Override quantization: fp32|fp16|int8|binary"),
    ingest_mode: str | None = typer.Option(None, help="Override A1 mode: load_then_index|index_while_loading"),
    routing: str | None = typer.Option(None, help="Override sharding routing: doc_id|tenant_id"),
) -> None:
    """Execute single-node or sharded ingestion & retrieval benchmark phases with CPU/RAM monitoring."""
    cfg = load_benchmark_config(config)
    phase_set = {p.strip().lower() for p in phases.split(",") if p.strip()}

    out_json, _ = run_benchmark(
        cfg=cfg,
        db=db,
        phases=phase_set,
        quantization_override=quantization,
        ingest_mode_override=ingest_mode,
        routing_override=routing,
        log_fn=lambda msg: console.print(f"[bold cyan]{msg}[/]"),
    )
    console.print(f"[bold green]Completed! Results written to {out_json}[/]")


@app.command("report")
def cmd_report(
    results_dir: Path = typer.Option(Path("results"), help="Directory containing run folders"),
    output_dir: Path = typer.Option(Path("reports"), help="Output directory for report & charts"),
) -> None:
    """Aggregate Phase 1 benchmark results into comparison_report.md and PNG charts."""
    report_path = generate_comparison_report(results_dir=results_dir, output_dir=output_dir)
    console.print(f"[bold green]Report generated: {report_path}[/]")


@app.command("report-sharded")
def cmd_report_sharded(
    results_dir: Path = typer.Option(Path("results"), help="Directory containing single & sharded runs"),
    output_dir: Path = typer.Option(Path("reports"), help="Output directory for sharding report & charts"),
) -> None:
    """Aggregate Phase 2 sharding results into sharding_report.md, scaling curves, and skew charts."""
    report_path = generate_sharding_report(results_dir=results_dir, output_dir=output_dir)
    console.print(f"[bold green]Sharding report generated: {report_path}[/]")


if __name__ == "__main__":
    app()
