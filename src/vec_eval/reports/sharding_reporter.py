"""Sharding-focused report & chart generator (Scaling Efficiency + Hot-Shard Skew)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _fmt(v: Any) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def _best_ann_k10(data: dict[str, Any]) -> dict[str, Any] | None:
    runs = [
        r
        for r in data.get("phases", {}).get("b1", {}).get("runs", [])
        if r.get("k") == 10
    ]
    if not runs:
        return None
    qualified = [r for r in runs if (r.get("recall_at_k") or 0.0) >= 0.95]
    pool = qualified if qualified else runs
    return min(pool, key=lambda r: r.get("latency", {}).get("p95_ms", float("inf")))


def _plot_scaling_curves(runs: list[dict[str, Any]], out_path: Path) -> bool:
    by_db_route: dict[str, list[tuple[int, float, float, float]]] = {}
    for d in runs:
        key = f"{d.get('db')}_{d.get('routing_strategy', 'doc_id')}"
        sc = int(d.get("shard_count", 1))
        a1_dps = float(d.get("phases", {}).get("a1", {}).get("write_docs_per_sec") or 0.0)
        b1_best = _best_ann_k10(d)
        p95 = float(b1_best["latency"]["p95_ms"]) if b1_best else 0.0
        qps = float(b1_best["latency"]["qps"]) if b1_best else 0.0
        by_db_route.setdefault(key, []).append((sc, a1_dps, p95, qps))

    if not by_db_route:
        return False

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))
    for label, pts in sorted(by_db_route.items()):
        pts.sort(key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ax1.plot(xs, [p[1] for p in pts], marker="o", label=label)
        ax2.plot(xs, [p[2] for p in pts], marker="o", label=label)
        ax3.plot(xs, [p[3] for p in pts], marker="o", label=label)

    ax1.set_title("Ingestion Throughput vs Shards")
    ax1.set_xlabel("Shard Count")
    ax1.set_ylabel("docs / sec")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_title("ANN p95 Latency (Recall>=0.95) vs Shards")
    ax2.set_xlabel("Shard Count")
    ax2.set_ylabel("p95 Latency (ms)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    ax3.set_title("ANN QPS vs Shards")
    ax3.set_xlabel("Shard Count")
    ax3.set_ylabel("QPS")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _plot_skew_comparison(runs: list[dict[str, Any]], out_path: Path) -> bool:
    labels: list[str] = []
    doc_skews: list[float] = []
    cpu_skews: list[float] = []
    mem_skews: list[float] = []

    for d in runs:
        s3 = d.get("phases", {}).get("s3")
        if not s3:
            continue
        labels.append(f"{d.get('db')}\nS={d.get('shard_count', 1)} ({d.get('routing_strategy', 'doc_id')})")
        doc_skews.append(float(s3.get("shard_distribution", {}).get("doc_skew_max_over_mean") or 1.0))
        cpu_skews.append(float(s3.get("ann_resources", {}).get("shard_cpu_skew_max_over_mean") or 1.0))
        mem_skews.append(float(s3.get("ann_resources", {}).get("shard_mem_skew_max_over_mean") or 1.0))

    if not labels:
        return False

    x = range(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar([i - w for i in x], doc_skews, width=w, label="Doc Skew (max/mean)")
    ax.bar(list(x), cpu_skews, width=w, label="CPU Skew (max/mean)")
    ax.bar([i + w for i in x], mem_skews, width=w, label="Memory Skew (max/mean)")
    ax.axhline(1.0, color="green", linestyle="--", label="Ideal Balance (1.0)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Max / Mean Ratio")
    ax.set_title("Hot-Shard Skew Across Shards (S3 Burst)")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def generate_sharding_report(results_dir: str | Path, output_dir: str | Path) -> Path:
    """Aggregate single-node & sharded runs into sharding_report.md with scaling & skew charts."""
    res_dir = Path(results_dir)
    out_dir = Path(output_dir)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for jf in sorted(res_dir.glob("**/summary.json")):
        runs.append(json.loads(jf.read_text(encoding="utf-8")))

    if not runs:
        raise FileNotFoundError(f"No summary.json files found under {res_dir}")

    # Baseline 1-shard QPS & ingest throughput per DB for scaling efficiency calculation
    baselines: dict[str, tuple[float, float]] = {}
    for d in runs:
        if int(d.get("shard_count", 1)) == 1:
            db = str(d.get("db"))
            a1_dps = float(d.get("phases", {}).get("a1", {}).get("write_docs_per_sec") or 0.0)
            b1_best = _best_ann_k10(d)
            qps1 = float(b1_best["latency"]["qps"]) if b1_best else 0.0
            baselines[db] = (a1_dps, qps1)

    has_scale = _plot_scaling_curves(runs, charts_dir / "sharding_scaling.png")
    has_skew = _plot_skew_comparison(runs, charts_dir / "sharding_skew.png")

    lines = [
        "# Phase 2: DB Sharding Scaling & Skew Report",
        "",
        "## 1. Strong / Weak Scaling Overview (S1 & S2)",
        "",
        "| DB | Shards | Routing | Total Docs | Ingest (docs/s) | Ingest Speedup | Index Build (s) | ANN p95 (ms) | ANN QPS | Scaling Eff. | Cluster Peak CPU / RAM |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for d in sorted(runs, key=lambda x: (str(x.get("db")), int(x.get("shard_count", 1)), str(x.get("routing_strategy", "")))):
        db = str(d.get("db"))
        sc = int(d.get("shard_count", 1))
        route = str(d.get("routing_strategy", "doc_id"))
        a1 = d.get("phases", {}).get("a1", {})
        dps = a1.get("write_docs_per_sec")
        idx_sec = sum(a1.get("index_timings_sec", {}).values()) if a1 else None
        b1_best = _best_ann_k10(d)
        p95 = b1_best["latency"]["p95_ms"] if b1_best else None
        qps = b1_best["latency"]["qps"] if b1_best else None

        base_dps, base_qps = baselines.get(db, (0.0, 0.0))
        ing_speedup = (dps / base_dps) if (dps and base_dps > 0) else None
        scale_eff = (qps / (sc * base_qps)) if (qps and base_qps > 0) else None

        res = a1.get("resources_write", {}) if a1 else {}
        cpu_ram = (
            f"{res.get('cpu_cores_max'):.2f}c / {res.get('mem_gib_max'):.2f} GiB"
            if res.get("cpu_cores_max") is not None
            else "N/A"
        )
        lines.append(
            f"| {db} | {sc} | {route} | {a1.get('total_docs', '-')} | {_fmt(dps)} | "
            f"{_fmt(ing_speedup)}x | {_fmt(idx_sec)} | {_fmt(p95)} | {_fmt(qps)} | "
            f"{_fmt(scale_eff)} | {cpu_ram} |"
        )

    lines.extend(
        [
            "",
            "## 2. Routing Strategy & Hot-Tenant Skew (S3)",
            "",
            "| DB | Shards | Routing | Doc Skew (max/mean) | ANN Hot p95 (ms) | ANN Normal p95 (ms) | ANN Burst QPS | CPU Skew | Mem Skew |",
            "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for d in runs:
        s3 = d.get("phases", {}).get("s3")
        if not s3:
            continue
        ann_res = s3.get("ann_resources", {})
        lines.append(
            f"| {d.get('db')} | {d.get('shard_count', 1)} | {d.get('routing_strategy', 'doc_id')} | "
            f"{_fmt(s3.get('shard_distribution', {}).get('doc_skew_max_over_mean'))} | "
            f"{_fmt(s3.get('ann_hot_tenant', {}).get('p95_ms'))} | "
            f"{_fmt(s3.get('ann_normal', {}).get('p95_ms'))} | "
            f"{_fmt(s3.get('ann_all', {}).get('qps'))} | "
            f"{_fmt(ann_res.get('shard_cpu_skew_max_over_mean'))} | "
            f"{_fmt(ann_res.get('shard_mem_skew_max_over_mean'))} |"
        )

    if has_scale or has_skew:
        lines.extend(["", "## 3. Sharding Charts", ""])
        if has_scale:
            lines.append("![Scaling Curves](charts/sharding_scaling.png)")
        if has_skew:
            lines.append("![Shard Skew](charts/sharding_skew.png)")

    report_path = out_dir / "sharding_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
