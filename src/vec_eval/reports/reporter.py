"""Generate cross-DB comparison Markdown report and charts including CPU/Memory profiles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.3g}{suffix}"
    return f"{v}{suffix}"


def _fmt_res(res: dict[str, Any] | None) -> str:
    if not res or res.get("cpu_cores_max") is None:
        return "N/A"
    return (
        f"CPU avg/max: {res['cpu_cores_avg']:.2f}/{res['cpu_cores_max']:.2f}c | "
        f"RAM avg/max: {res['mem_gib_avg']:.2f}/{res['mem_gib_max']:.2f} GiB "
        f"({res.get('mem_pct_of_limit_max', 0):.1f}%)"
    )


def _plot_ann_pareto(runs_by_db: dict[str, dict[str, Any]], out_path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for db_name, data in runs_by_db.items():
        b1 = data.get("phases", {}).get("b1", {}).get("runs", [])
        pts = [
            (r["recall_at_k"], r["latency"]["p95_ms"])
            for r in b1
            if r.get("k") == 10 and r.get("recall_at_k") is not None
        ]
        if not pts:
            continue
        pts.sort(key=lambda x: x[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=db_name)
        plotted = True

    if not plotted:
        plt.close(fig)
        return False
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("p95 Latency (ms)")
    ax.set_title("ANN Pareto Frontier: Recall@10 vs p95 Latency")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _plot_filtered_selectivity(runs_by_db: dict[str, dict[str, Any]], out_path: Path) -> bool:
    order = ["filter_50", "filter_10", "filter_1", "filter_0_1"]
    labels = ["50%", "10%", "1%", "0.1%"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    plotted = False

    for db_name, data in runs_by_db.items():
        ann_f = data.get("phases", {}).get("b3", {}).get("ann_filtered", {})
        if not ann_f:
            continue
        recalls = [ann_f.get(k, {}).get("recall_at_k") for k in order]
        p95s = [ann_f.get(k, {}).get("latency", {}).get("p95_ms") for k in order]
        if any(r is not None for r in recalls):
            ax1.plot(labels, [r if r is not None else 0.0 for r in recalls], marker="o", label=db_name)
        if any(p is not None for p in p95s):
            ax2.plot(labels, [p if p is not None else 0.0 for p in p95s], marker="o", label=db_name)
            plotted = True

    if not plotted:
        plt.close(fig)
        return False
    ax1.set_title("Filtered ANN: Recall@10 vs Selectivity")
    ax1.set_xlabel("Filter Selectivity")
    ax1.set_ylabel("Recall@10")
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_title("Filtered ANN: p95 Latency vs Selectivity")
    ax2.set_xlabel("Filter Selectivity")
    ax2.set_ylabel("p95 Latency (ms)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _plot_resource_peaks(runs_by_db: dict[str, dict[str, Any]], out_path: Path) -> bool:
    """Bar chart comparing peak CPU cores and peak Memory GiB across DBs for key phases."""
    dbs = list(runs_by_db.keys())
    if not dbs:
        return False

    def _extract_peaks(data: dict[str, Any]) -> tuple[float, float]:
        phases = data.get("phases", {})
        cpu_vals: list[float] = []
        mem_vals: list[float] = []

        def _walk(obj: Any) -> None:
            if isinstance(obj, dict):
                if "cpu_cores_max" in obj and obj["cpu_cores_max"] is not None:
                    cpu_vals.append(float(obj["cpu_cores_max"]))
                if "mem_gib_max" in obj and obj["mem_gib_max"] is not None:
                    mem_vals.append(float(obj["mem_gib_max"]))
                for v in obj.values():
                    _walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    _walk(item)

        _walk(phases)
        return (max(cpu_vals) if cpu_vals else 0.0, max(mem_vals) if mem_vals else 0.0)

    peaks = {db: _extract_peaks(data) for db, data in runs_by_db.items()}
    if all(c == 0.0 and m == 0.0 for c, m in peaks.values()):
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    ax1.bar(dbs, [peaks[d][0] for d in dbs], color=["#336791", "#00684A", "#F04E98"][: len(dbs)])
    ax1.axhline(4.0, color="red", linestyle="--", label="4 vCPU Limit")
    ax1.set_title("Peak CPU Usage (Cores)")
    ax1.set_ylabel("CPU Cores")
    ax1.legend()

    ax2.bar(dbs, [peaks[d][1] for d in dbs], color=["#336791", "#00684A", "#F04E98"][: len(dbs)])
    ax2.axhline(16.0, color="red", linestyle="--", label="16 GiB Limit")
    ax2.set_title("Peak Memory Usage (GiB)")
    ax2.set_ylabel("Memory (GiB)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def generate_comparison_report(
    results_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Aggregate benchmark JSON outputs into comparison_report.md + PNG charts."""
    res_dir = Path(results_dir)
    out_dir = Path(output_dir)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    runs_by_db: dict[str, dict[str, Any]] = {}
    for jf in sorted(res_dir.glob("**/summary.json")):
        payload = json.loads(jf.read_text(encoding="utf-8"))
        db_key = f"{payload.get('db', 'unknown')}_{payload.get('quantization', 'fp32')}"
        runs_by_db[db_key] = payload

    if not runs_by_db:
        raise FileNotFoundError(f"No summary.json files found under {res_dir}")

    has_pareto = _plot_ann_pareto(runs_by_db, charts_dir / "ann_pareto.png")
    has_filter = _plot_filtered_selectivity(runs_by_db, charts_dir / "filtered_selectivity.png")
    has_res = _plot_resource_peaks(runs_by_db, charts_dir / "resource_peaks.png")

    lines: list[str] = [
        "# Vector & Full-Text DB Benchmark Comparison Report",
        "",
        "## 1. Ingestion Summary (A1 Bulk Load + CPU/Memory)",
        "",
        "| DB (Quant) | Mode | Docs | Write (docs/s) | Index Build (s) | Storage (GiB) | Write CPU/RAM | Index CPU/RAM |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for db_key, data in runs_by_db.items():
        a1 = data.get("phases", {}).get("a1", {})
        if not a1:
            continue
        idx_total = sum(a1.get("index_timings_sec", {}).values())
        st = a1.get("storage", {})
        gib = st.get("total_gib", st.get("total_mongod_gib"))
        lines.append(
            f"| {db_key} | {a1.get('mode', '-')} | {a1.get('total_docs', 0)} | "
            f"{_fmt(a1.get('write_docs_per_sec'))} | {_fmt(idx_total)} | {_fmt(gib)} | "
            f"{_fmt_res(a1.get('resources_write'))} | {_fmt_res(a1.get('resources_index'))} |"
        )

    lines.extend(
        [
            "",
            "## 2. Time-to-Visibility / Freshness (A3 — 秒級即時性)",
            "",
            "| DB (Quant) | BG Write (docs/s) | FTS p50/p95 (ms) | ANN p50/p95 (ms) | Timeouts (FTS/ANN) | CPU/RAM |",
            "| :--- | ---: | :--- | :--- | :--- | :--- |",
        ]
    )
    for db_key, data in runs_by_db.items():
        a3 = data.get("phases", {}).get("a3", {})
        for _, row in a3.items():
            fts_v = row.get("fts_visibility_ms", {})
            ann_v = row.get("ann_visibility_ms", {})
            lines.append(
                f"| {db_key} | {row.get('bg_write_rate_dps', 0)} | "
                f"{_fmt(fts_v.get('p50_ms'))} / {_fmt(fts_v.get('p95_ms'))} | "
                f"{_fmt(ann_v.get('p50_ms'))} / {_fmt(ann_v.get('p95_ms'))} | "
                f"{row.get('fts_timeout_count', 0)} / {row.get('ann_timeout_count', 0)} | "
                f"{_fmt_res(row.get('resources'))} |"
            )

    lines.extend(
        [
            "",
            "## 3. Pure ANN Retrieval (B1 — K=10 Recall vs Latency & CPU/RAM)",
            "",
            "| DB (Quant) | Effort | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | QPS | CPU/RAM |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for db_key, data in runs_by_db.items():
        for r in data.get("phases", {}).get("b1", {}).get("runs", []):
            if r.get("k") != 10:
                continue
            lat = r.get("latency", {})
            lines.append(
                f"| {db_key} | {r.get('effort')} | {_fmt(r.get('recall_at_k'))} | "
                f"{_fmt(lat.get('p50_ms'))} | {_fmt(lat.get('p95_ms'))} | {_fmt(lat.get('p99_ms'))} | "
                f"{_fmt(lat.get('qps'))} | {_fmt_res(r.get('resources'))} |"
            )

    lines.extend(
        [
            "",
            "## 4. Pure FTS / BM25 Retrieval (B2 — K=10 原文分層 En / Zh / Mixed)",
            "",
            "| DB (Quant) | Stratum | Hit Rate | Avg Hits | p50 (ms) | p95 (ms) | QPS | CPU/RAM |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for db_key, data in runs_by_db.items():
        k10 = data.get("phases", {}).get("b2", {}).get("k_10", {})
        for label, r in k10.items():
            lat = r.get("latency", {})
            lines.append(
                f"| {db_key} | {label} | {_fmt(r.get('hit_rate'))} | {_fmt(r.get('avg_hits_returned'))} | "
                f"{_fmt(lat.get('p50_ms'))} | {_fmt(lat.get('p95_ms'))} | {_fmt(lat.get('qps'))} | "
                f"{_fmt_res(r.get('resources'))} |"
            )

    lines.extend(
        [
            "",
            "## 5. Metadata Filtered ANN (B3 — Selectivity 50% -> 0.1%)",
            "",
            "| DB (Quant) | Selectivity | Recall@10 | Underfill Rate | p95 (ms) | QPS | CPU/RAM |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for db_key, data in runs_by_db.items():
        ann_f = data.get("phases", {}).get("b3", {}).get("ann_filtered", {})
        for sel_key, r in ann_f.items():
            lat = r.get("latency", {})
            lines.append(
                f"| {db_key} | {sel_key} | {_fmt(r.get('recall_at_k'))} | {_fmt(r.get('underfill_rate'))} | "
                f"{_fmt(lat.get('p95_ms'))} | {_fmt(lat.get('qps'))} | {_fmt_res(r.get('resources'))} |"
            )

    if has_pareto or has_filter or has_res:
        lines.extend(["", "## 6. Charts", ""])
        if has_pareto:
            lines.append("![ANN Pareto](charts/ann_pareto.png)")
        if has_filter:
            lines.append("![Filtered Selectivity](charts/filtered_selectivity.png)")
        if has_res:
            lines.append("![Resource Peaks](charts/resource_peaks.png)")

    report_path = out_dir / "comparison_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
