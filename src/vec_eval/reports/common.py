"""Shared report loading and Markdown formatting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def fmt_val(v: Any, suffix: str = "") -> str:
    """Format numeric or optional values concisely for Markdown tables."""
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.3g}{suffix}"
    return f"{v}{suffix}"


def fmt_resource_summary(res: dict[str, Any] | None) -> str:
    """Format CPU & Memory summary dict into a compact table cell string."""
    if not res or res.get("cpu_cores_max") is None:
        return "N/A"
    return (
        f"CPU avg/max: {res['cpu_cores_avg']:.2f}/{res['cpu_cores_max']:.2f}c | "
        f"RAM avg/max: {res['mem_gib_avg']:.2f}/{res['mem_gib_max']:.2f} GiB "
        f"({res.get('mem_pct_of_limit_max', 0):.1f}%)"
    )


def load_run_summaries(results_dir: str | Path) -> list[dict[str, Any]]:
    """Discover and parse all `summary.json` files beneath `results_dir`."""
    res_dir = Path(results_dir)
    runs = [json.loads(jf.read_text(encoding="utf-8")) for jf in sorted(res_dir.glob("**/summary.json"))]
    if not runs:
        raise FileNotFoundError(f"No summary.json files found under {res_dir}")
    return runs
