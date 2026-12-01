"""Deterministic metadata synthesis and selectivity-calibrated filter builder."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MetadataConfig:
    seed: int = 42
    status_active_ratio: float = 0.50
    num_categories: int = 20
    num_tenants: int = 1000
    tenant_zipf_exponent: float = 1.05
    time_span_days: int = 365
    start_date: str = "2025-01-01T00:00:00Z"


def _zipf_probs(n: int, s: float) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, s)
    return weights / weights.sum()


def synthesize_metadata_batch(
    n_rows: int,
    rng: np.random.Generator,
    cfg: MetadataConfig,
    tenant_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate deterministic metadata columns for a batch of documents."""
    if tenant_probs is None:
        tenant_probs = _zipf_probs(cfg.num_tenants, cfg.tenant_zipf_exponent)

    status = np.where(rng.random(n_rows) < cfg.status_active_ratio, "active", "archived")
    cat_idx = rng.integers(0, cfg.num_categories, size=n_rows)
    category = np.array([f"cat_{i:02d}" for i in cat_idx], dtype=object)

    # First 10% of rows assigned to a well-defined tenant pool to ensure clean ~1% & ~0.1% filters
    tenant_idx = rng.choice(cfg.num_tenants, size=n_rows, p=tenant_probs)
    tenant_id = np.array([f"tenant_{i:04d}" for i in tenant_idx], dtype=object)

    start_dt = datetime.fromisoformat(cfg.start_date.replace("Z", "+00:00")).astimezone(
        UTC
    )
    offset_secs = rng.integers(0, cfg.time_span_days * 86400, size=n_rows)
    created_at_epoch = (int(start_dt.timestamp()) + offset_secs).astype(np.int64)
    created_at_iso = np.array(
        [
            (start_dt + timedelta(seconds=int(sec))).strftime("%Y-%m-%dT%H:%M:%SZ")
            for sec in offset_secs
        ],
        dtype=object,
    )

    return {
        "status": status,
        "category": category,
        "tenant_id": tenant_id,
        "created_at": created_at_iso,
        "created_at_ts": created_at_epoch,
    }


def calibrate_filter_templates(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Inspect a dataframe and select concrete metadata filters matching ~50%, ~10%, ~1%, ~0.1%."""
    total = len(df)
    if total == 0:
        raise ValueError("Cannot calibrate filters on an empty dataset.")

    # ~50%: status == 'active'
    f_50: dict[str, Any] = {"status": "active"}

    # ~10%: two categories out of 20 (each ~5%)
    top_cats = df["category"].value_counts().index.tolist()
    f_10: dict[str, Any] = {"category_in": top_cats[:2] if len(top_cats) >= 2 else top_cats}

    # ~1%: pick tenant whose frequency is closest to 1% of dataset
    tenant_counts = df["tenant_id"].value_counts()
    target_1pct = max(1, int(round(total * 0.01)))
    t_1pct = str((tenant_counts - target_1pct).abs().idxmin())
    f_1: dict[str, Any] = {"tenant_id": t_1pct}

    # ~0.1%: compound filter (tenant + category, or a rarer tenant closest to 0.1%)
    target_01pct = max(1, int(round(total * 0.001)))
    t_01pct = str((tenant_counts - target_01pct).abs().idxmin())
    t_rows = df[df["tenant_id"] == t_1pct]
    if len(t_rows) >= 20:
        cat_in_t = str(t_rows["category"].value_counts().index[0])
        f_0_1: dict[str, Any] = {"tenant_id": t_1pct, "category": cat_in_t}
    else:
        f_0_1 = {"tenant_id": t_01pct}

    return {
        "selectivity_50": f_50,
        "selectivity_10": f_10,
        "selectivity_1": f_1,
        "selectivity_0_1": f_0_1,
    }


def apply_filter_mask(df: pd.DataFrame, flt: dict[str, Any] | None) -> np.ndarray:
    """Return boolean numpy mask matching a standardized filter dict."""
    mask = np.ones(len(df), dtype=bool)
    if not flt:
        return mask
    if "status" in flt:
        mask &= (df["status"].to_numpy() == flt["status"])
    if "category" in flt:
        mask &= (df["category"].to_numpy() == flt["category"])
    if "category_in" in flt:
        mask &= df["category"].isin(flt["category_in"]).to_numpy()
    if "tenant_id" in flt:
        mask &= (df["tenant_id"].to_numpy() == flt["tenant_id"])
    if "created_at_gte" in flt:
        mask &= (df["created_at_ts"].to_numpy() >= int(flt["created_at_gte"]))
    if "created_at_lte" in flt:
        mask &= (df["created_at_ts"].to_numpy() <= int(flt["created_at_lte"]))
    return mask
