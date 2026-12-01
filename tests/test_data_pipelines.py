"""Tests for Track 2 CSV parsing, scientific augmentation, and exact KNN ground truth."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from tests.conftest import build_mini_dataset


def test_track2_augmentation_and_exact_ground_truth(tmp_path: Path) -> None:
    ds = build_mini_dataset(tmp_path, n_base=80, target_total=240, dims=64, num_queries=30)

    aug_report = ds["aug_report"]
    assert aug_report["base_docs"] == 80
    assert aug_report["target_total_docs"] == 240
    assert aug_report["augmented_geometry"]["exact_duplicate_rate"] == 0.0
    assert pq.ParquetFile(ds["docs_path"]).metadata.num_rows == 240

    gt_stats = ds["gt_stats"]
    assert gt_stats["num_queries"] == 30
    assert gt_stats["total_docs"] == 240
    for key in ("unfiltered", "filter_50", "filter_10", "filter_1", "filter_0_1"):
        assert key in gt_stats["selectivity_actual"]
