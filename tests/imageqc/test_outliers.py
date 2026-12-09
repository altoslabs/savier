"""Tests for the per-cluster outlier rule."""

from __future__ import annotations

from savier.imageqc.outliers import (
    CLUSTER_OUTLIER_FLOOR_PCT,
    CLUSTER_OUTLIER_MIN_CELLS,
    CLUSTER_OUTLIER_MIN_CLUSTERS,
    detect_cluster_outliers,
)


def _stats(rates: list[float], n_cells: int = CLUSTER_OUTLIER_MIN_CELLS) -> dict:
    return {i: {"n_cells": n_cells, "pct": rate} for i, rate in enumerate(rates)}


def test_a_robust_outlier_above_the_floor_is_flagged() -> None:
    stats = _stats([2.0, 3.0, 2.5, 3.5, 2.0, 60.0])
    assert list(detect_cluster_outliers(stats, "pct")) == [5]


def test_an_outlier_below_the_floor_is_not_flagged() -> None:
    stats = _stats([0.1, 0.2, 0.1, 0.2, 0.1, CLUSTER_OUTLIER_FLOOR_PCT - 0.1])
    assert detect_cluster_outliers(stats, "pct") == {}


def test_too_few_large_clusters_flag_nothing() -> None:
    stats = _stats([1.0] * (CLUSTER_OUTLIER_MIN_CLUSTERS - 1) + [90.0])
    stats[0]["n_cells"] = CLUSTER_OUTLIER_MIN_CELLS - 1
    assert detect_cluster_outliers(stats, "pct") == {}


def test_with_no_spread_the_floor_alone_decides() -> None:
    stats = _stats([CLUSTER_OUTLIER_FLOOR_PCT] * CLUSTER_OUTLIER_MIN_CLUSTERS)
    assert len(detect_cluster_outliers(stats, "pct")) == CLUSTER_OUTLIER_MIN_CLUSTERS
