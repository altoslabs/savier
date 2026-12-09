"""Tests of savier.imageqc.cell_metrics."""

from __future__ import annotations

import pandas as pd
import pytest

from savier.imageqc import cell_metrics
from tests.imageqc.tables import FLOORS, cells


def _image_metrics(df: pd.DataFrame) -> dict:
    return cell_metrics.image_qc_metrics(
        df,
        ccfs_low_texture_threshold=0.25,
        min_tissue_coverage=0.2,
        pick_critical=FLOORS.__getitem__,
    )


def test_the_cluster_blocks_count_each_cluster() -> None:
    df = cells()
    metrics = _image_metrics(df)
    for _, grp in df.groupby("Cluster_kmeans10"):
        cluster = int(grp["Cluster_kmeans10"].iloc[0])
        blur = metrics["cluster_blur"][cluster]
        ccfs = metrics["cluster_ccfs"][cluster]
        assert list(blur) == ["n_cells", "n_blurred", "pct_blurred", "median_ccfs_dapi"]
        assert list(ccfs) == ["n_cells", "n_low_texture", "pct_low_texture", "median_ccfs_dapi"]
        assert blur["n_cells"] == ccfs["n_cells"] == len(grp)
        assert blur["n_blurred"] == int(grp["is_blurred_gmm_2d_roi"].sum())
        assert ccfs["n_low_texture"] == int(grp["is_low_nuclear_texture"].sum())
        assert ccfs["pct_low_texture"] == round(100.0 * ccfs["n_low_texture"] / len(grp), 2)
    assert metrics["cluster_blur_method"] == "is_blurred_gmm_2d_roi"


def test_without_the_tile_class_the_cluster_blur_uses_the_texture_flag() -> None:
    metrics = _image_metrics(cells().drop(columns="is_blurred_gmm_2d_roi"))
    assert metrics["cluster_blur_method"] == "is_low_nuclear_texture"
    assert "pct_blurred_gmm_2d_roi" not in metrics


def test_the_blur_share_counts_the_solid_tissue_cells_only() -> None:
    df = cells()
    metrics = _image_metrics(df)
    solid = df["roi_tissue_coverage"] >= 0.2
    assert metrics["cells_evaluated_for_blur"] == int(solid.sum())
    assert metrics["cells_blurred_gmm_2d_roi"] == int(df.loc[solid, "is_blurred_gmm_2d_roi"].sum())
    assert metrics["pct_blurred_gmm_2d_roi_denominator"] == "solid_tissue_cells_coverage_ge_0.2"


def test_the_dense_region_counts_leave_out_region_zero() -> None:
    df = cells()
    metrics = cell_metrics.cell_qc_summary(df, roi_size=35)
    ids = sorted(df["Dense-Intensity-Region-ID"].unique().tolist())
    assert metrics["unique_dense_intensity_regions"] == ids
    assert metrics["total_dense_intensity_regions"] == len([i for i in ids if i > 0])


def test_the_below_floor_share_uses_the_channel_floor() -> None:
    df = cells()
    metrics = _image_metrics(df)
    expected = round(100.0 * int((df["mean_intensity"] < 500.0).sum()) / len(df), 4)
    assert metrics["pct_cells_below_intensity_DAPI"] == pytest.approx(expected, abs=0)
    assert "pct_cells_below_intensity_Boundary" not in metrics


def test_the_cell_summary_counts_the_flags() -> None:
    df = cells()
    summary = cell_metrics.cell_qc_summary(df, roi_size=35)
    assert summary["total_cells"] == len(df)
    assert summary["cells_near_edge"] == int(df["is_near_edge"].sum())
    assert summary["roi_size_used"] == 35
    assert summary["cells_blurred_gmm_2d_roi"] == int(df["is_blurred_gmm_2d_roi"].sum())
    agreement = int((df["is_low_nuclear_texture"] == df["is_blurred_gmm_2d_roi"]).sum())
    assert summary["classification_agreement_gmm_2d_count"] == agreement


def test_the_cell_summary_without_tile_scores_has_no_tile_keys() -> None:
    summary = cell_metrics.cell_qc_summary(cells().drop(columns="DAPI_RFS_roi"), roi_size=35)
    assert "roi_size_used" not in summary and "cells_blurred_gmm_2d_roi" not in summary


def test_the_summaries_do_not_change_the_cell_table() -> None:
    df = cells()
    before = df.copy()
    _image_metrics(df)
    cell_metrics.cell_qc_summary(df, roi_size=35)
    pd.testing.assert_frame_equal(df, before)


def test_the_region_summary_counts_and_centres_the_cells_of_each_dense_region() -> None:
    df = pd.DataFrame(
        {
            "cell_id": ["a", "b", "c", "d"],
            "x": [0, 2, 10, 99],
            "y": [4, 6, 20, 99],
            "Dense-Intensity-Region-ID": [1, 1, 2, 0],
        }
    )
    summary = cell_metrics.dense_region_summary(df)
    assert summary.to_dict("list") == {
        "Dense-Intensity-Region-ID": [1, 2],
        "cell_count": [2, 1],
        "mean_x": [1.0, 10.0],
        "mean_y": [5.0, 20.0],
        "annotation": ["", ""],
    }
