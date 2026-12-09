"""Tests of savier.imageqc.tile_metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from savier.imageqc import tile_metrics
from savier.imageqc.geometry import MASK_DOWNSAMPLE
from savier.imageqc.grading import grade
from savier.thresholds import read_imageqc_thresholds
from savier.verdicts import NOT_COMPUTED
from tests.imageqc.tables import MIN_COV, TILE, maps, tile_grid


def run(tmp_path: Path, df: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
    """roi_qc_metrics on *df*, as the JSON file holds it; it writes no file."""
    kwargs.setdefault("image_shape", (int(df["y2"].max()), int(df["x2"].max())))
    metrics = tile_metrics.roi_qc_metrics(
        df,
        {"status": "PASS"},
        TILE,
        min_tissue_coverage_for_qc=MIN_COV,
        lap_sigma=1.5,
        **kwargs,
    )
    assert list(tmp_path.iterdir()) == []
    return json.loads(json.dumps(metrics))


def test_the_metrics_have_their_blocks_in_order(tmp_path: Path) -> None:
    metrics = run(tmp_path, tile_grid(), snr_summary={"verdict": "PASS"}, **maps())
    assert list(metrics) == [
        "roi_size_pixels",
        "xoa_version",
        "segmentation_software",
        "total_rois",
        "rois_in_tissue",
        "focus_score",
        "focus_score_norm",
        "raw_intensity",
        "tissue_coverage",
        "intensity_quality",
        "tissue_mask_qc",
        "stain_percentiles_whole_grid",
        "blur_gmm_1d",
        "blur_gmm_2d",
        "gmm_comparison",
        "snr",
        "morphology",
        "laplacian_sharpness",
    ]


def test_the_optional_blocks_need_their_inputs(tmp_path: Path) -> None:
    # Only the 2D class, the distance maps and the SNR summary can be missing.
    metrics = run(tmp_path, tile_grid().drop(columns=["is_blurred_gmm_2d"]))
    for block in ("blur_gmm_2d", "gmm_comparison", "morphology", "snr"):
        assert block not in metrics
    assert "blur_gmm_1d" in metrics and "laplacian_sharpness" in metrics


@pytest.mark.parametrize(
    "column", ["tissue_coverage", "is_blurred_gmm", "is_low_intensity", "is_boundary_roi"]
)
def test_a_tile_table_without_a_column_of_every_run_raises(tmp_path: Path, column: str) -> None:
    # roi.py and classify_tile_blur write these for every tile table.
    with pytest.raises(KeyError, match=column):
        run(tmp_path, tile_grid().drop(columns=[column]), **maps())


@pytest.mark.parametrize(
    ("flag", "prob", "block"),
    [
        ("is_blurred_gmm", "blur_prob_gmm", "blur_gmm_1d"),
        ("is_blurred_gmm_2d", "blur_prob_gmm_2d", "blur_gmm_2d"),
    ],
)
def test_a_gmm_blur_block_counts_all_tiles_and_the_qc_tissue_tiles(
    tmp_path: Path, flag: str, prob: str, block: str
) -> None:
    df = tile_grid(1, 4)
    df["tissue_coverage"] = [1.0, 1.0, 0.0, 0.4]
    df[flag] = [True, False, True, True]
    df["is_low_intensity"] = [False, True, True, False]
    df[prob] = [0.9, 0.1, np.nan, 0.8]
    got = run(tmp_path, df)[block]
    assert got == {
        "total_rois": 4,
        "rois_blurred_gmm": 3,
        "rois_low_intensity": 2,
        "pct_blurred_gmm": 75.0,
        "pct_low_intensity": 50.0,
        "total_rois_tissue_filtered": 2,
        "rois_blurred_gmm_tissue_filtered": 1,
        "rois_low_intensity_tissue_filtered": 1,
        "pct_blurred_gmm_tissue_filtered": 50.0,
        "pct_low_intensity_tissue_filtered": 50.0,
        "tissue_coverage_min_for_qc": MIN_COV,
        "blur_prob_mean": pytest.approx(0.6),
        "blur_prob_median": 0.8,
    }


def test_the_gmm_comparison_counts_the_agreement(tmp_path: Path) -> None:
    df = tile_grid(1, 4)
    df["is_blurred_gmm"] = [True, True, False, False]
    df["is_blurred_gmm_2d"] = [True, False, True, False]
    assert run(tmp_path, df)["gmm_comparison"] == {
        "agreement_pct": 50.0,
        "both_blurred": 1,
        "both_in_focus": 1,
        "only_1d_blurred": 1,
        "only_2d_blurred": 1,
    }


def test_the_largest_bad_zone_is_four_connected(tmp_path: Path) -> None:
    df = tile_grid(3, 3)
    df["tissue_coverage"] = 1.0
    df["dapi_intensity"] = 100.0
    # Bad tiles: an L of three (0,0),(0,1),(1,1) and one diagonal neighbour (2,2).
    df["is_blurred_gmm_2d"] = [True, True, False, False, True, False, False, False, True]
    shape = (3 * TILE // MASK_DOWNSAMPLE, 3 * TILE // MASK_DOWNSAMPLE)
    morph = run(tmp_path, df, distance_map=np.zeros(shape), distance_map2=np.zeros(shape))[
        "morphology"
    ]
    assert morph["cluster_zone_bad_fraction"] == pytest.approx(3 / 9)
    assert morph["usable_tissue_frac"] == pytest.approx(5 / 9)


def test_the_edge_and_hole_fractions_count_the_extent_tiles_past_the_thresholds(
    tmp_path: Path,
) -> None:
    df = tile_grid(1, 4)
    df["tissue_coverage"] = [1.0, 1.0, 1.0, 0.0]
    shape = (TILE // MASK_DOWNSAMPLE, 4 * TILE // MASK_DOWNSAMPLE)
    edge = np.zeros(shape)
    hole = np.zeros(shape)
    width = TILE // MASK_DOWNSAMPLE
    edge[:, :width] = 100.0  # tile 0 is past the edge threshold
    hole[:, width : 2 * width] = 100.0  # tile 1 is past the hole threshold
    morph = run(
        tmp_path,
        df,
        distance_map=edge,
        distance_map2=hole,
        edge_distance_threshold=50.0,
        hole_distance_threshold=50.0,
    )["morphology"]
    assert morph["edge_zone_frac"] == pytest.approx(1 / 3)
    assert morph["hole_area_frac"] == pytest.approx(1 / 3)
    assert morph["n_tissue_rois"] == 3


def test_a_uniform_slide_has_no_focus_laplacian_correlation(tmp_path: Path) -> None:
    df = tile_grid()
    df["tissue_coverage"] = 1.0
    df["is_boundary_roi"] = False
    df["dapi_lap_var"] = 10.0
    df["dapi_focus_score"] = 2.0
    lap = run(tmp_path, df)["laplacian_sharpness"]
    assert lap["focus_lap_spearman_corr"] is None
    assert lap["focus_lap_corr_status"] == "uniform"
    assert lap["iqr_uniform"] is True


def test_the_component_separation_is_cohens_d_of_log_laplacian(tmp_path: Path) -> None:
    df = tile_grid()
    df["tissue_coverage"] = 1.0
    df["is_boundary_roi"] = False
    lap = run(tmp_path, df)["laplacian_sharpness"]
    log_lap = np.log1p(df["dapi_lap_var"].to_numpy())
    blur = df["is_blurred_gmm_2d"].to_numpy()
    a, b = log_lap[blur], log_lap[~blur]
    pooled = np.sqrt(
        ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    )
    assert lap["component_separation"] == pytest.approx(abs(b.mean() - a.mean()) / pooled)
    assert lap["n_rois_used"] == len(df)


def test_no_tissue_tile_fails_the_tissue_mask_qc(tmp_path: Path) -> None:
    df = tile_grid().assign(tissue_coverage=0.0)
    metrics = run(tmp_path, df)
    assert metrics["tissue_mask_qc"]["status"] == "FAIL"
    assert metrics["rois_in_tissue"] == 0


def test_a_gmm_blur_block_without_qc_tissue_tiles_has_no_share(tmp_path: Path) -> None:
    df = tile_grid(1, 3)
    df["tissue_coverage"] = [0.05, 0.10, 0.15]
    df["is_blurred_gmm_2d"] = True
    block = run(tmp_path, df)["blur_gmm_2d"]
    assert block["total_rois_tissue_filtered"] == 0
    assert block["pct_blurred_gmm_tissue_filtered"] is None
    assert block["pct_low_intensity_tissue_filtered"] is None


def test_no_qc_tissue_tile_grades_tiles_in_focus_as_not_computed(
    image_outputs: dict[str, Any],
) -> None:
    df = tile_grid(1, 3)
    df["tissue_coverage"] = [0.05, 0.10, 0.15]
    df["is_blurred_gmm_2d"] = True
    image_outputs["roi"]["blur_gmm_2d"] = tile_metrics.gmm_blur_summary(
        df, "is_blurred_gmm_2d", "blur_prob_gmm_2d", MIN_COV
    )
    graded = grade(
        image_outputs["roi"],
        image_outputs["intensity"],
        image_outputs["cells"],
        image_outputs["snr"],
        read_imageqc_thresholds().config,
    )
    tiles = graded["metrics"]["tiles_in_focus"]
    assert (tiles["value"], tiles["verdict"]) == (None, NOT_COMPUTED)
    assert tiles["denominator"] == "no tissue tiles"


def test_an_all_stain_mask_of_the_wrong_shape_raises_naming_both_shapes(tmp_path: Path) -> None:
    # A 6 x 8 grid of 32-px tiles is 192 x 256 px: the mask must be 24 x 32 at 1/8.
    m = maps()
    m["multistain_whole_sample"] = m["multistain_whole_sample"][:20, :30]
    with pytest.raises(ValueError, match=r"shape \(20, 30\).*192 x 256"):
        run(tmp_path, tile_grid(), **m)
