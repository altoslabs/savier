"""Tests of savier.imageqc.outputs: each writer writes what its pure function computes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from savier.imageqc import blur, cell_metrics, intensity, outputs, tile_metrics
from savier.thresholds import read_imageqc_thresholds
from tests.imageqc.tables import FLOORS, MIN_COV, TILE, cells, maps, tile_grid


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def test_the_roi_writer_writes_the_tile_metrics(tmp_path: Path) -> None:
    df, m, stats = tile_grid(), maps(), {"status": "PASS"}
    kwargs: dict[str, Any] = {
        "image_shape": (int(df["y2"].max()), int(df["x2"].max())),
        "min_tissue_coverage_for_qc": MIN_COV,
        "lap_sigma": 1.5,
        **m,
    }
    outputs.save_roi_qc_metrics(df, stats, tmp_path, TILE, **kwargs)
    expected = json.loads(json.dumps(tile_metrics.roi_qc_metrics(df, stats, TILE, **kwargs)))
    assert _read(tmp_path / "roi_qc_metrics.json") == expected


def test_the_image_writer_writes_the_cell_metrics(tmp_path: Path) -> None:
    df = cells()
    outputs.save_image_qc_metrics(
        ccfs_low_texture_threshold=0.25,
        min_tissue_coverage=0.2,
        pick_critical=FLOORS.__getitem__,
        data={"outdir": tmp_path},
        new_df=df.copy(),
    )
    expected = cell_metrics.image_qc_metrics(
        df,
        ccfs_low_texture_threshold=0.25,
        min_tissue_coverage=0.2,
        pick_critical=FLOORS.__getitem__,
    )
    assert _read(tmp_path / "image_qc_metrics.json") == json.loads(json.dumps(expected))


def test_the_cell_writer_writes_the_summary_and_the_tile_size(tmp_path: Path) -> None:
    df = cells()
    outputs.save_cell_qc_metrics(df.copy(), tmp_path, roi_size=35)
    expected = cell_metrics.cell_qc_summary(df, roi_size=35)
    assert _read(tmp_path / "image_qc_cell_metrics.json") == json.loads(json.dumps(expected))
    assert (tmp_path / "roi_size.txt").read_text() == "35\n"
    header = (tmp_path / "image_qc_cell_metrics.csv").read_text().splitlines()[0]
    assert header.split(",")[0] == "cell_id"


def test_the_blur_writer_writes_the_blur_config_and_the_tile_count(tmp_path: Path) -> None:
    df = tile_grid().drop(columns=["is_blurred_gmm", "is_blurred_gmm_2d", "is_low_intensity"])
    result = blur.classify_tile_blur(
        blur_prob_threshold=0.5,
        min_tissue_coverage=MIN_COV,
        roi_focus_score_percentile=10.0,
        roi_intensity_threshold=55.0,
        df_grid_roi=df,
    )
    outputs.save_blur_threshold_config(
        blur_prob_threshold=0.5,
        roi_focus_score_percentile=10.0,
        roi_intensity_threshold=55.0,
        blur_component_idx=result.blur_component_idx,
        blur_component_idx_2d=result.blur_component_idx_2d,
        data={"outdir": tmp_path},
        df_grid_roi=result.df_grid_roi,
        gmm=result.gmm,
        gmm_2d=result.gmm_2d,
        roi_threshold=result.roi_threshold,
    )
    expected = blur.blur_threshold_config(
        result, blur_prob_threshold=0.5, focus_percentile=10.0, intensity_threshold=55.0
    )
    assert _read(tmp_path / "roi_blur_threshold.json") == json.loads(json.dumps(expected))
    assert (tmp_path / "roi_count.txt").read_text() == str(len(df))


def test_the_intensity_writer_writes_null_counts_for_an_absent_channel(tmp_path: Path) -> None:
    tiles = pd.DataFrame(
        {
            "dapi_intensity": [100.0] * 10,
            "boundary_intensity": [100.0] * 10,
            "intrna_intensity": [float("nan")] * 10,
            "tissue_coverage": [1.0] * 10,
        }
    )
    _pick, stats = intensity.assess_intensity(
        min_tissue_coverage=0.5,
        df_roi_intensities=tiles,
        qc_thresholds=read_imageqc_thresholds().config,
        xoa_major=4,
    )
    outputs.save_intensity_assessment(stats, tmp_path)
    written = _read(tmp_path / "intensity_assessment.json")["intrna"]
    assert written["n_tissue_rois_below_critical"] is None
    assert written["pct_tissue_roi_below_critical"] is None


def test_the_cell_table_writer_puts_cell_id_first_and_keeps_the_frame(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "x": [1, 3, 5],
            "y": [2, 4, 6],
            "cell_id": ["a", "b", "c"],
            "Dense-Intensity-Region-ID": [0, 1, 1],
        }
    )
    columns = list(df.columns)
    outputs.save_cell_tables(data={"outdir": tmp_path}, new_df=df)
    header = (tmp_path / "image_qc_metrics.csv").read_text().splitlines()[0]
    assert (header, list(df.columns)) == ("cell_id,x,y,Dense-Intensity-Region-ID", columns)
    summary = pd.read_csv(tmp_path / "dense_intensity_regions_summary.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(summary, cell_metrics.dense_region_summary(df))
