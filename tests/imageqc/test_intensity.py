"""Tests of savier.imageqc.intensity."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from savier.imageqc import intensity
from savier.thresholds import read_imageqc_thresholds


def test_intensity_quality_never_fails() -> None:
    # All tiles far below the critical floor.
    df = pd.DataFrame(
        {
            "dapi_intensity": [10.0] * 100,
            "boundary_intensity": [5.0] * 100,
            "intrna_intensity": [5.0] * 100,
            "tissue_coverage": [1.0] * 100,
        }
    )
    thresholds = read_imageqc_thresholds().config
    stats = intensity.assess_raw_intensity_quality(
        df,
        dapi_threshold_critical=500,
        boundary_threshold_critical=100,
        intrna_threshold_critical=300,
        min_tissue_coverage=thresholds["min_tissue_coverage_for_intensity_qc"],
        channel_pct_thresholds=thresholds["channels"],
    )
    for ch in ("dapi", "boundary", "intrna"):
        assert stats[ch]["quality_status"] in ("warn", "pass", "not_available")
        assert stats[ch]["quality_status"] != "fail"
        assert stats[ch]["pct_fail_threshold"] is None
    assert stats["overall_quality"] in ("warn", "pass", "not_available")
    assert stats["overall_quality"] != "fail"


def test_whole_grid_percentiles_all_channels() -> None:
    df = pd.DataFrame(
        {
            "dapi_intensity": list(range(1, 101)),
            "boundary_intensity": list(range(1, 101)),
            "intrna_intensity": list(range(1, 101)),
            "tissue_coverage": [0.0] * 100,
        }
    )
    out = intensity.compute_whole_grid_stain_percentiles(df)
    # Mask-independent: zero tissue coverage must NOT zero the percentiles.
    assert out["dapi"]["p99"] == pytest.approx(99.01, abs=0.5)
    assert out["dapi"]["p95"] == pytest.approx(95.05, abs=0.5)
    for ch in ("dapi", "boundary", "intrna"):
        assert out[ch]["p99"] is not None


_NAN3 = [float("nan")] * 3


def test_whole_grid_percentiles_missing_channel() -> None:
    # roi.py writes a channel the bundle lacks as an all-NaN column.
    df = pd.DataFrame(
        {
            "dapi_intensity": [100.0, 200.0, 300.0],
            "boundary_intensity": _NAN3,
            "intrna_intensity": _NAN3,
        }
    )
    out = intensity.compute_whole_grid_stain_percentiles(df)
    assert out["dapi"]["p99"] is not None
    assert out["boundary"] == {"p95": None, "p99": None}
    assert out["intrna"] == {"p95": None, "p99": None}


def test_whole_grid_percentiles_all_nan_channel() -> None:
    df = pd.DataFrame(
        {
            "dapi_intensity": [float("nan")] * 5,
            "boundary_intensity": [10.0] * 5,
            "intrna_intensity": [float("nan")] * 5,
        }
    )
    out = intensity.compute_whole_grid_stain_percentiles(df)
    assert out["dapi"] == {"p95": None, "p99": None}
    assert out["boundary"]["p99"] == pytest.approx(10.0)


def test_whole_grid_percentiles_empty_df() -> None:
    empty = pd.DataFrame(columns=["dapi_intensity", "boundary_intensity", "intrna_intensity"])
    out = intensity.compute_whole_grid_stain_percentiles(empty)
    for ch in ("dapi", "boundary", "intrna"):
        assert out[ch] == {"p95": None, "p99": None}


_FLOOR = 50.0
_PCT_WARN = 40.0


@pytest.mark.parametrize(
    ("pct_below", "mean", "expected"),
    [
        (_PCT_WARN, _FLOOR, "pass"),
        (_PCT_WARN + 1e-6, 500.0, "warn"),
        (0.0, _FLOOR - 1e-6, "warn"),
    ],
)
def test_channel_meets_its_cuts_inclusively(pct_below: float, mean: float, expected: str) -> None:
    assert intensity.channel_quality_status(pct_below, mean, _FLOOR, _PCT_WARN) == expected


def _assess(thresholds: dict[str, Any]) -> tuple[Callable[[str], float], dict[str, Any]]:
    tiles = pd.DataFrame(
        {
            "dapi_intensity": [100.0] * 10,
            "boundary_intensity": [100.0] * 10,
            "intrna_intensity": [100.0] * 10,
            "tissue_coverage": [1.0] * 10,
        }
    )
    return intensity.assess_intensity(
        min_tissue_coverage=0.5, df_roi_intensities=tiles, qc_thresholds=thresholds, xoa_major=4
    )


def test_the_version_floor_is_used_for_the_bundle_version() -> None:
    thresholds = read_imageqc_thresholds().config
    pick, _stats = _assess(thresholds)
    assert pick("DAPI") == thresholds["channels"]["DAPI"]["intensity_critical_v4"]


def test_a_non_numeric_version_floor_raises() -> None:
    from savier.exceptions import ThresholdConfigError

    thresholds = read_imageqc_thresholds().config
    thresholds["channels"]["DAPI"]["intensity_critical_v4"] = "fifty"
    with pytest.raises(ThresholdConfigError, match="intensity_critical_v4"):
        _assess(thresholds)


def _assess_tiles(tiles: pd.DataFrame) -> dict[str, Any]:
    thresholds = read_imageqc_thresholds().config
    return intensity.assess_raw_intensity_quality(
        tiles,
        dapi_threshold_critical=500,
        boundary_threshold_critical=100,
        intrna_threshold_critical=300,
        min_tissue_coverage=thresholds["min_tissue_coverage_for_intensity_qc"],
        channel_pct_thresholds=thresholds["channels"],
    )


def test_an_absent_channel_has_no_counts(tmp_path: Path) -> None:
    tiles = pd.DataFrame(
        {
            "dapi_intensity": [1000.0] * 10,
            "boundary_intensity": [float("nan")] * 10,
            "intrna_intensity": [1000.0] * 10,
            "tissue_coverage": [1.0] * 10,
        }
    )
    boundary = _assess_tiles(tiles)["boundary"]
    assert boundary["quality_status"] == "not_available"
    assert boundary["n_tissue_rois_below_critical"] is None
    assert boundary["pct_tissue_roi_below_critical"] is None


def test_no_tile_past_the_coverage_filter_gives_no_counts() -> None:
    tiles = pd.DataFrame(
        {
            "dapi_intensity": [1000.0] * 10,
            "boundary_intensity": [1000.0] * 10,
            "intrna_intensity": [1000.0] * 10,
            "tissue_coverage": [0.0] * 10,
        }
    )
    stats = _assess_tiles(tiles)
    assert stats["overall_quality"] == "not_available"
    for channel in ("dapi", "boundary", "intrna"):
        assert stats[channel]["n_tissue_rois_below_critical"] is None
        assert stats[channel]["pct_tissue_roi_below_critical"] is None


def test_a_known_version_without_its_floor_logs_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    thresholds = read_imageqc_thresholds().config
    assert "intensity_critical_v2" not in thresholds["channels"]["DAPI"]
    tiles = pd.DataFrame(
        {
            "dapi_intensity": [1000.0] * 10,
            "boundary_intensity": [1000.0] * 10,
            "intrna_intensity": [1000.0] * 10,
            "tissue_coverage": [1.0] * 10,
        }
    )
    with caplog.at_level("WARNING"):
        pick, _stats = intensity.assess_intensity(
            min_tissue_coverage=0.5, df_roi_intensities=tiles, qc_thresholds=thresholds, xoa_major=2
        )
    assert pick("DAPI") == thresholds["channels"]["DAPI"]["intensity_critical"]
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("intensity_critical_v2" in w and "version 2" in w for w in warnings), warnings


def test_the_intensity_grade_needs_the_tissue_coverage_column() -> None:
    tiles = pd.DataFrame(
        {"dapi_intensity": [1.0], "boundary_intensity": [1.0], "intrna_intensity": [1.0]}
    )
    with pytest.raises(KeyError, match="tissue_coverage"):
        _assess_tiles(tiles)
