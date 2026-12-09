"""Tests of savier.imageqc.snr.spatial."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from savier.exceptions import SavierError
from savier.imageqc.snr import spatial
from savier.thresholds import read_imageqc_thresholds


def _grid(n: int = 16) -> pd.DataFrame:
    side = int(np.sqrt(n))
    yy, xx = np.divmod(np.arange(side * side), side)
    return pd.DataFrame(
        {
            "x1": xx * 35,
            "x2": xx * 35 + 35,
            "y1": yy * 35,
            "y2": yy * 35 + 35,
            "neg_pct": np.random.default_rng(0).random(side * side),
        }
    )


def test_moran_without_esda_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "esda.moran", None)
    with pytest.raises(ImportError):
        spatial.compute_neg_spatial_autocorrelation(
            _grid(), include_moran=True, snr_thresholds=read_imageqc_thresholds().config["snr"]
        )


def test_without_moran_only_the_quadrant_summary_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "esda.moran", None)
    out = spatial.compute_neg_spatial_autocorrelation(
        _grid(), include_moran=False, snr_thresholds=read_imageqc_thresholds().config["snr"]
    )
    assert "moran_i" not in out
    assert out["verdict"] in ("PASS", "WARN", "FAIL")


_NEG = read_imageqc_thresholds().config["snr"]["neg_spatial"]


@pytest.mark.parametrize(
    "spread, expected",
    [
        (_NEG["quadrant_spread_warn"], "PASS"),
        (_NEG["quadrant_spread_warn"] + 1e-6, "WARN"),
        (_NEG["quadrant_spread_fail"], "WARN"),
        (_NEG["quadrant_spread_fail"] + 1e-6, "FAIL"),
    ],
)
def test_quadrant_spread_meets_its_cuts_inclusively(spread: float, expected: str) -> None:
    assert spatial.quadrant_verdict(spread, _NEG) == expected


@pytest.mark.parametrize(
    "moran, p_sim, expected",
    [
        (_NEG["moran_warn"], 0.01, "PASS"),
        (_NEG["moran_warn"] + 1e-6, 0.01, "WARN"),
        (_NEG["moran_fail"] + 1e-6, 0.01, "FAIL"),
        (_NEG["moran_fail"] + 1e-6, spatial.MORAN_P_SIM_PASS, "PASS"),
        (_NEG["moran_fail"] + 1e-6, float("nan"), "FAIL"),
    ],
)
def test_moran_is_graded_unless_not_significant(moran: float, p_sim: float, expected: str) -> None:
    assert spatial.moran_verdict(moran, p_sim, _NEG) == expected


def test_a_nan_moran_is_not_computed() -> None:
    assert spatial.moran_verdict(float("nan"), 0.01, _NEG) == "NOT_COMPUTED"


@pytest.mark.parametrize("value", [0.0, 0.1])
def test_a_constant_negative_control_share_grades_on_the_quadrant_alone(value: float) -> None:
    # Moran's I of a constant field is 0/0: esda returns NaN with p_sim = 0.01.
    grid = _grid().assign(neg_pct=value)
    out = spatial.compute_neg_spatial_autocorrelation(
        grid, include_moran=True, snr_thresholds=read_imageqc_thresholds().config["snr"]
    )
    assert np.isnan(out["moran_i"])
    assert out["moran_verdict"] == "NOT_COMPUTED"
    assert out["verdict"] == out["quadrant_verdict"] == "PASS"


def _diagonal_band(roi: int = 35, n: int = 20) -> pd.DataFrame:
    """Uniform neg_pct on a diagonal band two tiles wide: quadrant 3 has no tile."""
    cols = np.array([c for i in range(n) for c in (i, i + 1)])
    rows = np.array([i for i in range(n) for _ in (0, 1)])
    return pd.DataFrame(
        {
            "x1": cols * roi,
            "x2": cols * roi + roi,
            "y1": rows * roi,
            "y2": rows * roi + roi,
            "neg_pct": np.full(cols.size, 0.05),
        }
    )


def test_a_uniform_field_with_an_empty_quadrant_has_no_spread() -> None:
    out = spatial.compute_neg_spatial_autocorrelation(
        _diagonal_band(), snr_thresholds=read_imageqc_thresholds().config["snr"]
    )
    assert out["quadrant_counts"] == [19, 1, 0, 20]
    assert out["quadrant_neg_pct_means"][2] is None
    # The quadrant means of a constant field differ only by rounding.
    assert out["quadrant_spread_index"] == pytest.approx(0.0, abs=1e-12)
    assert (out["quadrant_verdict"], out["verdict"]) == ("PASS", "PASS")


def test_one_quadrant_with_tiles_is_not_computed() -> None:
    tiles = pd.DataFrame(
        {"x1": [0] * 8, "x2": [35] * 8, "y1": [0] * 8, "y2": [35] * 8, "neg_pct": [0.05] * 8}
    )
    out = spatial.compute_neg_spatial_autocorrelation(
        tiles, snr_thresholds=read_imageqc_thresholds().config["snr"]
    )
    assert out["quadrant_verdict"] == "NOT_COMPUTED"
    assert out["quadrant_spread_index"] is None
    assert "verdict" not in out, "a part without a value has no verdict"


def test_the_snr_aggregate_lists_an_uncomputed_quadrant_part() -> None:
    from savier.imageqc.snr.summary import aggregate_snr_verdict

    tiles = pd.DataFrame(
        {"x1": [0] * 8, "x2": [35] * 8, "y1": [0] * 8, "y2": [35] * 8, "neg_pct": [0.05] * 8}
    )
    part = spatial.compute_neg_spatial_autocorrelation(
        tiles, snr_thresholds=read_imageqc_thresholds().config["snr"]
    )
    out = aggregate_snr_verdict({"SNR_roi_neg_spatial": part})
    assert out == {
        "overall_snr_verdict": "NOT_COMPUTED",
        "components_not_computed": ["SNR_roi_neg_spatial"],
    }


@pytest.mark.parametrize("module", spatial.MORAN_MODULES)
def test_moran_without_its_extra_raises_naming_the_extra(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # import raises ModuleNotFoundError
    with pytest.raises(SavierError, match=r"pip install 'savier\[spatial-stats\]'"):
        spatial.require_moran()


def test_moran_with_its_extra_passes_the_check() -> None:
    pytest.importorskip("esda")
    pytest.importorskip("libpysal")
    spatial.require_moran()
