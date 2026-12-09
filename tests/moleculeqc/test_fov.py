"""Tests of savier.moleculeqc.fov."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pandas as pd
import pytest

from savier.moleculeqc.fov import (
    FovDensity,
    fov_density_status,
    fov_quality_status,
    low_outlier_status,
)
from savier.moleculeqc.stream import TranscriptStats
from savier.thresholds import read_moleculeqc_thresholds

_CUTS = read_moleculeqc_thresholds().config["fov_consistency"]
_RULE = {
    "n_gate": _CUTS["n_gate"],
    "z_warn": _CUTS["z_warn"],
    "z_fail": _CUTS["z_fail"],
}


@pytest.mark.parametrize(
    ("dev", "expected"),
    [
        (9.0, "PASS"),
        (-_CUTS["z_warn"], "PASS"),
        (-_CUTS["z_warn"] - 0.01, "WARN"),
        (-_CUTS["z_fail"], "WARN"),
        (-_CUTS["z_fail"] - 0.01, "FAIL"),
    ],
)
def test_only_low_outliers_flag_and_cuts_are_met_inclusively(dev: float, expected: str) -> None:
    assert low_outlier_status(1000, dev, **_RULE) == expected


def test_a_fov_below_the_molecule_gate_is_not_available() -> None:
    assert low_outlier_status(_CUTS["n_gate"] - 1, -9.0, **_RULE) == "N/A"


def test_no_baseline_is_not_available() -> None:
    assert low_outlier_status(1000, None, **_RULE) == "N/A"


def _tx(n: list[int], pct_above: list[float]) -> TranscriptStats:
    fovs = [f"f{i}" for i in range(len(n))]
    fov = pd.DataFrame(
        {"n": n, "mean_qv": 30.0, "pct_above_qv20": pct_above, "pct_unassigned": 10.0},
        index=pd.Index(fovs, name="fov_name"),
    )
    return cast(TranscriptStats, SimpleNamespace(fov=fov))


def _density(tx: TranscriptStats) -> FovDensity:
    quality = fov_quality_status(tx=tx, **_RULE)
    return fov_density_status(quality=quality, tx=tx, **_RULE)


@pytest.mark.parametrize(
    ("n", "pct_above"),
    [
        ([1000], [80.0]),  # one FoV
        ([1000, 10, 10], [80.0, 50.0, 60.0]),  # one FoV above the molecule gate
    ],
)
def test_with_fewer_than_two_eligible_fovs_the_deviations_and_rollups_are_null(
    n: list[int], pct_above: list[float]
) -> None:
    density = _density(_tx(n, pct_above))
    rows = density.summary
    assert [r["dev_z"] for r in rows] == [None] * len(n)
    assert [r["molecule_dev_z"] for r in rows] == [None] * len(n)
    assert {r["status"] for r in rows} | {r["molecule_status"] for r in rows} == {"N/A"}
    assert (density.pct_fail, density.pct_warn, density.pct_dropout) == (None, None, None)
    assert (density.outlier_count, density.warn_count, density.dropout_count) == (None,) * 3


def test_equal_values_of_enough_fovs_deviate_by_zero_and_pass() -> None:
    density = _density(_tx([1000, 1000, 1000, 10], [80.0, 80.0, 80.0, 20.0]))
    rows = density.summary
    assert [r["dev_z"] for r in rows] == [0.0, 0.0, 0.0, None]
    assert [r["molecule_dev_z"] for r in rows] == [0.0, 0.0, 0.0, None]
    assert [r["status"] for r in rows] == ["PASS", "PASS", "PASS", "N/A"]
    assert [r["molecule_status"] for r in rows] == ["PASS", "PASS", "PASS", "N/A"]
    assert (density.pct_fail, density.pct_warn, density.pct_dropout) == (0.0, 0.0, 0.0)
