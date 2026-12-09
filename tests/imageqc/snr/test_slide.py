"""Tests of savier.imageqc.snr.slide."""

from __future__ import annotations

import pytest

from savier.imageqc.snr import slide
from savier.thresholds import read_imageqc_thresholds

_SNR = read_imageqc_thresholds().config["snr"]
_PLUMMER = _SNR["slide_plummer"]
_SPATIALQM = _SNR["slide_spatialqm"]


@pytest.mark.parametrize(
    "snr, expected",
    [
        (_PLUMMER["pass_min"], "PASS"),
        (_PLUMMER["pass_min"] - 1e-6, "WARN"),
        (_PLUMMER["fail_below"], "WARN"),
        (_PLUMMER["fail_below"] - 1e-6, "FAIL"),
    ],
)
def test_plummer_meets_its_cuts_inclusively(snr: float, expected: str) -> None:
    assert slide.pooled_ratio_verdict(snr, _PLUMMER["pass_min"], _PLUMMER["fail_below"]) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (_SPATIALQM["warn"], "PASS"),
        (_SPATIALQM["warn"] - 1e-6, "WARN"),
        (_SPATIALQM["fail"], "WARN"),
        (_SPATIALQM["fail"] - 1e-6, "FAIL"),
    ],
)
def test_spatialqm_meets_its_cuts_inclusively(value: float, expected: str) -> None:
    assert slide.spatialqm_verdict(value, _SPATIALQM["warn"], _SPATIALQM["fail"]) == expected
