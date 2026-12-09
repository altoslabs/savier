"""Tests of savier.imageqc.snr.summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from savier.feature_names import NEG_CONTROL_PREFIXES
from savier.imageqc.snr import summary as snr_summary
from savier.thresholds import read_imageqc_thresholds


def test_no_component_reported_a_verdict_is_not_pass() -> None:
    parts = {
        "SNR_image_roi_quartile_db": {"status": "skipped", "reason": "missing column"},
        "SNR_image_otsu": {"status": "skipped", "reason": "no focus_maps"},
        "SNR_roi_tx": {"status": "skipped", "reason": "no transcripts file"},
    }
    out = snr_summary.aggregate_snr_verdict(parts)
    assert out["overall_snr_verdict"] == "NOT_COMPUTED"
    assert out["components_not_computed"] == sorted(parts)


def test_partial_skip_keeps_the_real_verdict_but_names_the_gaps() -> None:
    parts = {
        "SNR_image_otsu": {"status": "ok", "verdict": "WARN"},
        "SNR_roi_tx": {"status": "skipped", "reason": "no transcripts file"},
    }
    out = snr_summary.aggregate_snr_verdict(parts)
    assert out["overall_snr_verdict"] == "WARN"
    assert out["components_not_computed"] == ["SNR_roi_tx"]


def test_all_components_pass_reports_pass_with_no_gap_list() -> None:
    parts = {
        "SNR_image_otsu": {"status": "ok", "verdict": "PASS"},
        "SNR_roi_tx": {"status": "ok", "verdict": "PASS"},
    }
    out = snr_summary.aggregate_snr_verdict(parts)
    assert out["overall_snr_verdict"] == "PASS"
    assert "components_not_computed" not in out


def test_fail_still_wins_over_warn() -> None:
    parts = {
        "a": {"verdict": "WARN"},
        "b": {"verdict": "FAIL"},
        "c": {"status": "skipped"},
    }
    assert snr_summary.aggregate_snr_verdict(parts)["overall_snr_verdict"] == "FAIL"


@pytest.mark.parametrize(
    "neg_spatial, other, expected",
    [("FAIL", "WARN", "FAIL"), ("WARN", "PASS", "WARN"), ("PASS", "WARN", "WARN")],
)
def test_negative_control_spatial_part_counts_like_every_other_part(
    neg_spatial: str, other: str, expected: str
) -> None:
    parts = {
        snr_summary.SNR_CKEY_ROI_NEG_SPATIAL: {"status": "ok", "verdict": neg_spatial},
        "SNR_image_otsu": {"status": "ok", "verdict": other},
    }
    assert snr_summary.aggregate_snr_verdict(parts)["overall_snr_verdict"] == expected


def test_json_writer_never_emits_a_bare_nan_token(tmp_path: Path) -> None:
    summary = {
        "median_roi_tx_snr_ratio": float("nan"),
        "nested": {"also_bad": float("inf"), "fine": 1.5},
        "listed": [float("nan"), 2.0],
    }
    snr_summary.save_snr_json(summary, tmp_path)

    raw = (tmp_path / "snr_metrics.json").read_text()
    assert "NaN" not in raw
    assert "Infinity" not in raw
    # strict parsers must accept it
    parsed = json.loads(raw, parse_constant=_reject_constant)
    assert parsed["median_roi_tx_snr_ratio"] is None
    assert parsed["nested"]["also_bad"] is None
    assert parsed["nested"]["fine"] == 1.5
    assert parsed["listed"] == [None, 2.0]


def _reject_constant(name: str) -> None:
    raise AssertionError(f"non-standard JSON constant written: {name}")


def _grid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x1": [0, 35],
            "x2": [35, 70],
            "y1": [0, 0],
            "y2": [35, 35],
            "dapi_intensity": [1.0, 2.0],
            "overlaps_tissue": [True, True],  # roi.py writes it for every tile table
        }
    )


def _run(bundle: Path, outdir: Path, **kwargs: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    options = {
        "focus_maps": None,
        "roi_snr_db": None,
        "pixel_size_um": None,
        "full_outputs": True,
        "snr_include_moran": False,
        "roi_grid_stride": (35, 35),
        "snr_thresholds": read_imageqc_thresholds().config["snr"],
        "neg_prefixes": NEG_CONTROL_PREFIXES,
    }
    return snr_summary.run_snr_module(bundle, _grid(), outdir, **{**options, **kwargs})


def test_a_transcript_snr_error_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "transcripts.parquet").write_bytes(b"")

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("transcripts unreadable")

    monkeypatch.setattr(snr_summary, "compute_roi_snr", _boom)
    with pytest.raises(RuntimeError, match="transcripts unreadable"):
        _run(tmp_path, tmp_path / "out", pixel_size_um=0.2125)


def test_a_slide_snr_error_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "cell_feature_matrix.h5").write_bytes(b"")

    def _boom(path: Path) -> None:
        raise OSError("matrix unreadable")

    monkeypatch.setattr(snr_summary, "load_expression_matrix_h5", _boom)
    with pytest.raises(OSError, match="matrix unreadable"):
        _run(tmp_path, tmp_path / "out")


def test_a_failed_json_write_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        snr_summary.save_snr_json({"a": 1}, tmp_path / "absent")
