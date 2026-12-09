"""Tests of savier.imageqc.snr.transcripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from savier import feature_names
from savier.imageqc.snr import transcripts as snr_transcripts
from savier.thresholds import read_imageqc_thresholds


def _one_tile_frame() -> pd.DataFrame:
    """A single tile covering everything."""
    return pd.DataFrame({"roi_id": [0], "x1": [0.0], "x2": [100.0], "y1": [0.0], "y2": [100.0]})


def _count(names: list[str]) -> tuple[int, int, int]:
    df = _one_tile_frame()
    row_ix = pd.Series(np.arange(1, dtype=np.int32), index=df["roi_id"].values)
    counters = (
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
    )
    col = pd.Series(names)
    lattice = snr_transcripts.RoiLattice.build(df, 100, 100)
    assert lattice is not None
    snr_transcripts.accumulate_roi_tx_counts(
        lattice,
        row_ix,
        np.full(len(names), 50.0),
        np.full(len(names), 50.0),
        feature_names.neg_mask_for_column(col, feature_names.NEG_CONTROL_PREFIXES),
        counters,
        roi_id_is_arange=True,
        is_excluded=feature_names.excluded_mask_for_column(col),
    )
    real, neg, total = (int(c[0]) for c in counters)
    return real, neg, total


def _two_tiles() -> pd.DataFrame:
    """Tiles of 35 px at x 0 and 35: they cover x in [0, 70) of an 80 px wide image."""
    return pd.DataFrame(
        {"roi_id": [0, 1], "x1": [0, 35], "x2": [35, 70], "y1": [0, 0], "y2": [35, 35]}
    )


def test_the_lattice_gives_each_point_the_tile_of_its_cell() -> None:
    lattice = snr_transcripts.RoiLattice.build(_two_tiles(), 35, 35)
    assert lattice is not None
    got = lattice.assign(np.array([0.0, 34.9, 35.0, 69.9]), np.array([1.0, 1.0, 1.0, 1.0]))
    np.testing.assert_array_equal(got, [0, 0, 1, 1])


def test_a_point_past_the_last_tile_goes_to_the_edge_tile() -> None:
    lattice = snr_transcripts.RoiLattice.build(_two_tiles(), 35, 35)
    assert lattice is not None
    got = lattice.assign(np.array([75.0, -3.0]), np.array([40.0, -1.0]))
    np.testing.assert_array_equal(got, [1, 0])


def test_a_tile_table_that_is_not_a_lattice_raises(tmp_path: Path) -> None:
    grid = pd.DataFrame(
        {"roi_id": [0, 1], "x1": [0, 10], "x2": [35, 45], "y1": [0, 0], "y2": [35, 35]}
    )
    row_ix = pd.Series(np.arange(2, dtype=np.int32), index=grid["roi_id"].to_numpy())
    with pytest.raises(ValueError, match="not a lattice"):
        snr_transcripts.stream_roi_tx_counts(
            grid,
            row_ix,
            tmp_path / "unread.parquet",
            1.0,
            (35, 35),
            neg_prefixes=feature_names.NEG_CONTROL_PREFIXES,
            roi_id_is_arange=True,
        )


def test_unassigned_codewords_leave_all_three_counts() -> None:
    names = ["EPCAM"] * 5 + ["NegControlProbe_00042"] * 2 + ["UnassignedCodeword_0001"] * 3
    real, neg, total = _count(names)

    assert real == 5, "unassigned codewords are still being counted as real signal"
    assert neg == 2, "unassigned codewords must not join the negative controls"
    assert total == 7, "excluded features must leave the total too"
    assert real + neg == total, "real = total - neg identity broken"


def test_ratio_is_not_inflated_by_decoding_failures() -> None:
    clean = _count(["EPCAM"] * 20 + ["NegControlProbe_00042"] * 4)
    dirty = _count(
        ["EPCAM"] * 20 + ["NegControlProbe_00042"] * 4 + ["UnassignedCodeword_0001"] * 50
    )
    assert clean == dirty, (
        "50 failed barcode reads changed the counts, so they are still reaching "
        f"the ratio: {clean} vs {dirty}"
    )


def test_deprecated_codewords_still_count_as_real() -> None:
    real, neg, total = _count(["EPCAM"] * 3 + ["DeprecatedCodeword_0002"] * 2)
    assert (real, neg, total) == (5, 0, 5)


def test_all_transcripts_excluded_leaves_empty_counts() -> None:
    real, neg, total = _count(["UnassignedCodeword_0001"] * 10)
    assert (real, neg, total) == (0, 0, 0)


def test_roi_tx_counts_do_not_depend_on_the_worker_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(9)
    side, roi = 400, 40
    starts = np.arange(0, side, roi)
    yy, xx = np.meshgrid(starts, starts, indexing="ij")
    grid = pd.DataFrame(
        {
            "roi_id": np.arange(yy.size),
            "x1": xx.ravel(),
            "x2": xx.ravel() + roi,
            "y1": yy.ravel(),
            "y2": yy.ravel() + roi,
        }
    )
    row_ix = pd.Series(np.arange(len(grid), dtype=np.int32), index=grid["roi_id"].to_numpy())
    n = 30_000
    pd.DataFrame(
        {
            "feature_name": np.where(rng.random(n) < 0.1, "NegControlProbe_1", "Gene1"),
            "x_location": rng.uniform(0, side, n),
            "y_location": rng.uniform(0, side, n),
        }
    ).to_parquet(tmp_path / "tx.parquet", index=False)

    results = []
    monkeypatch.setattr(snr_transcripts, "ROI_TX_BATCH_ROWS", 1_000)  # many batches
    for workers in (1, 6):
        monkeypatch.setattr(snr_transcripts, "usable_cpus", lambda w=workers: w)
        (real, neg, total), used = snr_transcripts.stream_roi_tx_counts(
            grid,
            row_ix,
            tmp_path / "tx.parquet",
            1.0,
            (roi, roi),
            neg_prefixes=feature_names.NEG_CONTROL_PREFIXES,
            roi_id_is_arange=True,
        )
        results.append((real, neg, total, used))
    for one, many in zip(*results, strict=True):
        np.testing.assert_array_equal(one, many)


def test_a_failed_parquet_write_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({"snr_real_tx": [1], "snr_neg_tx": [0], "snr_total_tx": [1]})

    def _boom(self: pd.DataFrame, *args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _boom)
    with pytest.raises(OSError, match="disk full"):
        snr_transcripts.save_snr_roi_tx_table(df, tmp_path)
    assert not (tmp_path / "SNR_roi_tx.csv.gz").exists()


_ROI_TX = read_imageqc_thresholds().config["snr"]["roi_tx"]


@pytest.mark.parametrize(
    "ratio, neg, expected",
    [
        (_ROI_TX["ratio_warn"], _ROI_TX["neg_pct_warn"], "PASS"),
        (_ROI_TX["ratio_warn"] - 1e-6, 0.0, "WARN"),
        (_ROI_TX["ratio_fail"], 0.0, "WARN"),
        (_ROI_TX["ratio_fail"] - 1e-6, 0.0, "FAIL"),
        (1000.0, _ROI_TX["neg_pct_warn"] + 1e-6, "WARN"),
        (1000.0, _ROI_TX["neg_pct_fail"], "WARN"),
        (1000.0, _ROI_TX["neg_pct_fail"] + 1e-6, "FAIL"),
    ],
)
def test_transcript_snr_meets_its_cuts_inclusively(ratio: float, neg: float, expected: str) -> None:
    assert snr_transcripts.roi_tx_verdict(ratio, neg, _ROI_TX) == expected
