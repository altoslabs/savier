"""Tests of savier.imageqc.snr.image."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import uniform_filter
from skimage.filters import threshold_otsu

from savier.imageqc.snr import image as snr_image
from savier.imageqc.snr import summary as snr_summary
from savier.thresholds import read_imageqc_thresholds

_THRESH = {"image_snr_db": {"warn": 15.0, "fail": 10.0}}


def _tiled_frame(n: int, tissue_flags: list[bool], stride: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x1": [i * stride for i in range(n)],
            "x2": [(i + 1) * stride for i in range(n)],
            "y1": [0] * n,
            "y2": [stride] * n,
            "overlaps_tissue": tissue_flags,
            "tissue_coverage": [1.0 if t else 0.0 for t in tissue_flags],
        }
    )


def test_median_ignores_non_tissue_tiles() -> None:
    tissue = [True, True, True]
    background = [False] * 12
    df = _tiled_frame(15, tissue + background)
    per_tile = [5.0, 5.0, 5.0] + [40.0] * 12

    out = snr_image.compute_image_snr_from_pixel_maps(
        None,  # focus_maps unused: precomputed_db supplies the per-tile dB
        df,
        snr_thresholds=_THRESH,
        precomputed_db=per_tile,
    )

    assert out["status"] == "ok"
    assert out["scope"] == "tissue_tiles"
    assert out["snr_db_median"] == 5.0
    assert out["verdict"] == "FAIL"
    assert out["n_rois_computed"] == 3
    assert out["n_rois_all_tiles"] == 15


def test_per_tile_column_stays_unfiltered_for_the_concordance_figure() -> None:
    df = _tiled_frame(4, [True, False, True, False])
    per_tile = [20.0, 30.0, 22.0, 31.0]

    snr_image.compute_image_snr_from_pixel_maps(
        None,  # focus_maps unused: precomputed_db supplies the per-tile dB
        df,
        snr_thresholds=_THRESH,
        precomputed_db=per_tile,
    )

    written = df["snr_image_otsu_db"].to_numpy()
    assert not np.isnan(written).any(), "background tiles lost their per-tile dB"
    np.testing.assert_allclose(written, per_tile)


def test_declines_rather_than_grading_a_slide_with_no_tissue() -> None:
    df = _tiled_frame(4, [False] * 4)
    out = snr_image.compute_image_snr_from_pixel_maps(
        None,  # focus_maps unused: precomputed_db supplies the per-tile dB
        df,
        snr_thresholds=_THRESH,
        precomputed_db=[40.0] * 4,
    )
    assert out["status"] == "skipped"
    assert out["reason"] == "no_valid_tissue_roi_tiles"
    assert "verdict" not in out, "a verdict here would be graded on background"
    # the aggregate must not call it PASS
    assert (
        snr_summary.aggregate_snr_verdict({"SNR_image_otsu": out})["overall_snr_verdict"]
        == "NOT_COMPUTED"
    )


def test_the_two_siblings_agree_on_which_population_they_measure() -> None:
    tissue = [True] * 10
    background = [False] * 10
    df = _tiled_frame(20, tissue + background)
    per_tile = [18.0] * 10 + [45.0] * 10

    out = snr_image.compute_image_snr_from_pixel_maps(
        None,  # focus_maps unused: precomputed_db supplies the per-tile dB
        df.copy(),
        snr_thresholds=_THRESH,
        precomputed_db=per_tile,
    )
    assert out["snr_db_median"] == 18.0
    assert out["n_rois_computed"] == 10


def _two_tiles(**columns: list[Any]) -> pd.DataFrame:
    return pd.DataFrame({"x1": [0, 8], "x2": [8, 16], "y1": [0, 0], "y2": [8, 8], **columns})


def test_every_tissue_tile_is_graded() -> None:
    out = snr_image.compute_image_snr_from_pixel_maps(
        None,  # focus_maps unused: precomputed_db supplies the per-tile dB
        _two_tiles(overlaps_tissue=[True, True]),
        snr_thresholds=_THRESH,
        precomputed_db=[20.0, 22.0],
    )
    assert out["status"] == "ok"
    assert out["n_rois_computed"] == 2


def test_a_tile_table_without_overlaps_tissue_raises() -> None:
    # roi.py writes overlaps_tissue for every tile table; without it the table is broken.
    with pytest.raises(KeyError, match="overlaps_tissue"):
        snr_image.compute_image_snr_from_pixel_maps(
            None, _two_tiles(), snr_thresholds=_THRESH, precomputed_db=[20.0, 22.0]
        )


_CUTS = read_imageqc_thresholds().config["snr"]["image_snr_db"]


@pytest.mark.parametrize(
    "snr_db, expected",
    [
        (_CUTS["warn"], "PASS"),
        (_CUTS["warn"] - 1e-6, "WARN"),
        (_CUTS["fail"], "WARN"),
        (_CUTS["fail"] - 1e-6, "FAIL"),
    ],
)
def test_image_snr_meets_its_cut_inclusively(snr_db: float, expected: str) -> None:
    assert snr_image.image_snr_verdict(snr_db, _CUTS) == expected


@pytest.mark.parametrize("n_values", [3, 5])
def test_a_precomputed_db_of_the_wrong_length_raises(n_values: int) -> None:
    df = _tiled_frame(4, [True] * 4)
    with pytest.raises(ValueError, match="precomputed_db has shape"):
        snr_image.compute_image_snr_from_pixel_maps(
            None,
            df,
            snr_thresholds=_THRESH,
            precomputed_db=[20.0] * n_values,
        )


def _otsu_snr_db_reference(tile: np.ndarray) -> float:
    """The Otsu SNR of one window from skimage and numpy, for comparison only."""
    tile = np.asarray(tile, dtype=np.float64)
    if tile.size < 4:
        return float("nan")
    threshold = float(threshold_otsu(tile))
    foreground = tile[tile >= threshold]
    background = tile[tile < threshold]
    if foreground.size < 2 or background.size < 2:
        return float("nan")
    std_bg = float(np.std(background, ddof=1))
    if std_bg < snr_image.SNR_EPS:
        return float("nan")
    return 20.0 * math.log10(max(float(np.mean(foreground)) / std_bg, snr_image.SNR_EPS))


#: Largest difference, in units in the last place, between the batch Otsu SNR and
#: the skimage reference. The two reduce the sums in a different order.
OTSU_SNR_ULP = 4


def _assert_matches_reference(batch: np.ndarray, tiles: list[np.ndarray]) -> None:
    reference = np.array([_otsu_snr_db_reference(tile) for tile in tiles])
    np.testing.assert_array_equal(np.isnan(batch), np.isnan(reference))
    finite = ~np.isnan(reference)
    ulps = np.abs(batch[finite] - reference[finite]) / np.spacing(np.abs(reference[finite]))
    assert ulps.max(initial=0.0) <= OTSU_SNR_ULP, f"{ulps.max()} ULP"


def _smooth_image(size: int = 160) -> np.ndarray:
    rng = np.random.default_rng(1)
    image = rng.integers(80, 6000, size=(size, size)).astype(np.float32)
    image[40:110, 20:130] += 8000.0
    return uniform_filter(image, 35).astype(np.float32)


@pytest.mark.parametrize("bright_square", [False, True])
def test_the_batch_otsu_snr_equals_the_skimage_reference_on_full_windows(
    bright_square: bool,
) -> None:
    rng = np.random.default_rng(0)
    tiles = rng.integers(80, 6000, size=(256, 35, 35)).astype(np.float32)
    if bright_square:
        tiles[:, 10:25, 10:25] += rng.integers(1000, 20000, size=(256, 1, 1)).astype(np.float32)
    tiles[0] = 500.0  # a constant window: NaN in both
    batch = snr_image.roi_snr_db_batch(tiles, xp=np)
    assert np.isnan(batch[0])
    _assert_matches_reference(batch, list(tiles))


@pytest.mark.parametrize("shape", [(35, 1), (35, 7), (1, 35), (12, 35), (2, 2), (5, 17), (1, 4)])
def test_the_batch_otsu_snr_equals_the_skimage_reference_on_clipped_windows(
    shape: tuple[int, int],
) -> None:
    image = _smooth_image()
    h, w = shape
    tiles = [image[y : y + h, x : x + w] for y, x in ((0, 0), (50, 30), (120, 100), (77, 3))]
    _assert_matches_reference(snr_image.roi_snr_db_batch(np.stack(tiles)), tiles)


def test_one_window_gives_one_value() -> None:
    tile = _smooth_image()[30:65, 10:45]
    batch = snr_image.roi_snr_db_batch(tile[None])
    assert batch.shape == (1,)
    _assert_matches_reference(batch, [tile])


@pytest.mark.parametrize(
    ("tile", "reason"),
    [
        (np.arange(3, dtype=np.float32).reshape(1, 3), "fewer than 4 pixels"),
        (np.full((6, 6), 500.0, dtype=np.float32), "constant"),
        (np.array([[1.0] * 15 + [100.0]], dtype=np.float32), "one foreground pixel"),
        (np.array([[0.0] + [100.0] * 15], dtype=np.float32), "one background pixel"),
        (np.array([[5.0] * 8 + [100.0, 101.0] * 4], dtype=np.float32), "constant background"),
    ],
)
def test_a_window_without_an_snr_gives_nan(tile: np.ndarray, reason: str) -> None:
    assert np.isnan(snr_image.roi_snr_db_batch(tile[None])[0]), reason
    assert np.isnan(_otsu_snr_db_reference(tile)), reason


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_window_with_a_non_finite_pixel_raises(bad: float) -> None:
    tiles = np.arange(72, dtype=np.float32).reshape(2, 6, 6)
    tiles[1, 0, 0] = bad
    with pytest.raises(ValueError, match="not finite"):
        snr_image.roi_snr_db_batch(tiles)


def test_windows_of_different_shapes_equal_the_batch_of_each_window() -> None:
    image = _smooth_image()
    y0 = np.array([0, 125, 40, 0, 125, 70])
    x0 = np.array([0, 0, 125, 125, 125, 70])
    y1 = np.minimum(y0 + 35, image.shape[0])
    x1 = np.minimum(x0 + 35, image.shape[1])
    windows = snr_image.roi_snr_db_windows(image, y0, y1, x0, x1)
    single = [
        snr_image.roi_snr_db_batch(image[a:b, c:d][None])[0]
        for a, b, c, d in zip(y0, y1, x0, x1, strict=True)
    ]
    np.testing.assert_array_equal(windows, single)


def test_the_chunk_size_does_not_change_the_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    image = _smooth_image()
    y0, x0 = (a.ravel() for a in np.meshgrid(np.arange(0, 125, 5), np.arange(0, 125, 5)))
    whole = snr_image.roi_snr_db_windows(image, y0, y0 + 35, x0, x0 + 35)
    monkeypatch.setattr(snr_image, "OTSU_ROI_CHUNK", 7)
    chunked = snr_image.roi_snr_db_windows(image, y0, y0 + 35, x0, x0 + 35)
    np.testing.assert_array_equal(whole, chunked)


def test_a_window_with_a_constant_background_is_nan_and_warns_nothing() -> None:
    import warnings

    window = np.zeros((1, 8, 8))
    window[0, :4] = 10.0  # foreground 10, background 0 with standard deviation 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        db = snr_image.roi_snr_db_batch(window)
    assert np.isnan(db[0])
