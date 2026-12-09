"""Tests of savier.imageqc.grid."""

from __future__ import annotations

import numpy as np
import pytest

from savier.imageqc import grid

ROI = 35
F = 8


def _integral_coverage(
    mask: np.ndarray, x1: np.ndarray, x2: np.ndarray, y1: np.ndarray, y2: np.ndarray, f: int
) -> np.ndarray:
    """The float64 summed-area coverage; the oracle for bit identity."""
    binary = (mask > 0).astype(np.float64)
    h, w = binary.shape
    x1d, x2d = np.clip(x1 // f, 0, w), np.clip((x2 - 1) // f + 1, 0, w)
    y1d, y2d = np.clip(y1 // f, 0, h), np.clip((y2 - 1) // f + 1, 0, h)
    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(binary, axis=0), axis=1)
    sums = ii[y2d, x2d] - ii[y1d, x2d] - ii[y2d, x1d] + ii[y1d, x1d]
    area = ((x2d - x1d) * (y2d - y1d)).astype(np.float64)
    area[area == 0] = 1.0
    return sums / area


@pytest.mark.parametrize("rounding", [np.floor, np.ceil])
@pytest.mark.parametrize(("height", "width"), [(355, 290), (20955, 2823), (64, 64)])
def test_the_tissue_coverage_is_bit_identical_to_the_integral_image(
    height: int, width: int, rounding: np.ufunc
) -> None:
    rng = np.random.default_rng(height + width)
    shape = (int(rounding(height / F)), int(rounding(width / F)))
    mask = (rng.random(shape) < 0.6).astype(np.uint8) * 3
    out = grid.build_roi_grid((height, width), ROI, ROI, mask, F)
    expected = _integral_coverage(
        mask, out["x1_arr"], out["x2_arr"], out["y1_arr"], out["y2_arr"], F
    )
    assert out["tissue_coverages"].dtype == np.float64
    assert np.array_equal(out["tissue_coverages"], expected)


@pytest.mark.parametrize("shape", [(44, 35), (45, 38), (46, 37), (45,)])
def test_a_tissue_mask_of_the_wrong_shape_raises(shape: tuple[int, ...]) -> None:
    # 355 x 290 down-sampled by 8 is 44 or 45 rows and 36 or 37 columns.
    with pytest.raises(ValueError, match="tissue mask has shape"):
        grid.build_roi_grid((355, 290), ROI, ROI, np.ones(shape, dtype=np.uint8), F)


def test_without_a_mask_every_tile_is_tissue() -> None:
    out = grid.build_roi_grid((100, 70), ROI, ROI, None, F)
    assert out["n_rois"] == 6
    assert np.all(out["tissue_coverages"] == 1.0)


def test_an_edge_strip_is_a_tile_when_it_has_half_a_tile() -> None:
    # roi_size // 2 is 17: a 16 px strip is dropped, a 17 px strip is a tile.
    x1, x2, *_ = grid.compute_roi_grid(35, 51, ROI)
    assert (list(x1), list(x2)) == ([0], [35])
    x1, x2, _y1, _y2, cx, _cy = grid.compute_roi_grid(35, 52, ROI)
    assert (list(x1), list(x2), list(cx)) == ([0, 35], [35, 52], [17, 43])


def test_a_tile_whose_centre_is_within_half_a_tile_of_the_edge_is_a_boundary_tile() -> None:
    # Centres 17 and 43 on each axis; 43 >= 52 - 17, so only (17, 17) is inner.
    out = grid.build_roi_grid((52, 52), ROI, ROI, None, F)
    inner = ~out["is_boundary_roi"]
    assert list(zip(out["cx"][inner], out["cy"][inner], strict=True)) == [(17, 17)]


def test_no_tile_raises() -> None:
    with pytest.raises(ValueError, match="No tiles generated"):
        grid.compute_roi_grid(10, 10, ROI)
