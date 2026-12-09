"""The tile grid of image QC: tile bounds, centres, tissue coverage and boundary flags."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from savier.imageqc.tissue import per_tile_coverage

__all__ = ["build_roi_grid", "compute_roi_grid"]


def compute_roi_grid(
    height: int,
    width: int,
    roi_size: int,
    stride: int | None = None,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """The ROI grid and its centre pixels: ``(x1, x2, y1, y2, cx, cy)``.

    Partial tiles at the right/bottom edge are kept when at least half a tile
    remains, and their centre is the midpoint of the *clipped* extent, not
    ``x1 + roi_size // 2``.
    """
    if stride is None:
        stride = roi_size
    yy, xx = np.meshgrid(np.arange(0, height, stride), np.arange(0, width, stride), indexing="ij")
    x1_all, y1_all = xx.ravel(), yy.ravel()
    x2_all = np.minimum(x1_all + roi_size, width)
    y2_all = np.minimum(y1_all + roi_size, height)

    valid = (x2_all - x1_all >= roi_size // 2) & (y2_all - y1_all >= roi_size // 2)
    x1_arr, x2_arr = x1_all[valid], x2_all[valid]
    y1_arr, y2_arr = y1_all[valid], y2_all[valid]
    if len(x1_arr) == 0:
        raise ValueError(
            f"No tiles generated. Image: {height}x{width}, roi_size={roi_size}, stride={stride}."
        )
    return (
        x1_arr,
        x2_arr,
        y1_arr,
        y2_arr,
        (x1_arr + x2_arr) // 2,
        (y1_arr + y2_arr) // 2,
    )


def build_roi_grid(
    image_shape: tuple[int, int],
    roi_size: int,
    stride: int,
    tissue_mask: NDArray[Any] | None,
    downsample_factor: int,
) -> dict[str, Any]:
    """Build the tile grid and compute tissue coverages.

    Returns a dict with keys: ``x1_arr``, ``x2_arr``, ``y1_arr``, ``y2_arr``,
    ``cx``, ``cy``, ``n_rois``, ``height``, ``width``, ``tissue_coverages``,
    ``is_boundary_roi``, ``roi_coords_arr``. Without a *tissue_mask*, every tile has
    coverage 1.

    Raises:
        ValueError: If *tissue_mask* does not have the shape of the image down-sampled
            by *downsample_factor*.
    """
    height, width = image_shape

    x1_arr, x2_arr, y1_arr, y2_arr, cx, cy = compute_roi_grid(height, width, roi_size, stride)
    n_rois = len(x1_arr)
    roi_coords_arr = np.stack([x1_arr, x2_arr, y1_arr, y2_arr], axis=1)

    if tissue_mask is not None:
        tissue_coverages = per_tile_coverage(
            tissue_mask,
            x1_arr,
            x2_arr,
            y1_arr,
            y2_arr,
            downsample_factor,
            image_shape=(height, width),
        )
    else:
        tissue_coverages = np.ones(n_rois, dtype=np.float64)

    half_win = roi_size // 2
    is_boundary_roi = (
        (cx < half_win) | (cy < half_win) | (cx >= width - half_win) | (cy >= height - half_win)
    )

    return {
        "x1_arr": x1_arr,
        "x2_arr": x2_arr,
        "y1_arr": y1_arr,
        "y2_arr": y2_arr,
        "cx": cx,
        "cy": cy,
        "n_rois": n_rois,
        "height": height,
        "width": width,
        "tissue_coverages": tissue_coverages,
        "is_boundary_roi": is_boundary_roi,
        "roi_coords_arr": roi_coords_arr,
    }
