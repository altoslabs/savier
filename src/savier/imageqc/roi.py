"""Per-ROI focus scores from the morphology images."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import RobustScaler

from savier.imageqc import backend
from savier.imageqc.focus import (
    check_window_fits,
    compute_ccfs_map,
    compute_laplacian_variance_map,
)
from savier.imageqc.grid import build_roi_grid
from savier.imageqc.morphology_io import (
    close_morphology,
    load_morphology_channels,
    open_morphology_lazy,
)
from savier.imageqc.tiling import (
    StreamedTileResults,
    stream_channels,
)

logger = logging.getLogger(__name__)


def downsample_maps_to_roi_dataframe(
    focus_maps: dict[str, NDArray[np.float32] | None],
    tissue_mask: NDArray[Any] | None,
    roi_size: int,
    stride: int | None = None,
    *,
    downsample_factor: int,
    image_shape: tuple[int, int] | None = None,
    presampled: dict[str, NDArray[np.float64]] | None = None,
) -> pd.DataFrame:
    """Down-sample pixel-level focus maps to per-tile scalars.

    When *presampled* is given, the centre-pixel sampling step is skipped and those
    per-ROI arrays are used instead. Keys are the map names
    (``dapi_focus_map``, ``boundary_mean_map``, ...); *focus_maps* may then be an
    empty dict.

    For each tile the focus score is obtained by sampling the **centre pixel**
    of the corresponding pixel-level map. Because ``uniform_filter`` at pixel
    ``(cy, cx)`` computes statistics over the surrounding ``window_size x
    window_size`` window, the centre pixel of a ``roi_size x roi_size`` tile
    yields the exact block-level statistic (for non-edge tiles). Edge tiles may
    differ slightly because ``uniform_filter`` uses ``mode='reflect'`` padding.

    Args:
        focus_maps: Pixel-level maps by name (``dapi_focus_map``, ``dapi_lap_var_map``,
            ...); every map that is sampled must be an array, not ``None``.
        tissue_mask: Labelled tissue mask at down-sampled resolution (e.g.
            level 3). Pass ``None`` to skip tissue filtering (all tiles get
            ``tissue_coverage=1.0``).
        roi_size: Side length of each square tile in pixels.
        stride: Grid spacing in pixels. Defaults to *roi_size* (non-
            overlapping grid).
        downsample_factor: Scale factor between full-resolution coordinates
            and *tissue_mask* coordinates.
        image_shape: ``(height, width)`` of the full-resolution image. If
            ``None`` the shape is taken from ``focus_maps["dapi_focus_map"]``;
            required with *presampled*.

    Raises:
        ValueError: If a DAPI plane (focus, mean or LoG variance), or the mean
            plane of a channel with a focus plane, is missing from *focus_maps*
            (or *presampled*), if *presampled* is given without *image_shape*,
            or if the tile grid is empty.
    """
    # With presampled arrays there are no planes to inspect, so channel presence comes
    # from the same dict the samples do.
    source: Mapping[str, Any] = presampled if presampled is not None else focus_maps
    which = "presampled" if presampled is not None else "focus_maps"

    def _plane(name: str) -> Any:
        value = source.get(name)
        if value is None:
            raise ValueError(f"{which} must contain {name!r}.")
        return value

    _plane("dapi_focus_map")
    has_boundary = source.get("boundary_focus_map") is not None
    has_intrna = source.get("intrna_focus_map") is not None

    if image_shape is not None:
        height, width = image_shape
    else:
        dapi_focus_map = focus_maps.get("dapi_focus_map")
        if dapi_focus_map is None:
            raise ValueError("image_shape is required when passing presampled arrays.")
        height, width = dapi_focus_map.shape
    grid = build_roi_grid(
        (int(height), int(width)),
        roi_size,
        roi_size if stride is None else stride,
        tissue_mask,
        downsample_factor,
    )
    cy, cx = grid["cy"], grid["cx"]

    def _sample(name: str) -> NDArray[np.float64]:
        value = _plane(name)
        if presampled is not None:
            return np.asarray(value, dtype=np.float64)
        sampled: NDArray[np.float64] = value[cy, cx].astype(np.float64)
        return sampled

    return _roi_table(
        grid,
        dapi_focus=_sample("dapi_focus_map"),
        dapi_intensity=_sample("dapi_mean_map"),
        dapi_lap_var=_sample("dapi_lap_var_map"),
        boundary_focus=_sample("boundary_focus_map") if has_boundary else None,
        boundary_intensity=_sample("boundary_mean_map") if has_boundary else None,
        intrna_focus=_sample("intrna_focus_map") if has_intrna else None,
        intrna_intensity=_sample("intrna_mean_map") if has_intrna else None,
    )


def _robust_scaled(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """*values* centred on the median and scaled by the IQR (``RobustScaler``)."""
    scaled: NDArray[np.float64] = RobustScaler().fit_transform(values.reshape(-1, 1)).flatten()
    return scaled


def _roi_table(
    grid: dict[str, Any],
    *,
    dapi_focus: NDArray[np.float64],
    dapi_intensity: NDArray[np.float64],
    dapi_lap_var: NDArray[np.float64],
    boundary_focus: NDArray[np.float64] | None,
    boundary_intensity: NDArray[np.float64] | None,
    intrna_focus: NDArray[np.float64] | None,
    intrna_intensity: NDArray[np.float64] | None,
) -> pd.DataFrame:
    """The per-tile table of a :func:`~savier.imageqc.grid.build_roi_grid` grid.

    A channel whose focus scores are None gets NaN columns.
    """
    dapi_norm = _robust_scaled(dapi_focus)
    coords = grid["roi_coords_arr"]
    coverage = grid["tissue_coverages"]

    def _channel(values: NDArray[np.float64] | None, present: bool) -> Any:
        return values if present else np.nan

    has_boundary = boundary_focus is not None
    has_intrna = intrna_focus is not None
    return pd.DataFrame(
        {
            "roi_id": np.arange(grid["n_rois"]),
            "x1": coords[:, 0],
            "x2": coords[:, 1],
            "y1": coords[:, 2],
            "y2": coords[:, 3],
            "focus_score": dapi_focus,
            "focus_score_norm": dapi_norm,
            "dapi_focus_score": dapi_focus,
            "dapi_focus_score_norm": dapi_norm,
            "dapi_lap_var": dapi_lap_var,
            "dapi_intensity": dapi_intensity,
            "raw_intensity": dapi_intensity.copy(),
            "boundary_focus_score": _channel(boundary_focus, has_boundary),
            "boundary_focus_score_norm": (
                _robust_scaled(boundary_focus) if boundary_focus is not None else np.nan
            ),
            "boundary_intensity": _channel(boundary_intensity, has_boundary),
            "intrna_focus_score": _channel(intrna_focus, has_intrna),
            "intrna_focus_score_norm": (
                _robust_scaled(intrna_focus) if intrna_focus is not None else np.nan
            ),
            "intrna_intensity": _channel(intrna_intensity, has_intrna),
            "tissue_coverage": coverage,
            "overlaps_tissue": coverage > 0.0,
            "is_boundary_roi": grid["is_boundary_roi"],
        }
    )


def calculate_roi_focusscore(
    xoa_morphology_files: Sequence[Path | str],
    roi_size: int,
    tissue_mask: NDArray[Any],
    gpu_ids: list[int],
    *,
    cell_masks_path: Path | None,
    lap_sigma: float,
    downsample_factor: int,
    heatmap_factor: int,
) -> tuple[
    pd.DataFrame,
    dict[str, Any] | None,
    StreamedTileResults | None,
    NDArray[np.float64] | None,
]:
    """Per-tile focus scores on a regular grid of ``roi_size`` tiles.

    The CPU path computes whole-image per-pixel focus maps and samples the centre pixel
    of each tile. The GPU path folds each tile of a multi-GPU tiled pass into small
    reductions and never builds a full-resolution plane.

    Args:
        xoa_morphology_files: Morphology TIFF paths, DAPI first.
        roi_size: Side length of a tile, and the grid stride, in pixels.
        tissue_mask: Labelled tissue mask at 1/*downsample_factor* resolution.
        gpu_ids: CUDA devices for the tiled GPU path; empty for the CPU path.
        cell_masks_path: ``cells.zarr.zip`` whose masks the streamed GPU path
            reduces per cell, or None.
        lap_sigma: Gaussian sigma of the Laplacian-of-Gaussian pre-smoothing.
        downsample_factor: Scale factor between full-resolution coordinates and
            *tissue_mask*.
        heatmap_factor: Block size of the streamed DAPI focus heatmap.

    Returns:
        ``(df_grid_roi, focus_maps, streamed, roi_snr_db)``. Exactly one of
        ``focus_maps`` and ``streamed`` is not None: ``focus_maps`` on the CPU path,
        a :class:`StreamedTileResults` on the GPU path. ``roi_snr_db`` is the per-ROI
        Otsu SNR in dB that the GPU path computes on the device; None on the CPU path.
        ``df_grid_roi`` has the columns:
        - roi_id: Unique identifier
        - x1, x2, y1, y2: Tile boundaries (full resolution)
        - focus_score: Raw DAPI focus score (std^2 / mean)
        - focus_score_norm: Normalized DAPI focus score
        - dapi_focus_score, dapi_focus_score_norm: DAPI focus scores
        - dapi_lap_var: Laplacian variance (DAPI) per tile
        - boundary_focus_score, boundary_focus_score_norm: Boundary (if avail)
        - intrna_focus_score, intrna_focus_score_norm: IntRNA (if available)
        - dapi_intensity, boundary_intensity, intrna_intensity: Mean per tile
        - raw_intensity: Mean DAPI intensity per tile
        - tissue_coverage: Fraction of tile that is tissue (0.0-1.0)
        - overlaps_tissue: Boolean, tile overlaps any tissue (>0 coverage)
    """
    stride = roi_size

    # The GPU path opens lazy TIFF wrappers (no full-res pixels in host RAM) and
    # computes in memory-bounded tiles; the CPU path eager-loads numpy arrays.
    if gpu_ids:
        lazy_channels, img_shape = open_morphology_lazy(xoa_morphology_files)
        try:
            check_window_fits(img_shape, roi_size)
            has_boundary = lazy_channels[1] is not None
            has_intrna = lazy_channels[2] is not None
            n_channels = 1 + int(has_boundary) + int(has_intrna)

            logger.info(
                f"  Found {n_channels} channel(s); computing per-pixel focus maps "
                f"(window={roi_size}, gpu_ids={gpu_ids}, tiled)..."
            )
            logger.info(f"  Image shape: {img_shape[0]}x{img_shape[1]}, {n_channels} channel(s)")

            t_gpu = time.perf_counter()
            gpu_mem = backend.cp.cuda.Device(gpu_ids[0]).mem_info[1]  # total VRAM per device
            logger.info(f"  GPU VRAM: {gpu_mem / 1024**3:.1f} GB per device")

            streamed = stream_channels(
                lazy_channels,
                img_shape,
                roi_size,
                stride,
                gpu_ids,
                lap_sigma=lap_sigma,
                gpu_mem_bytes=gpu_mem,
                cell_masks_path=cell_masks_path,
                heatmap_factor=heatmap_factor,
            )
            logger.info(
                f"  [TIMING] GPU compute (streamed, {n_channels} ch): "
                f"{time.perf_counter() - t_gpu:.1f}s"
            )
            df_grid_roi = downsample_maps_to_roi_dataframe(
                {},
                tissue_mask=tissue_mask,
                roi_size=roi_size,
                stride=stride,
                downsample_factor=downsample_factor,
                image_shape=img_shape,
                presampled=streamed.presampled,
            )
            return df_grid_roi, None, streamed, streamed.roi_snr_db
        finally:
            close_morphology(lazy_channels)

    # CPU path: incremental per-channel compute→downsample→free.
    dapi_image, boundary_image, intrna_image = load_morphology_channels(
        xoa_morphology_files, level=0
    )
    logger.info(f"  Computing per-pixel focus maps (window={roi_size}, gpu=False)...")

    image_shape = (int(dapi_image.shape[0]), int(dapi_image.shape[1]))
    grid = build_roi_grid(image_shape, roi_size, stride, tissue_mask, downsample_factor)
    cx, cy = grid["cx"], grid["cy"]
    n_rois = grid["n_rois"]
    logger.info(f"  Tile grid: {n_rois:,} tiles")

    dapi_focus_map, dapi_mean_map = compute_ccfs_map(dapi_image, window_size=roi_size)
    dapi_lap_var_map = compute_laplacian_variance_map(
        dapi_image,
        window_size=roi_size,
        lap_sigma=lap_sigma,
    )
    del dapi_image
    dapi_focus_scores = dapi_focus_map[cy, cx].astype(np.float64)
    dapi_intensities = dapi_mean_map[cy, cx].astype(np.float64)
    dapi_lap_vars = dapi_lap_var_map[cy, cx].astype(np.float64)
    del dapi_lap_var_map
    logger.info("  DAPI maps computed and sampled.")

    boundary_focus_scores = None
    boundary_intensities = None
    boundary_mean_map = None
    if boundary_image is not None:
        b_focus, boundary_mean_map = compute_ccfs_map(boundary_image, window_size=roi_size)
        del boundary_image
        boundary_focus_scores = b_focus[cy, cx].astype(np.float64)
        boundary_intensities = boundary_mean_map[cy, cx].astype(np.float64)
        del b_focus  # boundary_mean_map kept for CCFS
        logger.info("  Boundary maps computed and sampled.")
    else:
        del boundary_image

    intrna_focus_scores = None
    intrna_intensities = None
    intrna_mean_map = None
    if intrna_image is not None:
        i_focus, intrna_mean_map = compute_ccfs_map(intrna_image, window_size=roi_size)
        del intrna_image
        intrna_focus_scores = i_focus[cy, cx].astype(np.float64)
        intrna_intensities = intrna_mean_map[cy, cx].astype(np.float64)
        del i_focus  # intrna_mean_map kept for CCFS
        logger.info("  IntRNA maps computed and sampled.")
    else:
        del intrna_image

    logger.info("  Per-pixel focus maps computed (incremental CPU path).")

    df_grid_roi = _roi_table(
        grid,
        dapi_focus=dapi_focus_scores,
        dapi_intensity=dapi_intensities,
        dapi_lap_var=dapi_lap_vars,
        boundary_focus=boundary_focus_scores,
        boundary_intensity=boundary_intensities,
        intrna_focus=intrna_focus_scores,
        intrna_intensity=intrna_intensities,
    )

    focus_maps = {
        "dapi_focus_map": dapi_focus_map,
        "dapi_mean_map": dapi_mean_map,
        "dapi_lap_var_map": None,  # already freed
        "boundary_focus_map": None,  # already freed
        "boundary_mean_map": boundary_mean_map,
        "intrna_focus_map": None,  # already freed
        "intrna_mean_map": intrna_mean_map,
    }
    return df_grid_roi, focus_maps, None, None
