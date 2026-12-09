"""The tile QC metrics of ``roi_qc_metrics.json``: counts, statistics, GMM blur shares,
morphology and Laplacian sharpness of the tile table. Pure functions; outputs.py writes them."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import ndimage

from savier.imageqc.geometry import (
    DAPI_LOW_INTENSITY_FLOOR,
    EDGE_DISTANCE_THRESHOLD_PX_DS,
    HOLE_DISTANCE_THRESHOLD_PX_DS,
    MASK_DOWNSAMPLE,
    UNIFORM_CV,
)
from savier.imageqc.intensity import compute_whole_grid_stain_percentiles
from savier.imageqc.tissue import per_tile_coverage
from savier.stats import ratio_percent

#: A spread at or below this is zero, and this is added to a mean or variance to keep a
#: division finite.
_TINY = 1e-12
_FOUR_NEIGHBOURS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def roi_qc_metrics(
    df_grid_roi: pd.DataFrame,
    intensity_stats: dict[str, Any],
    roi_size: int,
    snr_summary: dict[str, Any] | None = None,
    distance_map: NDArray[Any] | None = None,
    distance_map2: NDArray[Any] | None = None,
    multistain_whole_sample: NDArray[Any] | None = None,
    multistain_distance_map: NDArray[Any] | None = None,
    multistain_distance_map2: NDArray[Any] | None = None,
    edge_distance_threshold: float = EDGE_DISTANCE_THRESHOLD_PX_DS,
    hole_distance_threshold: float = HOLE_DISTANCE_THRESHOLD_PX_DS,
    segmentation_software: str | None = None,
    xoa_version: str | None = None,
    *,
    image_shape: tuple[int, int],
    min_tissue_coverage_for_qc: float,
    lap_sigma: float,
) -> dict[str, Any]:
    """
    The tile QC metrics of ``roi_qc_metrics.json``.

    Parameters
    ----------
    df_grid_roi : pandas.DataFrame
        Tile table with focus, blur and intensity columns
    intensity_stats : dict
        Result of :func:`savier.imageqc.intensity.assess_raw_intensity_quality`
    roi_size : int
        Tile edge in pixels, stored as ``roi_size_pixels``
    snr_summary : dict or None
        If provided, stored under ``snr`` (from :mod:`savier.imageqc.snr`).
    distance_map, distance_map2 : numpy.ndarray or None
        Down-sampled signed distance to the tissue edge and to the nearest hole
    multistain_whole_sample : numpy.ndarray or None
        Tissue mask of all available stains; used for the tissue extent metrics
    multistain_distance_map, multistain_distance_map2 : numpy.ndarray or None
        Distance maps of the all-stain mask; used before *distance_map* and *distance_map2*
    edge_distance_threshold, hole_distance_threshold : float
        Signed distance, in down-sampled pixels, inside which tissue counts as edge zone
        or hole area
    xoa_version : str or None
        Xenium Onboard Analysis version of the bundle, stored as ``xoa_version``
    segmentation_software : str or None
        Human-readable label for the segmentation software that produced the
        bundle this report describes (e.g. ``"Xenium Onboard Analysis v4.0.1"``).
    image_shape : tuple of int
        Full-resolution height and width of the morphology image; the all-stain mask
        must be this shape down-sampled by ``MASK_DOWNSAMPLE``
    min_tissue_coverage_for_qc : float
        Minimum 'tissue_coverage' of a tile in the tissue QC metrics.
    lap_sigma : float
        Laplacian-of-Gaussian sigma, stored in the metrics.
    """
    # The tissue EXTENT metrics (coverage, mask status, edge and hole) use the all-stain
    # mask when there is one; the DAPI QUALITY metrics (focus, blur, usable tissue,
    # cluster zone) use the DAPI tissue_coverage column. roi.py writes the tile bounds,
    # tissue_coverage, dapi_lap_var and is_boundary_roi, and classify_tile_blur the 1D
    # class and is_low_intensity, for every tile table; only the 2D class can be missing.
    use_multistain = multistain_whole_sample is not None
    ext_cov = _extent_coverage(df_grid_roi, multistain_whole_sample, image_shape)

    roi_metrics = _tile_summary(
        df_grid_roi,
        ext_cov,
        intensity_stats,
        roi_size=roi_size,
        xoa_version=xoa_version,
        segmentation_software=segmentation_software,
        min_tissue_coverage_for_qc=min_tissue_coverage_for_qc,
    )
    roi_metrics["stain_percentiles_whole_grid"] = compute_whole_grid_stain_percentiles(df_grid_roi)
    roi_metrics["blur_gmm_1d"] = gmm_blur_summary(
        df_grid_roi, "is_blurred_gmm", "blur_prob_gmm", min_tissue_coverage_for_qc
    )
    if "is_blurred_gmm_2d" in df_grid_roi.columns:
        roi_metrics["blur_gmm_2d"] = gmm_blur_summary(
            df_grid_roi, "is_blurred_gmm_2d", "blur_prob_gmm_2d", min_tissue_coverage_for_qc
        )
        roi_metrics["gmm_comparison"] = _gmm_comparison(df_grid_roi)
    if snr_summary is not None:
        roi_metrics["snr"] = snr_summary
    if distance_map is not None and distance_map2 is not None:
        edge_map = (
            multistain_distance_map
            if use_multistain and multistain_distance_map is not None
            else distance_map
        )
        hole_map = (
            multistain_distance_map2
            if use_multistain and multistain_distance_map2 is not None
            else distance_map2
        )
        roi_metrics["morphology"] = _morphology_summary(
            df_grid_roi,
            ext_cov,
            edge_map,
            hole_map,
            edge_distance_threshold=edge_distance_threshold,
            hole_distance_threshold=hole_distance_threshold,
            min_tissue_coverage_for_qc=min_tissue_coverage_for_qc,
        )
    sharpness = _laplacian_sharpness(df_grid_roi, min_tissue_coverage_for_qc, lap_sigma)
    if sharpness is not None:
        roi_metrics["laplacian_sharpness"] = sharpness

    return roi_metrics


def _tile_bounds(df: pd.DataFrame) -> tuple[NDArray[np.int64], ...]:
    """The x1, x2, y1 and y2 columns of the tile table as int64 arrays."""
    return tuple(df[col].to_numpy(np.int64, copy=False) for col in ("x1", "x2", "y1", "y2"))


def _extent_coverage(
    df: pd.DataFrame, multistain_whole_sample: NDArray[Any] | None, image_shape: tuple[int, int]
) -> NDArray[np.float64]:
    """The tissue extent coverage of each tile.

    From the all-stain mask when one is given, else the ``tissue_coverage`` column.
    """
    if multistain_whole_sample is not None:
        x1, x2, y1, y2 = _tile_bounds(df)
        return per_tile_coverage(
            multistain_whole_sample,
            x1,
            x2,
            y1,
            y2,
            downsample_factor=MASK_DOWNSAMPLE,
            image_shape=image_shape,
        )
    return df["tissue_coverage"].to_numpy(np.float64, copy=False)


def _stats(values: pd.Series) -> dict[str, float]:
    """Mean, median, standard deviation, minimum and maximum of *values*."""
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _tile_summary(
    df: pd.DataFrame,
    ext_cov: NDArray[np.float64],
    intensity_stats: dict[str, Any],
    *,
    roi_size: int,
    xoa_version: str | None,
    segmentation_software: str | None,
    min_tissue_coverage_for_qc: float,
) -> dict[str, Any]:
    """The first blocks of ``roi_qc_metrics.json``: counts, score statistics, tissue mask."""
    total_rois = len(df)
    rois_in_tissue = int((ext_cov > 0).sum())
    in_qc_tissue = df["tissue_coverage"] >= min_tissue_coverage_for_qc
    tissue_median = float(df.loc[in_qc_tissue, "focus_score"].median())
    return {
        "roi_size_pixels": roi_size,
        "xoa_version": xoa_version,
        "segmentation_software": segmentation_software,
        "total_rois": total_rois,
        "rois_in_tissue": rois_in_tissue,
        "focus_score": {**_stats(df["focus_score"]), "tissue_median": tissue_median},
        "focus_score_norm": _stats(df["focus_score_norm"]),
        "raw_intensity": _stats(df["raw_intensity"]),
        "tissue_coverage": {
            "mean": float(np.mean(ext_cov)),
            "median": float(np.median(ext_cov)),
            "min": float(np.min(ext_cov)),
            "max": float(np.max(ext_cov)),
        },
        "intensity_quality": intensity_stats,
        "tissue_mask_qc": {
            "tissue_mask_generated": bool(rois_in_tissue > 0),
            "status": "PASS" if rois_in_tissue > 0 else "FAIL",
            "rois_in_tissue": rois_in_tissue,
            "total_rois": total_rois,
            "tissue_roi_fraction": float(rois_in_tissue / total_rois) if total_rois > 0 else 0.0,
        },
    }


def gmm_blur_summary(
    df: pd.DataFrame, blurred_col: str, prob_col: str, min_tissue_coverage_for_qc: float
) -> dict[str, Any]:
    """Blurred and low-intensity tile counts of one GMM classification.

    The counts are over all tiles and over the tiles with at least
    *min_tissue_coverage_for_qc*.
    """
    total = len(df)
    n_blurred = int(df[blurred_col].sum())
    n_low = int(df["is_low_intensity"].sum())
    in_qc_tissue = df["tissue_coverage"] >= min_tissue_coverage_for_qc
    total_tissue = int(in_qc_tissue.sum())
    n_blurred_tissue = int(df.loc[in_qc_tissue, blurred_col].sum())
    n_low_tissue = int(df.loc[in_qc_tissue, "is_low_intensity"].sum())

    block: dict[str, Any] = {
        "total_rois": total,
        "rois_blurred_gmm": n_blurred,
        "rois_low_intensity": n_low,
        "pct_blurred_gmm": float(ratio_percent(n_blurred, total)) if total > 0 else None,
        "pct_low_intensity": float(ratio_percent(n_low, total)) if total > 0 else None,
        "total_rois_tissue_filtered": total_tissue,
        "rois_blurred_gmm_tissue_filtered": n_blurred_tissue,
        "rois_low_intensity_tissue_filtered": n_low_tissue,
        "pct_blurred_gmm_tissue_filtered": float(ratio_percent(n_blurred_tissue, total_tissue))
        if total_tissue > 0
        else None,
        "pct_low_intensity_tissue_filtered": float(ratio_percent(n_low_tissue, total_tissue))
        if total_tissue > 0
        else None,
        "tissue_coverage_min_for_qc": float(min_tissue_coverage_for_qc),
    }
    # The percentile fallback of the 1D class has no probabilities (all NaN).
    valid_probs = df[prob_col].dropna()
    if len(valid_probs) > 0:
        block["blur_prob_mean"] = float(valid_probs.mean())
        block["blur_prob_median"] = float(valid_probs.median())
    return block


def _gmm_comparison(df: pd.DataFrame) -> dict[str, Any]:
    """Agreement of the 1D and the 2D GMM blur classifications, over all tiles."""
    blur_1d, blur_2d = df["is_blurred_gmm"], df["is_blurred_gmm_2d"]
    total = len(df)
    both_blurred = (blur_1d & blur_2d).sum()
    both_in_focus = ((~blur_1d) & (~blur_2d)).sum()
    agreement = ratio_percent(both_blurred + both_in_focus, total) if total > 0 else 0.0
    return {
        "agreement_pct": float(agreement),
        "both_blurred": int(both_blurred),
        "both_in_focus": int(both_in_focus),
        "only_1d_blurred": int((blur_1d & ~blur_2d).sum()),
        "only_2d_blurred": int((~blur_1d & blur_2d).sum()),
    }


def _morphology_summary(
    df: pd.DataFrame,
    ext_cov: NDArray[np.float64],
    edge_map: NDArray[Any],
    hole_map: NDArray[Any],
    *,
    edge_distance_threshold: float,
    hole_distance_threshold: float,
    min_tissue_coverage_for_qc: float,
) -> dict[str, Any]:
    """Edge zone, hole area, usable tissue and largest bad zone of the tissue tiles.

    The edge and hole fractions use the extent coverage *ext_cov* and the distance maps
    sampled at the tile centres; usable tissue and the bad zone use the DAPI
    ``tissue_coverage`` column.
    """
    x1, x2, y1, y2 = _tile_bounds(df)
    dapi_cov = df["tissue_coverage"].to_numpy(np.float64, copy=False)

    cx_ds = np.clip(((x1 + x2) // 2) // MASK_DOWNSAMPLE, 0, edge_map.shape[1] - 1)
    cy_ds = np.clip(((y1 + y2) // 2) // MASK_DOWNSAMPLE, 0, edge_map.shape[0] - 1)
    dist_edge = edge_map[cy_ds, cx_ds]
    dist_hole = hole_map[cy_ds, cx_ds]

    dapi_tissue_mask = dapi_cov > 0.0
    qc_tissue_mask = dapi_cov >= float(min_tissue_coverage_for_qc)
    n_qc_tissue = int(qc_tissue_mask.sum())
    ext_tissue_mask = ext_cov > 0.0
    n_ext_tissue = int(ext_tissue_mask.sum())

    def ext_fraction(past: NDArray[np.bool_]) -> float | None:
        return float((ext_tissue_mask & past).sum() / n_ext_tissue) if n_ext_tissue > 0 else None

    blurred_col = "is_blurred_gmm_2d" if "is_blurred_gmm_2d" in df.columns else "is_blurred_gmm"
    blurred_mask = df[blurred_col].to_numpy(bool, copy=False)
    # usable_tissue has its own low-intensity floor, not the is_low_intensity column.
    low_intensity_mask = df["dapi_intensity"].to_numpy() < DAPI_LOW_INTENSITY_FLOOR
    bad_mask = blurred_mask | low_intensity_mask

    return {
        "edge_zone_frac": ext_fraction(dist_edge > float(edge_distance_threshold)),
        "hole_area_frac": ext_fraction(dist_hole > float(hole_distance_threshold)),
        "usable_tissue_frac": (
            float((qc_tissue_mask & (~bad_mask)).sum() / n_qc_tissue) if n_qc_tissue > 0 else None
        ),
        "cluster_zone_bad_fraction": _largest_bad_zone_fraction(
            x1, y1, dapi_tissue_mask, dapi_tissue_mask & bad_mask
        ),
        "edge_distance_threshold_px_ds": float(edge_distance_threshold),
        "hole_distance_threshold_px_ds": float(hole_distance_threshold),
        "min_tissue_coverage_for_qc": float(min_tissue_coverage_for_qc),
        "n_tissue_rois": n_ext_tissue,
        "n_qc_tissue_rois": n_qc_tissue,
    }


def _largest_bad_zone_fraction(
    x1: NDArray[np.int64],
    y1: NDArray[np.int64],
    tissue: NDArray[np.bool_],
    bad: NDArray[np.bool_],
) -> float | None:
    """Tiles of the largest 4-connected zone of *bad* tiles, as a fraction of *tissue* tiles.

    The tiles are put on a grid by their top-left corners. None without tissue tiles.
    """
    x_unique, y_unique = np.unique(x1), np.unique(y1)
    x_idx, y_idx = np.searchsorted(x_unique, x1), np.searchsorted(y_unique, y1)
    bad_grid = np.zeros((len(y_unique), len(x_unique)), dtype=bool)
    tissue_grid = np.zeros((len(y_unique), len(x_unique)), dtype=bool)
    bad_grid[y_idx, x_idx] = bad
    tissue_grid[y_idx, x_idx] = tissue
    n_tissue_grid = int(tissue_grid.sum())
    if n_tissue_grid == 0:
        return None
    if not bad_grid.any():
        return 0.0
    labels, n_comp = cast(
        "tuple[NDArray[np.int32 | np.intp], int]",
        ndimage.label(bad_grid, structure=_FOUR_NEIGHBOURS),
    )
    largest = int(np.max(np.bincount(labels.ravel())[1:])) if n_comp > 0 else 0
    return float(largest / n_tissue_grid)


def _laplacian_sharpness(
    df: pd.DataFrame, min_tissue_coverage_for_qc: float, lap_sigma: float
) -> dict[str, Any] | None:
    """Spread of the LoG variance on the QC tissue tiles and its rank correlation with focus.

    Boundary tiles are left out. None with fewer than two usable tiles.
    """
    lap_var = df["dapi_lap_var"].to_numpy(np.float64, copy=False)
    tissue_cov = df["tissue_coverage"].to_numpy(np.float64, copy=False)
    focus_vals = df["dapi_focus_score"].to_numpy(np.float64, copy=False)
    mask = (
        (tissue_cov >= float(min_tissue_coverage_for_qc))
        & np.isfinite(lap_var)
        & np.isfinite(focus_vals)
        & (lap_var >= 0.0)
    )
    boundary_mask = df["is_boundary_roi"].to_numpy(bool, copy=False)
    mask = mask & ~boundary_mask
    n_boundary_excluded = int(boundary_mask.sum())

    n_used = int(mask.sum())
    if n_used <= 1:
        return None
    lap_used = lap_var[mask]
    focus_used = focus_vals[mask]
    med = float(np.nanmedian(lap_used))
    q25, q75 = np.nanpercentile(lap_used, [25, 75])
    iqr = float(q75 - q25)

    cv_focus = float(np.std(focus_used) / (np.mean(focus_used) + _TINY))
    cv_lap = float(np.std(lap_used) / (np.mean(lap_used) + _TINY))
    focus_lap_corr: float | None
    if cv_focus < UNIFORM_CV and cv_lap < UNIFORM_CV:
        focus_lap_corr, focus_lap_corr_status = None, "uniform"
    else:
        focus_lap_corr = float(pd.Series(focus_used).corr(pd.Series(lap_used), method="spearman"))
        focus_lap_corr_status = None

    component_separation = None
    if "is_blurred_gmm_2d" in df.columns:
        blur2d = df["is_blurred_gmm_2d"].to_numpy(bool, copy=False)[mask]
        component_separation = _component_separation(lap_used, blur2d)

    return {
        "lap_sigma": float(lap_sigma),
        "n_rois_used": n_used,
        "n_boundary_excluded": n_boundary_excluded,
        "min_tissue_coverage_for_qc": float(min_tissue_coverage_for_qc),
        "iqr_uniform": iqr <= _TINY,
        "lap_var_median_raw": med,
        "focus_lap_spearman_corr": focus_lap_corr,
        "focus_lap_corr_status": focus_lap_corr_status,
        "component_separation": component_separation,
    }


def _component_separation(lap_used: NDArray[np.float64], blur2d: NDArray[np.bool_]) -> float | None:
    """Cohen's d of log1p(LoG variance) between the 2D GMM blurred and in-focus tiles.

    None unless each class has at least two tiles.
    """
    if not (blur2d.any() and (~blur2d).any()):
        return None
    lap_log = np.log1p(np.maximum(lap_used, 0.0))
    lap_blur, lap_focus = lap_log[blur2d], lap_log[~blur2d]
    if lap_blur.size <= 1 or lap_focus.size <= 1:
        return None
    n_b, n_f = lap_blur.size, lap_focus.size
    v_blur = float(np.var(lap_blur, ddof=1))
    v_focus = float(np.var(lap_focus, ddof=1))
    pooled_sd = np.sqrt(
        max(((n_b - 1) * v_blur + (n_f - 1) * v_focus) / (n_b + n_f - 2), 0.0) + _TINY
    )
    return float(abs(float(np.mean(lap_focus)) - float(np.mean(lap_blur))) / pooled_sd)
