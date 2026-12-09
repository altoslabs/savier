"""Slide maps: focus heat map, SNR heat map, intensity assessment, distance maps,
morphology overview and tissue masks."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from skimage import color

from savier.figures import save_figure, save_png_and_pdf
from savier.imageqc.geometry import (
    FOCUS_NORM_THRESHOLD,
    MAJORITY_TISSUE_COVERAGE,
    MASK_DOWNSAMPLE,
    SNR_NEG_FRACTION_VMAX,
    SNR_RATIO_VMAX,
    SNR_RATIO_VMIN,
)
from savier.imageqc.plotting import (
    FOCUS_HEATMAP_BINS_LONG,
    INTENSITY_DISPLAY_CAP,
    SHOWN_RATIO_COLUMN,
    SLIDE_PANEL_WIDTH,
    bin_nanmean,
    contour_thumb,
    imshow_thumb,
    plotted_blur_class,
    shown_tx_snr_ratio,
    slide_panel_height,
)
from savier.writing import write_csv

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


#: Colour cap of the distance maps, in µm. A pixel further from the tissue edge, or from
#: a hole, saturates at yellow, and the colour bar shows an "extend max" arrow.
DISTANCE_VMAX_UM = 300.0


def _dapi_background(ax: Axes, small0: NDArray[Any], vmax: float, alpha: float) -> None:
    """Draw the down-sampled DAPI image in grey, capped at *vmax*, under a slide map."""
    img_height, img_width = small0.shape
    imshow_thumb(
        ax,
        small0,
        cmap="Greys_r",
        vmax=vmax,
        alpha=alpha,
        aspect="auto",
        extent=[0, img_width, img_height, 0],
        origin="upper",
    )


def _paint_tiles(
    shape: tuple[int, int],
    x1: NDArray[np.integer[Any]],
    x2: NDArray[np.integer[Any]],
    y1: NDArray[np.integer[Any]],
    y2: NDArray[np.integer[Any]],
    values: NDArray[np.floating[Any]],
) -> NDArray[np.float32]:
    """A float32 image of *shape*: NaN, but tile *i* paints *values[i]* on rows
    ``y1[i]:y2[i]`` and columns ``x1[i]:x2[i]``, in tile order.

    The caller rounds the tile edges to pixels. A tile without area, or with a
    non-finite value, paints nothing.
    """
    img = np.full(shape, np.nan, dtype=np.float32)
    for i in range(len(values)):
        if x2[i] <= x1[i] or y2[i] <= y1[i] or not np.isfinite(values[i]):
            continue
        img[y1[i] : y2[i], x1[i] : x2[i]] = values[i]
    return img


def plot_grid_roi_focus_heatmap(
    df_grid_roi: pd.DataFrame,
    small0: NDArray[Any],
    figures_dir: Path,
    figures_source_dir: Path | None,
    focus_maps: Mapping[str, NDArray[np.float32] | None] | None = None,
    focus_heatmap: NDArray[np.floating[Any]] | None = None,
    *,
    min_tissue_coverage: float,
) -> None:
    """
    Create heatmap of grid tile focus scores across the whole tissue.

    The left panel draws the binned focus map when there is one, else one Rectangle
    patch per tile. The right panel paints the blur class of each tissue tile.

    Parameters:
    -----------
    df_grid_roi : pandas DataFrame
        Grid ROI DataFrame with columns: x1, x2, y1, y2, focus_score_norm,
        tissue_coverage, and the blur class (is_blurred_gmm_2d, else is_blurred_gmm)
    small0 : numpy.ndarray
        Downsampled DAPI image (level 3, 8x downsampling)
    figures_dir : Path
        Directory to save figures
    figures_source_dir : Path or None
        Directory to save source data; None writes no CSV
    focus_maps : dict or None, optional
        Pixel-level focus maps from calculate_roi_focusscore(); the left panel bins
        their ``dapi_focus_map``.
    focus_heatmap : numpy.ndarray or None, optional
        Down-sampled DAPI focus map; used before *focus_maps*.
    min_tissue_coverage : float
        The tissue gate of the blur rule (``min_tissue_coverage_for_intensity_qc``):
        the right panel paints the blur class of the tiles at or above it only.
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from skimage.transform import downscale_local_mean

    downsample_factor = MASK_DOWNSAMPLE
    img_height, img_width = small0.shape
    panel_height = slide_panel_height(img_height, img_width)
    fig, axes = plt.subplots(1, 2, figsize=(2 * SLIDE_PANEL_WIDTH + 2, panel_height))
    fig.suptitle(
        "Spatial focus-score map across the Xenium region",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )

    # p99 of the DAPI background, shared by both panels.
    bg_vmax = np.percentile(small0, 99)

    # Left panel: focus score
    ax = axes[0]
    _dapi_background(ax, small0, bg_vmax, alpha=0.5)

    # focus_heatmap is the down-sampled canvas of the GPU path. Without it, the
    # full-resolution DAPI focus map is block-averaged here.
    heatmap = focus_heatmap
    if heatmap is None and focus_maps is not None:
        dapi_focus = focus_maps.get("dapi_focus_map")
        if dapi_focus is not None:
            heatmap = downscale_local_mean(dapi_focus, (downsample_factor, downsample_factor))
    if heatmap is not None:
        # Binned: aggregate to a coarse grid, FOCUS_HEATMAP_BINS_LONG bins on the long axis.
        t_h = time.perf_counter()
        # Clip to the small0 shape: the canvas can be one row or column larger.
        focus_ds = np.asarray(heatmap)[:img_height, :img_width]
        positive = focus_ds > 0
        has_positive = bool(positive.any())
        # The colour range comes from the positive pixels before binning.
        vmin = np.percentile(focus_ds[positive], 1) if has_positive else 0
        vmax = np.percentile(focus_ds[positive], 99) if has_positive else 1
        # Per-bin MEAN focus over tissue pixels (focus_ds > 0). Non-tissue pixels are
        # NaN'd; all-non-tissue bins come back NaN and
        # are set to vmin so they render as viridis-min.
        step = max(1, -(-max(img_height, img_width) // FOCUS_HEATMAP_BINS_LONG))
        tissue_focus = np.where(positive, focus_ds, np.nan)
        del positive
        focus_binned = bin_nanmean(tissue_focus, step)
        focus_binned = np.where(np.isnan(focus_binned), vmin, focus_binned)
        ax.imshow(
            focus_binned,
            cmap="viridis",
            alpha=0.6,
            aspect="auto",
            extent=[0, img_width, img_height, 0],
            origin="upper",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        logger.info(
            f"    [TIMING] focus heat map, left panel: bin + imshow (step={step}, "
            f"{focus_binned.shape}): {time.perf_counter() - t_h:.1f}s"
        )
        sm = plt.cm.ScalarMappable(
            cmap="viridis", norm=plt.Normalize(vmin=float(vmin), vmax=float(vmax))
        )
        sm.set_array([])
        cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.05)
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("Focus Score (var/mean)", fontsize=12)
        ax.set_title("Focus Score (binned)", fontsize=14)
    else:
        # No focus map: one Rectangle patch per tile.
        from matplotlib.patches import Rectangle

        for _, roi in df_grid_roi.iterrows():
            x1_ds = roi["x1"] / downsample_factor
            x2_ds = roi["x2"] / downsample_factor
            y1_ds = roi["y1"] / downsample_factor
            y2_ds = roi["y2"] / downsample_factor
            w = x2_ds - x1_ds
            h = y2_ds - y1_ds
            if w <= 0 or h <= 0:
                continue
            if x1_ds < 0 or y1_ds < 0 or x2_ds > img_width or y2_ds > img_height:
                continue
            norm_score = np.clip((roi["focus_score_norm"] + 3) / 6, 0, 1)
            colour = matplotlib.colormaps["viridis"](norm_score)
            rect = Rectangle((x1_ds, y1_ds), w, h, facecolor=colour, alpha=0.6, edgecolor="none")
            ax.add_patch(rect)
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=-3, vmax=3))
        sm.set_array([])
        cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.05)
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("Focus Score (Normalized)", fontsize=12)
        cbar.ax.axhline(y=float(FOCUS_NORM_THRESHOLD), color="red", linewidth=1.5, linestyle="--")
        ax.set_title("Grid Tile Focus Score Heatmap (Normalized)", fontsize=14)

    ax.set_xlim(0, img_width)
    ax.set_ylim(img_height, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    # Right panel: GMM classification (blurred vs in-focus), 2D when there is one, else 1D
    ax = axes[1]
    _dapi_background(ax, small0, bg_vmax, alpha=0.5)

    from matplotlib.colors import LinearSegmentedColormap

    blur_col, blur_label = plotted_blur_class(df_grid_roi)
    t_h = time.perf_counter()
    # Rasterise the in-focus indicator at downsampled resolution: 1.0 for a pixel of an
    # in-focus tissue tile, 0.0 for a blurred one. Only tissue tiles
    # (tissue_coverage >= min_tissue_coverage, the gate of classify_roi_blur_2d) are
    # painted; the other pixels stay NaN.
    x1_arr = (df_grid_roi["x1"].to_numpy() // downsample_factor).astype(int)
    x2_arr = np.minimum(df_grid_roi["x2"].to_numpy() // downsample_factor, img_width).astype(int)
    y1_arr = (df_grid_roi["y1"].to_numpy() // downsample_factor).astype(int)
    y2_arr = np.minimum(df_grid_roi["y2"].to_numpy() // downsample_factor, img_height).astype(int)
    infocus_val = np.where(df_grid_roi[blur_col].to_numpy(), 0.0, 1.0).astype(np.float32)
    in_tissue = df_grid_roi["tissue_coverage"].to_numpy() >= min_tissue_coverage
    infocus_ds = _paint_tiles(
        (img_height, img_width),
        x1_arr[in_tissue],
        x2_arr[in_tissue],
        y1_arr[in_tissue],
        y2_arr[in_tissue],
        infocus_val[in_tissue],
    )
    # Per-bin fraction in focus: mean of the 0/1 indicator over tissue pixels, on the same
    # coarse grid as the left panel. All-non-tissue bins stay NaN and render transparent
    # (a transparent "bad" colour), so the DAPI background shows through off-tissue.
    step = max(1, -(-max(img_height, img_width) // FOCUS_HEATMAP_BINS_LONG))
    frac_infocus = bin_nanmean(infocus_ds, step)
    # Continuous red(0 = blurred) -> blue(1 = in focus).
    cmap_focus = LinearSegmentedColormap.from_list("focus_frac", ["red", "blue"]).with_extremes(
        bad=(0.0, 0.0, 0.0, 0.0)
    )
    ax.imshow(
        frac_infocus,
        cmap=cmap_focus,
        alpha=0.5,
        aspect="auto",
        extent=[0, img_width, img_height, 0],
        origin="upper",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    sm = plt.cm.ScalarMappable(cmap=cmap_focus, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.05)
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("In-focus fraction (0 = blurred, 1 = in focus)", fontsize=12)
    logger.info(
        f"    [TIMING] focus heat map, right panel: bin + imshow (step={step}, "
        f"{frac_infocus.shape}): {time.perf_counter() - t_h:.1f}s"
    )
    ax.set_title(f"Focus Classification ({blur_label})", fontsize=14)

    ax.set_xlim(0, img_width)
    ax.set_ylim(img_height, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    plt.tight_layout()
    save_figure(fig, figures_dir / "grid_roi_focus_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if figures_source_dir is not None:
        df_grid_roi_scaled = df_grid_roi.copy()
        df_grid_roi_scaled["x1_ds"] = df_grid_roi_scaled["x1"] / downsample_factor
        df_grid_roi_scaled["x2_ds"] = df_grid_roi_scaled["x2"] / downsample_factor
        df_grid_roi_scaled["y1_ds"] = df_grid_roi_scaled["y1"] / downsample_factor
        df_grid_roi_scaled["y2_ds"] = df_grid_roi_scaled["y2"] / downsample_factor
        write_csv(
            df_grid_roi_scaled, figures_source_dir / "grid_roi_focus_heatmap.csv", index=False
        )


def plot_snr_roi_heatmap(
    df_grid_roi: pd.DataFrame,
    small0: NDArray[Any],
    figures_dir: Path,
    figures_source_dir: Path | None,
    snr_thresholds: Mapping[str, float],
) -> None:
    """Paint per-tile transcript SNR spatially on the DAPI background.

    Two-panel figure:
      Left  – neg_pct (fraction of negative-control transcripts per tile)
      Right – roi_tx_snr_ratio (real / negative transcript ratio, log scale)

    WARN/FAIL threshold lines from `snr_thresholds` are drawn on each colorbar.

    Parameters
    ----------
    df_grid_roi : pandas.DataFrame
        Must contain columns: x1, x2, y1, y2, neg_pct, snr_real_tx, snr_neg_tx,
        snr_total_tx, tissue_coverage. The right panel paints (real+1)/(neg+1) (Laplace
        pseudocount), so tiles with neg=0 or real=0 render at their extremes. The
        roi_tx_snr_ratio column stays raw: the pseudocount is for display only, not
        for verdicts or JSON. The source CSV holds the painted value.
    small0 : numpy.ndarray
        Downsampled DAPI image (level 3, 8× downsampling).
    figures_dir : Path
        Directory of the PNG.
    figures_source_dir : Path or None
        Directory of the source CSV; None writes no CSV.
    snr_thresholds : dict
        YAML ``snr.roi_tx`` block. Keys: neg_pct_warn, neg_pct_fail,
        ratio_warn, ratio_fail.
    """
    from matplotlib.colors import LogNorm

    _t = snr_thresholds

    downsample_factor = MASK_DOWNSAMPLE
    img_height, img_width = small0.shape

    # Scope to within-tissue tiles with transcripts. Tissue tiles without
    # transcripts stay transparent so the DAPI background still shows through them.
    df_plot = df_grid_roi[
        (df_grid_roi["snr_total_tx"] > 0)
        & (df_grid_roi["tissue_coverage"] > MAJORITY_TISSUE_COVERAGE)
    ].copy()
    if df_plot.empty:
        logger.warning("No tiles with transcripts — skipping SNR heatmap.")
        return

    panel_height = slide_panel_height(img_height, img_width)
    fig, axes = plt.subplots(1, 2, figsize=(2 * SLIDE_PANEL_WIDTH + 2, panel_height))

    x1_arr = np.clip((df_plot["x1"].to_numpy() / downsample_factor).astype(int), 0, img_width)
    x2_arr = np.clip((df_plot["x2"].to_numpy() / downsample_factor).astype(int), 0, img_width)
    y1_arr = np.clip((df_plot["y1"].to_numpy() / downsample_factor).astype(int), 0, img_height)
    y2_arr = np.clip((df_plot["y2"].to_numpy() / downsample_factor).astype(int), 0, img_height)

    def _fill_tile_image(values: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
        return _paint_tiles((img_height, img_width), x1_arr, x2_arr, y1_arr, y2_arr, values)

    def _finish_ax(ax: Axes) -> None:
        ax.set_xlim(0, img_width)
        ax.set_ylim(img_height, 0)
        ax.set_aspect("equal")
        ax.axis("off")

    # p99 of the DAPI background, shared by both panels.
    bg_vmax = np.percentile(small0, 99)

    # Panel 1: neg_pct
    ax = axes[0]
    _dapi_background(ax, small0, bg_vmax, alpha=0.5)

    # Fixed colorbar from 0 to _NEG_VMAX. extend="max" marks tiles above _NEG_VMAX with
    # the deepest red and a triangle.
    _NEG_VMAX = SNR_NEG_FRACTION_VMAX
    neg_vals = df_plot["neg_pct"].to_numpy()

    neg_img = _fill_tile_image(neg_vals)
    imshow_thumb(
        ax,
        neg_img,
        cmap="RdYlGn_r",
        vmin=0,
        vmax=_NEG_VMAX,
        alpha=0.6,
        aspect="auto",
        extent=[0, img_width, img_height, 0],
        origin="upper",
        interpolation="nearest",
    )
    _finish_ax(ax)
    ax.set_title("Negative Probe Fraction per Tile", fontsize=14)

    sm = plt.cm.ScalarMappable(cmap="RdYlGn_r", norm=plt.Normalize(vmin=0, vmax=_NEG_VMAX))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, extend="max")
    cbar.set_label("neg_pct (fraction)", fontsize=12)
    cbar.ax.axhline(y=float(_t["neg_pct_warn"]), color="orange", linewidth=1.5, linestyle="--")
    cbar.ax.axhline(y=float(_t["neg_pct_fail"]), color="red", linewidth=1.5)

    # Panel 2: roi_tx_snr_ratio (log scale)
    ax = axes[1]
    _dapi_background(ax, small0, bg_vmax, alpha=0.5)

    # Display-only pseudocount: paint (real+1)/(neg+1). The raw ratio is NaN when
    # neg=0 and 0 when real=0; the pseudocount puts both on the colorbar. The
    # roi_tx_snr_ratio column does not change.
    shown_ratio = shown_tx_snr_ratio(df_plot)
    ratio_vals = shown_ratio.to_numpy()
    # Fixed log colorbar from _RATIO_VMIN to _RATIO_VMAX. extend="min" marks tiles below
    # _RATIO_VMIN (no signal) with the deepest red and a triangle.
    _RATIO_VMIN = SNR_RATIO_VMIN
    _RATIO_VMAX = SNR_RATIO_VMAX

    ratio_img = _fill_tile_image(ratio_vals)
    # LogNorm needs values > 0.
    ratio_img[ratio_img <= 0] = np.nan
    imshow_thumb(
        ax,
        ratio_img,
        cmap="RdYlGn",
        norm=LogNorm(vmin=_RATIO_VMIN, vmax=_RATIO_VMAX),
        alpha=0.6,
        aspect="auto",
        extent=[0, img_width, img_height, 0],
        origin="upper",
        interpolation="nearest",
    )
    _finish_ax(ax)
    ax.set_title("Transcript SNR Ratio per Tile (log scale, α=1 pseudocount)", fontsize=14)

    sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=LogNorm(vmin=_RATIO_VMIN, vmax=_RATIO_VMAX))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, extend="min")
    cbar.set_label("(real+1) / (neg+1) — pseudocount-smoothed", fontsize=12)
    _ratio_warn = float(_t["ratio_warn"])
    _ratio_fail = float(_t["ratio_fail"])
    if _ratio_warn > 0:
        cbar.ax.axhline(y=_ratio_warn, color="orange", linewidth=1.5, linestyle="--")
    if _ratio_fail > 0:
        cbar.ax.axhline(y=_ratio_fail, color="red", linewidth=1.5)

    plt.tight_layout()
    save_figure(fig, figures_dir / "snr_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    _src_cols = [
        "roi_id",
        "x1",
        "x2",
        "y1",
        "y2",
        "neg_pct",
        "snr_real_tx",
        "snr_neg_tx",
        "roi_tx_snr_ratio",
        "roi_tx_snr_log",
        "tissue_coverage",
    ]
    df_src = df_plot[[c for c in _src_cols if c in df_plot.columns]].copy()
    df_src[SHOWN_RATIO_COLUMN] = shown_ratio
    df_src["x1_ds"] = df_src["x1"] / downsample_factor
    df_src["x2_ds"] = df_src["x2"] / downsample_factor
    df_src["y1_ds"] = df_src["y1"] / downsample_factor
    df_src["y2_ds"] = df_src["y2"] / downsample_factor
    if figures_source_dir is not None:
        write_csv(df_src, figures_source_dir / "snr_heatmap.csv", index=False)


def plot_intensity_assessment(
    df_roi_intensities: pd.DataFrame,
    intensity_stats: Mapping[str, Mapping[str, Any]],
    small0: NDArray[Any],
    figures_dir: Path,
    figures_source_dir: Path | None,
    *,
    pdf: bool,
) -> None:
    """
    Create visualization of per-tile intensity distributions and spatial heatmaps.

    The histograms and their stats boxes use the tiles that the intensity grade uses:
    the tissue tiles (``tissue_coverage`` at or above the cut in
    ``intensity_stats["_intensity_qc_scope"]``) with a finite intensity. The spatial
    heat maps use every tile with a finite intensity.

    Parameters:
    -----------
    df_roi_intensities : pandas DataFrame
        DataFrame with per-tile intensities and coordinates; it does not change
    intensity_stats : dict
        Dictionary from assess_raw_intensity_quality()
    small0 : numpy.ndarray
        Downsampled DAPI image (for spatial overlay)
    figures_dir : Path
        Directory to save figures
    figures_source_dir : Path or None
        Directory of the source CSV; None writes no CSV
    """
    downsample_factor = MASK_DOWNSAMPLE
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    tiles = df_roi_intensities.copy()
    tiles["center_x"] = (tiles["x1"] + tiles["x2"]) / 2
    tiles["center_y"] = (tiles["y1"] + tiles["y2"]) / 2

    channels = [
        ("dapi", "DAPI", intensity_stats["dapi"]),
        ("boundary", "Boundary", intensity_stats["boundary"]),
        ("intrna", "IntRNA", intensity_stats["intrna"]),
    ]

    # p99 of the DAPI background, shared by the three spatial panels.
    _small0_vmax = np.percentile(small0, 99)

    min_coverage = float(intensity_stats["_intensity_qc_scope"]["min_tissue_coverage"])
    in_grade = tiles["tissue_coverage"].to_numpy() >= min_coverage

    for col_idx, (channel, channel_name, stats) in enumerate(channels):
        intensity_col = f"{channel}_intensity"
        intensities = tiles[intensity_col].to_numpy()

        is_available = not np.all(np.isnan(intensities))
        graded = intensities[in_grade & ~np.isnan(intensities)]

        # Row 1: Distribution plots
        ax = axes[0, col_idx]

        if len(graded) > 0:
            # The histogram drops values above the 99.9th percentile of the graded tiles.
            # The threshold line and the stats text come from `stats`, which holds all
            # the graded tiles.
            _p_hi_intensity = np.nanpercentile(graded, 99.9)
            _clipped_intensity = graded[graded <= _p_hi_intensity]
            ax.hist(_clipped_intensity, bins=50, alpha=0.7, edgecolor="black")

            if not np.isnan(stats["critical_threshold"]):
                ax.axvline(
                    stats["critical_threshold"],
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label=f"Min intensity ({stats['critical_threshold']:.0f})",
                )

            if not np.isnan(stats["mean"]):
                stats_text = (
                    f"Tissue tiles (coverage ≥ {min_coverage:g}): {len(graded):,}\n"
                    f"Mean: {stats['mean']:.0f}\n"
                    f"Median: {stats['median']:.0f}\n"
                    f"P10: {stats['p10']:.0f}\n"
                    f"P90: {stats['p90']:.0f}"
                )
                ax.text(
                    0.98,
                    0.98,
                    stats_text,
                    transform=ax.transAxes,
                    verticalalignment="top",
                    horizontalalignment="right",
                    bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
                    fontsize=9,
                )
        else:
            ax.text(
                0.5,
                0.5,
                f"{channel_name} channel\nnot available",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=14,
                bbox={"boxstyle": "round", "facecolor": "lightgray", "alpha": 0.5},
            )

        ax.set_xlabel(f"{channel_name} Intensity", fontsize=12)
        ax.set_ylabel("Number of tissue tiles", fontsize=12)
        status_text = (
            stats["quality_status"].upper()
            if stats["quality_status"] != "not_available"
            else "NOT AVAILABLE"
        )
        ax.set_title(
            f"{channel_name} Intensity Distribution\n(Status: {status_text})",
            fontsize=14,
        )
        if len(graded) > 0:
            ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # Row 2: Spatial heatmaps
        ax = axes[1, col_idx]

        img_height, img_width = small0.shape

        _dapi_background(ax, small0, _small0_vmax, alpha=0.3)

        x_vals = (tiles["center_x"] / downsample_factor).to_numpy()
        y_vals = (tiles["center_y"] / downsample_factor).to_numpy()

        if is_available:
            in_bounds = (x_vals >= 0) & (x_vals < img_width) & (y_vals >= 0) & (y_vals < img_height)
            valid_mask = ~np.isnan(intensities) & in_bounds

            if valid_mask.sum() > 0:
                _vmax_intensity = INTENSITY_DISPLAY_CAP[channel]
                hb = ax.hexbin(
                    x_vals[valid_mask],
                    y_vals[valid_mask],
                    C=intensities[valid_mask],
                    reduce_C_function=np.mean,
                    gridsize=100,
                    cmap="viridis",
                    mincnt=1,
                    vmin=0,
                    vmax=_vmax_intensity,
                    # rasterized: the PDF embeds a raster of the hex grid.
                    rasterized=True,
                )

                # extend="max" — upper triangle marks hex cells whose mean
                # exceeds the cap.
                cbar = plt.colorbar(hb, ax=ax, extend="max")
                cbar.set_label(f"{channel_name} Intensity", fontsize=10)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No valid data points\nwithin image bounds",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=12,
                    bbox={"boxstyle": "round", "facecolor": "lightgray", "alpha": 0.5},
                )
        else:
            ax.text(
                0.5,
                0.5,
                f"{channel_name} channel\nnot available",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=14,
                bbox={"boxstyle": "round", "facecolor": "lightgray", "alpha": 0.5},
            )

        ax.set_xlim(0, img_width)
        ax.set_ylim(img_height, 0)  # Reversed because origin='upper'
        ax.set_xlabel("X coordinate (downsampled)", fontsize=12)
        ax.set_ylabel("Y coordinate (downsampled)", fontsize=12)
        ax.set_title(f"{channel_name} Intensity Spatial Heatmap", fontsize=14)
        ax.set_aspect("equal")

    plt.tight_layout()
    save_png_and_pdf(fig, figures_dir / "intensity_assessment", dpi=300, pdf=pdf)
    plt.close(fig)

    if figures_source_dir is None:
        return
    write_csv(tiles, figures_source_dir / "intensity_assessment.csv", index=False)

    df_stats = pd.DataFrame(
        {
            "channel": ["dapi", "boundary", "intrna"],
            "mean_intensity": [
                intensity_stats["dapi"]["mean"],
                intensity_stats["boundary"]["mean"],
                intensity_stats["intrna"]["mean"],
            ],
            "median_intensity": [
                intensity_stats["dapi"]["median"],
                intensity_stats["boundary"]["median"],
                intensity_stats["intrna"]["median"],
            ],
            "p10_intensity": [
                intensity_stats["dapi"]["p10"],
                intensity_stats["boundary"]["p10"],
                intensity_stats["intrna"]["p10"],
            ],
            "p90_intensity": [
                intensity_stats["dapi"]["p90"],
                intensity_stats["boundary"]["p90"],
                intensity_stats["intrna"]["p90"],
            ],
            "critical_threshold": [
                intensity_stats["dapi"]["critical_threshold"],
                intensity_stats["boundary"]["critical_threshold"],
                intensity_stats["intrna"]["critical_threshold"],
            ],
            "pct_tissue_roi_below_critical": [
                intensity_stats["dapi"]["pct_tissue_roi_below_critical"],
                intensity_stats["boundary"]["pct_tissue_roi_below_critical"],
                intensity_stats["intrna"]["pct_tissue_roi_below_critical"],
            ],
            "quality_status": [
                intensity_stats["dapi"]["quality_status"],
                intensity_stats["boundary"]["quality_status"],
                intensity_stats["intrna"]["quality_status"],
            ],
        }
    )
    write_csv(df_stats, figures_source_dir / "intensity_assessment_statistics.csv", index=False)


def _distance_panel(
    fig: Figure,
    ax: Axes,
    tissue_mask: NDArray[Any],
    distance_map: NDArray[np.floating[Any]],
    pixel_size_um: float,
    *,
    title: str,
    label: str,
    **title_kwargs: Any,
) -> None:
    """Draw the distance map in µm inside the tissue mask, with the tissue outline.

    Raises:
        ValueError: the mask and the distance map do not have the same shape.
    """
    if tissue_mask.shape != distance_map.shape:
        raise ValueError(
            f"{title}: the tissue mask has shape {tissue_mask.shape} and the distance map "
            f"{distance_map.shape}; both must come from the same down-sampled image"
        )
    # The signed Maurer distance is positive inside its own mask: the edge map is
    # positive in the tissue, the hole map is negative there. A pixel of a small object
    # that the edge map drops is negative too. |distance| is the distance in both maps.
    # Pixels outside the tissue mask are NaN, drawn white.
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="white")
    distance_um = np.abs(distance_map) * MASK_DOWNSAMPLE * pixel_size_um
    im = imshow_thumb(
        ax,
        np.where(tissue_mask > 0, distance_um, np.nan),
        cmap=cmap,
        vmin=0.0,
        vmax=DISTANCE_VMAX_UM,
    )
    contour_thumb(
        ax,
        (tissue_mask > 0).astype(np.uint8),
        levels=[0.5],
        colors="black",
        linewidths=0.5,
    )
    ax.set_title(title, **title_kwargs)
    ax.set_aspect("equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04, shrink=0.45, extend="max")
    cbar.set_label(label)
    cbar.set_ticks([0, 50, 100, 150, 200, 250, DISTANCE_VMAX_UM])
    cbar.set_ticklabels(["0", "50", "100", "150", "200", "250", f"{int(DISTANCE_VMAX_UM)}+"])


#: Title and colour-bar label of the edge and the hole distance panels.
_EDGE_PANEL = {"title": "Distance to Edge", "label": "Distance from edge (µm)"}
_HOLES_PANEL = {"title": "Distance to Nearest Hole", "label": "Distance from nearest hole (µm)"}


def plot_distance_map_edge(
    *,
    tissue_mask: NDArray[Any],
    distance_map: NDArray[np.floating[Any]],
    pixel_size_um: float,
    figures_dir: Path,
    figures_source_dir: Path | None,
    pdf: bool,
) -> None:
    _h, _w = distance_map.shape
    fig, ax = plt.subplots(1, 1, figsize=(SLIDE_PANEL_WIDTH, slide_panel_height(_h, _w)))
    _distance_panel(fig, ax, tissue_mask, distance_map, pixel_size_um, **_EDGE_PANEL)
    plt.tight_layout()
    save_png_and_pdf(fig, figures_dir / "distance_map_edge", dpi=300, pdf=pdf)
    plt.close(fig)
    # These raster figures_source CSVs hold the down-sampled arrays that the figure
    # plots, and are written only with --full-outputs. The rendered PNG uses
    # the imshow_thumb / _thumb display-resolution path.
    if figures_source_dir is not None:
        write_csv(
            pd.DataFrame(distance_map),
            figures_source_dir / "distance_map_edge.csv",
            index=False,
            header=False,
        )


def plot_distance_map_holes(
    *,
    tissue_mask: NDArray[Any],
    distance_map2: NDArray[np.floating[Any]],
    pixel_size_um: float,
    figures_dir: Path,
    figures_source_dir: Path | None,
    pdf: bool,
) -> None:
    _h, _w = distance_map2.shape
    fig, ax = plt.subplots(1, 1, figsize=(SLIDE_PANEL_WIDTH, slide_panel_height(_h, _w)))
    _distance_panel(fig, ax, tissue_mask, distance_map2, pixel_size_um, **_HOLES_PANEL)
    plt.tight_layout()
    save_png_and_pdf(fig, figures_dir / "distance_map_holes", dpi=300, pdf=pdf)
    plt.close(fig)
    # Down-sampled array (see distance_map_edge.csv note): written only with
    # --full-outputs; rendering uses the display-res thumbnail.
    if figures_source_dir is not None:
        write_csv(
            pd.DataFrame(distance_map2),
            figures_source_dir / "distance_map_holes.csv",
            index=False,
            header=False,
        )


def plot_distance_maps(
    *,
    tissue_mask: NDArray[Any],
    distance_map: NDArray[np.floating[Any]],
    distance_map2: NDArray[np.floating[Any]],
    pixel_size_um: float,
    figures_dir: Path,
    pdf: bool,
) -> None:
    """Two-panel combined figure: distance to edge (left) + distance to
    holes (right), sharing coordinate system and colorbar conventions.
    """
    _h, _w = distance_map.shape
    fig, axes = plt.subplots(1, 2, figsize=(2 * SLIDE_PANEL_WIDTH + 2, slide_panel_height(_h, _w)))
    _distance_panel(
        fig, axes[0], tissue_mask, distance_map, pixel_size_um, **_EDGE_PANEL, fontsize=14
    )
    _distance_panel(
        fig, axes[1], tissue_mask, distance_map2, pixel_size_um, **_HOLES_PANEL, fontsize=14
    )
    plt.tight_layout()
    save_png_and_pdf(fig, figures_dir / "distance_maps", dpi=300, pdf=pdf)
    plt.close(fig)


def plot_morphology_overview(
    *,
    dense_intensity_regions: NDArray[Any],
    figures_dir: Path,
    figures_source_dir: Path | None,
    small0: NDArray[Any],
    small1: NDArray[Any],
    small2: NDArray[Any],
    pdf: bool,
) -> None:
    panel_height = slide_panel_height(small0.shape[0], small0.shape[1])
    fig, ax = plt.subplots(1, 3, figsize=(3 * SLIDE_PANEL_WIDTH, panel_height))
    for panel, image, title in zip(
        ax, (small0, small1, small2), ("DAPI", "Boundary", "Interior"), strict=True
    ):
        imshow_thumb(panel, image, cmap="Greys_r", vmax=np.percentile(image, 99))
        panel.set_title(title, fontsize=14)
        panel.set_aspect("equal")
        panel.axis("off")
    plt.tight_layout()
    save_png_and_pdf(fig, figures_dir / "morphology_overview", dpi=300, pdf=pdf)
    plt.close(fig)
    # Down-sampled arrays (see distance_map_edge.csv note): four grids, written
    # only with --full-outputs; rendering uses
    # the display-res thumbnail.
    if figures_source_dir is not None:
        write_csv(
            pd.DataFrame(small0),
            figures_source_dir / "morphology_overview_DAPI.csv",
            index=False,
            header=False,
        )
        write_csv(
            pd.DataFrame(small1),
            figures_source_dir / "morphology_overview_Boundary.csv",
            index=False,
            header=False,
        )
        write_csv(
            pd.DataFrame(small2),
            figures_source_dir / "morphology_overview_Interior.csv",
            index=False,
            header=False,
        )
        write_csv(
            pd.DataFrame(dense_intensity_regions),
            figures_source_dir / "morphology_overview_DenseIntensityRegions.csv",
            index=False,
            header=False,
        )


def plot_imageqc_masks(
    *,
    dense_intensity_regions: NDArray[Any],
    figures_dir: Path,
    figures_source_dir: Path | None,
    holes: NDArray[Any],
    multistain_whole_sample: NDArray[Any],
    small0: NDArray[Any],
    pdf: bool,
) -> None:
    """Three panels: the tissue mask of all stains, its holes and the optically dense
    regions."""
    panel_height = slide_panel_height(small0.shape[0], small0.shape[1])
    fig, ax = plt.subplots(1, 3, figsize=(3 * SLIDE_PANEL_WIDTH, panel_height))
    for panel, mask, title in zip(
        ax,
        (multistain_whole_sample, holes, dense_intensity_regions),
        ("Tissue mask (all stains)", "Holes in sample", "Optically dense regions"),
        strict=True,
    ):
        panel.set_title(title, fontsize=14)
        imshow_thumb(panel, mask, rgb=lambda d: color.label2rgb(d, bg_label=0))
        panel.set_aspect("equal")
        panel.axis("off")
    plt.tight_layout()
    save_png_and_pdf(fig, figures_dir / "imageqc_masks", dpi=300, pdf=pdf)
    plt.close(fig)
    # Down-sampled arrays (see distance_map_edge.csv note): three mask
    # grids, written only with --full-outputs; rendering uses
    # the display-res thumbnail.
    if figures_source_dir is not None:
        write_csv(
            pd.DataFrame(multistain_whole_sample),
            figures_source_dir / "imageqc_masks_WholeSample.csv",
            index=False,
            header=False,
        )
        write_csv(
            pd.DataFrame(holes),
            figures_source_dir / "imageqc_masks_Holes.csv",
            index=False,
            header=False,
        )
        write_csv(
            pd.DataFrame(dense_intensity_regions),
            figures_source_dir / "imageqc_masks_DenseIntensityRegions.csv",
            index=False,
            header=False,
        )
