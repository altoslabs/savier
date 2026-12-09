"""Tile figures and the driver that renders them."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from savier.bundle import require_xenium_pixel_size_um
from savier.exceptions import BundleError
from savier.figures import save_png_and_pdf
from savier.imageqc.figures_maps import (
    plot_distance_map_edge,
    plot_distance_map_holes,
    plot_distance_maps,
    plot_grid_roi_focus_heatmap,
    plot_imageqc_masks,
    plot_intensity_assessment,
    plot_morphology_overview,
    plot_snr_roi_heatmap,
)
from savier.imageqc.geometry import FOCUS_NORM_THRESHOLD, MAJORITY_TISSUE_COVERAGE
from savier.imageqc.plotting import (
    SHOWN_RATIO_COLUMN,
    plotted_blur_class,
    run_figure_pool,
    shown_tx_snr_ratio,
    subsample_idx,
)
from savier.stats import ratio_percent
from savier.writing import write_csv

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


#: y label of the concordance panels that show the transcript SNR ratio.
SHOWN_RATIO_AXIS_LABEL = "log(1 + Transcript SNR Ratio, (real+1)/(neg+1))"

#: Point colours of the concordance panels: blurred and in-focus tiles (2D GMM class).
_BLURRED_COLOUR = "#E57373"
_IN_FOCUS_COLOUR = "#64B5F6"


def tile_low_texture(focus_score_norm: pd.Series) -> pd.Series:
    """The tile tables' rule for ``is_low_nuclear_texture``.

    A tile is low-texture at ``focus_score_norm <= FOCUS_NORM_THRESHOLD``.

    The cell tables have another rule under the same column name
    (``imageqc.cells.cell_low_texture``).
    """
    return focus_score_norm <= FOCUS_NORM_THRESHOLD


def _gmm_colours(df: pd.DataFrame, idx: NDArray[np.intp], has_gmm: bool) -> str | NDArray[Any]:
    """Colour of each tile *idx* of *df*: its 2D GMM class when *has_gmm*, else one colour."""
    if not has_gmm:
        return _IN_FOCUS_COLOUR
    return np.where(
        df["is_blurred_gmm_2d"].to_numpy()[idx].astype(bool), _BLURRED_COLOUR, _IN_FOCUS_COLOUR
    )


def _warn_fail_lines(
    ax: Axes, warn: float, fail: float, to_y: Callable[[float], Any] = lambda v: v
) -> None:
    """Draw the WARN and the FAIL threshold at ``to_y(threshold)``; the legend shows the
    threshold."""
    ax.axhline(to_y(warn), ls="--", lw=1, color="orange", alpha=0.8, label=f"WARN = {warn}")
    ax.axhline(to_y(fail), ls="--", lw=1, color="red", alpha=0.8, label=f"FAIL = {fail}")


def plot_cross_section_concordance(
    df_grid_roi: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
    snr_thresholds: dict[str, Any],
    *,
    max_points: int,
    pdf: bool,
) -> None:
    """Cross-section concordance: image quality vs transcript SNR per tile.

    Three stacked scatter panels:
      1 – focus_score vs the transcript SNR ratio (real+1)/(neg+1)
      2 – image SNR (Otsu split, dB) vs that ratio, when image SNR is available
      3 – dapi_intensity vs neg_pct

    Only tissue tiles with transcripts are included; a tile without negative-probe
    transcripts is included too, as the pseudocount gives it a ratio (the SNR heat map
    paints the same value). Each panel draws at most *max_points* points (0 draws all).
    """
    required = {"focus_score", "snr_real_tx", "snr_neg_tx", "neg_pct", "dapi_intensity"}
    missing = required - set(df_grid_roi.columns)
    if missing:
        logger.warning("Skipping cross-section concordance plot: missing columns %s", missing)
        return

    df = df_grid_roi[df_grid_roi["overlaps_tissue"]]
    df = df[df["snr_total_tx"] > 0]
    mask = df["focus_score"].notna() & df["neg_pct"].notna() & df["dapi_intensity"].notna()
    df = df[mask].copy()
    df[SHOWN_RATIO_COLUMN] = shown_tx_snr_ratio(df)
    if len(df) < 10:
        logger.warning("Skipping cross-section concordance: too few valid tiles (%d)", len(df))
        return

    from scipy.stats import spearmanr

    _t = snr_thresholds
    has_gmm = "is_blurred_gmm_2d" in df.columns and bool(df["is_blurred_gmm_2d"].notna().any())

    fig, axes = plt.subplots(3, 1, figsize=(6, 11))
    plt.subplots_adjust(hspace=0.35)

    # focus_score vs the shown transcript SNR ratio
    ax = axes[0]
    focus_vals = df["focus_score"].to_numpy()
    snr_vals = df[SHOWN_RATIO_COLUMN].to_numpy()

    sidx = subsample_idx(np.ones(len(df), dtype=bool), max_points)
    ax.scatter(
        np.log1p(focus_vals[sidx]),
        np.log1p(snr_vals[sidx]),
        s=8,
        alpha=0.4,
        c=_gmm_colours(df, sidx, has_gmm),
        edgecolors="none",
        rasterized=True,
    )
    rho_fs, _ = spearmanr(focus_vals, snr_vals)
    ax.set_xlabel("log(1 + Focus Score)", fontsize=12)
    ax.set_ylabel(SHOWN_RATIO_AXIS_LABEL, fontsize=12)
    ax.set_title("Optical Quality vs Transcript Quality", fontsize=13)
    ax.text(
        0.05,
        0.95,
        f"Spearman ρ = {rho_fs:.3f}\nn = {len(df):,} tiles",
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.7},
    )
    ratio_warn = float(_t["ratio_warn"])
    ratio_fail = float(_t["ratio_fail"])
    _warn_fail_lines(ax, ratio_warn, ratio_fail, to_y=np.log1p)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, ls="--", alpha=0.3)

    # Image SNR (Otsu split, dB) vs the shown transcript SNR ratio
    ax = axes[1]
    rho_o = float("nan")
    n_valid_otsu = 0
    if "snr_image_otsu_db" in df.columns and df["snr_image_otsu_db"].notna().any():
        _otsu_mask = df["snr_image_otsu_db"].notna()
        n_valid_otsu = int(_otsu_mask.sum())
        if n_valid_otsu >= 10:
            otsu_db = df["snr_image_otsu_db"].to_numpy()
            sidx_o = subsample_idx(_otsu_mask.to_numpy(), max_points)
            ax.scatter(
                otsu_db[sidx_o],
                np.log1p(snr_vals[sidx_o]),
                s=8,
                alpha=0.4,
                c=_gmm_colours(df, sidx_o, has_gmm),
                edgecolors="none",
                rasterized=True,
            )
            rho_o = float(spearmanr(otsu_db[_otsu_mask], snr_vals[_otsu_mask])[0])
            ax.set_xlabel("Image SNR — Otsu split (dB)", fontsize=12)
            ax.set_ylabel(SHOWN_RATIO_AXIS_LABEL, fontsize=12)
            ax.set_title("Image SNR vs Transcript Quality", fontsize=13)
            ax.text(
                0.05,
                0.95,
                f"Spearman ρ = {rho_o:.3f}\nn = {n_valid_otsu:,} tiles",
                transform=ax.transAxes,
                fontsize=11,
                verticalalignment="top",
                bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.7},
            )
            _warn_fail_lines(ax, ratio_warn, ratio_fail, to_y=np.log1p)
            ax.legend(fontsize=9, loc="lower right")
            ax.grid(True, ls="--", alpha=0.3)
        else:
            ax.text(
                0.5,
                0.5,
                "Image SNR (Otsu) per-tile data\nunavailable (< 10 valid tiles)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
            )
            ax.set_xticks([])
            ax.set_yticks([])
    else:
        ax.text(
            0.5,
            0.5,
            "Image SNR (Otsu) per-tile data\nunavailable (SNR not computed)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # dapi_intensity vs neg_pct
    ax = axes[2]
    int_vals = df["dapi_intensity"].to_numpy()
    neg_vals = df["neg_pct"].to_numpy()

    ax.scatter(
        np.log1p(int_vals[sidx]),
        neg_vals[sidx],
        s=8,
        alpha=0.4,
        c=_gmm_colours(df, sidx, has_gmm),
        edgecolors="none",
        rasterized=True,
    )
    rho_in, _ = spearmanr(int_vals, neg_vals)
    ax.set_xlabel("log(1 + DAPI Intensity)", fontsize=12)
    ax.set_ylabel("Negative Probe Fraction", fontsize=12)
    ax.set_title("Signal Strength vs Noise Contamination", fontsize=13)
    ax.text(
        0.05,
        0.95,
        f"Spearman ρ = {rho_in:.3f}\nn = {len(df):,} tiles",
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.7},
    )
    _warn_fail_lines(ax, float(_t["neg_pct_warn"]), float(_t["neg_pct_fail"]))
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, ls="--", alpha=0.3)

    if has_gmm:
        from matplotlib.patches import Patch

        for a in axes:
            handles = a.get_legend_handles_labels()[0]
            handles.extend(
                [
                    Patch(facecolor=_IN_FOCUS_COLOUR, label="In-Focus (GMM)"),
                    Patch(facecolor=_BLURRED_COLOUR, label="Blurred (GMM)"),
                ]
            )
            a.legend(
                handles=handles,
                fontsize=8,
                loc="lower right" if a is axes[0] else "upper right",
            )

    plt.tight_layout()
    save_png_and_pdf(
        fig, figures_dir / "cross_section_concordance", dpi=200, tight_png=False, pdf=pdf
    )
    plt.close(fig)

    src_cols = [
        "roi_id",
        "focus_score",
        "dapi_intensity",
        "roi_tx_snr_ratio",
        SHOWN_RATIO_COLUMN,
        "neg_pct",
        "snr_image_otsu_db",
        "is_blurred_gmm_2d",
        "tissue_coverage",
    ]
    if figures_source_dir is not None:
        write_csv(
            df[[c for c in src_cols if c in df.columns]],
            figures_source_dir / "cross_section_concordance.csv",
            index=False,
        )
    logger.info(
        "Cross-section concordance: focus-vs-SNR ρ=%.3f, otsu-vs-SNR ρ=%.3f (n=%d), "
        "intensity-vs-neg ρ=%.3f (%d tiles)",
        rho_fs,
        rho_o,
        n_valid_otsu,
        rho_in,
        len(df),
    )


def plot_roi_focus_vs_intensity(
    df_grid_roi: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
    *,
    max_points: int,
    pdf: bool,
) -> None:
    """
    Create scatter plot showing focus score vs raw DAPI intensity for tile threshold analysis.
    Uses log scale for intensity.

    Parameters:
    -----------
    df_grid_roi : pandas DataFrame
        Grid ROI DataFrame with columns: focus_score, focus_score_norm, dapi_intensity,
        tissue_coverage, and the blur class (is_blurred_gmm_2d, else is_blurred_gmm)
    figures_dir : Path
        Directory to save figures
    figures_source_dir : Path or None
        Directory to save source data; None writes no CSV
    max_points : int
        Most points drawn; 0 draws all
    """
    intensity_col = "dapi_intensity"
    blur_col, blur_label = plotted_blur_class(df_grid_roi)

    intensity_values = df_grid_roi[intensity_col].to_numpy()
    log_intensity = np.log10(intensity_values + 1e-10)

    # Single-panel figure: normalized focus score vs log DAPI intensity,
    # coloured by the blurry/in-focus class of plotted_blur_class (2D GMM, else 1D).
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    # The scatter shows only the tissue tiles (tissue_coverage > MAJORITY_TISSUE_COVERAGE),
    # with x limits at their 1st and 99th percentiles. The CSV has all tiles.
    valid = (
        np.isfinite(log_intensity)
        & np.isfinite(df_grid_roi["focus_score_norm"].values)
        & (df_grid_roi["tissue_coverage"].to_numpy() > MAJORITY_TISSUE_COVERAGE)
    )

    if valid.sum() == 0:
        logger.warning(
            "No tissue tile with a finite DAPI intensity and focus score: "
            "the focus vs intensity scatter shows no point"
        )
        ax.text(
            0.5,
            0.5,
            "No valid data",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=14,
        )
    else:
        is_blurred = df_grid_roi[blur_col].to_numpy(dtype=bool)
        sidx = subsample_idx(valid, max_points)
        ax.scatter(
            log_intensity[sidx],
            df_grid_roi["focus_score_norm"].to_numpy()[sidx],
            alpha=0.5,
            s=10,
            c=np.where(is_blurred[sidx], "red", "blue"),
            edgecolors="none",
            rasterized=True,
        )

        _x_lo, _x_hi = np.nanpercentile(log_intensity[valid], [1, 99])
        ax.set_xlim(_x_lo - 0.1, _x_hi + 0.1)
        ax.set_ylim(
            df_grid_roi.loc[valid, "focus_score_norm"].min() - 0.5,
            df_grid_roi.loc[valid, "focus_score_norm"].max() + 0.5,
        )

        # The counts are of every tissue tile, not of the drawn subsample.
        n_valid = int(valid.sum())
        n_blurred = int(is_blurred[valid].sum())
        pct_blurred = ratio_percent(n_blurred, n_valid)
        ax.text(
            0.05,
            0.95,
            f"{blur_label} Classification\nRed: Blurred ({n_blurred:,}, {pct_blurred:.1f}%)\n"
            f"Blue: In-Focus ({n_valid - n_blurred:,}, {100 - pct_blurred:.1f}%)",
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.7},
        )
        ax.set_title(
            f"Normalized Focus Score vs Log10(Raw DAPI Intensity) ({blur_label} Classification)",
            fontsize=12,
        )

    ax.set_xlabel("log₁₀(Raw DAPI Intensity, 16-bit counts)", fontsize=12)
    ax.set_ylabel("Normalised focus score", fontsize=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=10)

    plt.subplots_adjust(left=0.13, right=0.95, top=0.88, bottom=0.18)
    save_png_and_pdf(fig, figures_dir / "roi_focus_vs_intensity", dpi=300, tight_png=False, pdf=pdf)
    plt.close(fig)

    df_scatter = df_grid_roi[
        ["focus_score", "focus_score_norm", intensity_col, "tissue_coverage", blur_col]
    ].copy()
    df_scatter["log10_intensity"] = log_intensity
    df_scatter["is_low_nuclear_texture"] = tile_low_texture(df_scatter["focus_score_norm"])
    if figures_source_dir is not None:
        write_csv(df_scatter, figures_source_dir / "roi_focus_vs_intensity.csv", index=False)

    correlation = np.corrcoef(log_intensity, df_grid_roi["focus_score_norm"])[0, 1]
    logger.info(f"  Correlation (log10(intensity) vs normalized focus score): {correlation:.4f}")


def plot_roi_focus_distribution(
    df_grid_roi: pd.DataFrame, figures_dir: Path, figures_source_dir: Path | None, *, pdf: bool
) -> None:
    """Histogram of normalized focus scores on tissue-filtered tiles, with the
    blur class of plotted_blur_class (2D GMM, else 1D) overlaid (red = blurred,
    blue = in-focus).

    Writes roi_focus_distribution_tissue.png, the .pdf too when *pdf*, and the source CSV when
    *figures_source_dir* is set. Logs and writes nothing when no tile has
    tissue_coverage above MAJORITY_TISSUE_COVERAGE.

    Parameters:
    -----------
    df_grid_roi : pandas DataFrame
        Grid ROI DataFrame with columns: focus_score, focus_score_norm,
        tissue_coverage, and the blur class (is_blurred_gmm_2d, else is_blurred_gmm).
    figures_dir : Path
        Directory to save figures.
    figures_source_dir : Path or None
        Directory to save source data; None writes no CSV.
    """
    df_in = df_grid_roi[df_grid_roi["tissue_coverage"] > MAJORITY_TISSUE_COVERAGE]
    if len(df_in) == 0:
        logger.info(
            f"  No tissue tiles (tissue_coverage > {MAJORITY_TISSUE_COVERAGE}); "
            "skipping focus score distribution."
        )
        return

    save_stem = "roi_focus_distribution_tissue"
    fig, ax = plt.subplots(figsize=(7, 4))

    blur_col, blur_label = plotted_blur_class(df_in)
    blurred = df_in[df_in[blur_col]]
    in_focus = df_in[~df_in[blur_col]]

    ax.hist(
        [blurred["focus_score_norm"], in_focus["focus_score_norm"]],
        bins=50,
        alpha=0.7,
        edgecolor="black",
        color=["red", "blue"],
        label=["Blurred", "In-Focus"],
        stacked=False,
    )

    ax.set_xlabel("Focus Score (Normalized)", fontsize=12)
    ax.set_ylabel("Number of tiles", fontsize=12)
    ax.set_title(
        f"Distribution of Normalized Focus Scores ({blur_label} Classification)",
        fontsize=12,
    )
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.7)

    mean_norm = df_in["focus_score_norm"].mean()
    median_norm = df_in["focus_score_norm"].median()
    pct_blurred = ratio_percent(len(blurred), len(df_in))
    ax.text(
        0.95,
        0.95,
        f"Mean: {mean_norm:.4f}\nMedian: {median_norm:.4f}\nBlurred: {pct_blurred:.1f}%\n"
        f"n = {len(df_in):,} tiles",
        transform=ax.transAxes,
        verticalalignment="top",
        horizontalalignment="right",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.7},
        fontsize=10,
    )

    plt.subplots_adjust(left=0.13, right=0.95, top=0.88, bottom=0.18)
    save_png_and_pdf(fig, figures_dir / save_stem, dpi=300, tight_png=False, pdf=pdf)
    plt.close(fig)

    # Source CSV mirrors the rendered subset.
    df_dist = df_in[["focus_score", "focus_score_norm", blur_col]].copy()
    df_dist["is_low_nuclear_texture"] = tile_low_texture(df_dist["focus_score_norm"])
    if figures_source_dir is not None:
        write_csv(df_dist, figures_source_dir / f"{save_stem}.csv", index=False)

    logger.info("  Focus score distribution summary (tissue tiles):")
    logger.info(f"    Normalized focus score - Mean: {mean_norm:.4f}, Median: {median_norm:.4f}")
    logger.info(f"    Tiles blurred: {len(blurred)} ({pct_blurred:.1f}%)")
    logger.info(f"    Tiles in-focus: {len(in_focus)} ({100 - pct_blurred:.1f}%)")


def generate_roi_figures(
    data: dict[str, Any],
    small0: NDArray[Any],
    small1: NDArray[Any] | None,
    small2: NDArray[Any] | None,
    holes: NDArray[Any],
    dense_intensity_regions: NDArray[Any],
    df_grid_roi: pd.DataFrame,
    df_roi_intensities: pd.DataFrame,
    intensity_stats: dict[str, Any],
    focus_maps: dict[str, Any] | None = None,
    focus_heatmap: NDArray[np.floating[Any]] | None = None,
    *,
    full_outputs: bool,
    multistain_whole_sample: NDArray[Any] | None,
    multistain_distance_map: NDArray[np.floating[Any]] | None,
    multistain_distance_map2: NDArray[np.floating[Any]] | None,
    min_tissue_coverage: float,
    snr_thresholds: dict[str, Any],
    max_scatter_points: int,
) -> None:
    """
    Generate the cell-independent tile figures in forked child processes.

    Parameters:
    -----------
    data : dict
        Dictionary with 'figures_dir' key
    small0, small1, small2 : numpy.ndarray
        Downsampled morphology images
    holes, dense_intensity_regions : numpy.ndarray
        Tissue masks
    df_grid_roi : pandas DataFrame
        Grid ROI focus scores
    df_roi_intensities : pandas DataFrame
        Tile intensity measurements
    intensity_stats : dict
        Intensity quality assessment statistics
    focus_maps : dict, optional
        Focus map arrays for heatmap overlay
    focus_heatmap : numpy.ndarray, optional
        Down-sampled DAPI focus map; used before *focus_maps*
    full_outputs : bool
        Also draw the PDFs and the two single distance maps (the report embeds neither)
        and write the data of each plot as CSV under ``figures_source/``
    multistain_whole_sample : numpy.ndarray
        Tissue mask of all available stains; the distance and mask figures draw it
    multistain_distance_map, multistain_distance_map2 : numpy.ndarray
        Distance maps (edge and holes) of the all-stain tissue mask, as the edge and
        hole metrics of save_roi_qc_metrics use them
    min_tissue_coverage : float
        The tissue gate of the blur rule (``min_tissue_coverage_for_intensity_qc``)
    snr_thresholds : dict
        YAML ``snr.roi_tx`` block for SNR heatmap threshold lines
    max_scatter_points : int
        Most points drawn per scatter figure; 0 draws all

    Raises:
    -------
    BundleError
        ``experiment.xenium`` of ``data["xenium_bundle_dir"]`` has no pixel size; the
        distance figures need it for their µm scales. Or *small1* or *small2* is None:
        the morphology overview draws the boundary and interior channels.
    ValueError
        An all-stain mask or distance map is None while the boundary and interior
        channels are present (``generate_tissue_mask`` makes them from those channels).
    """
    pixel_size_um = require_xenium_pixel_size_um(data["xenium_bundle_dir"])
    if small1 is None or small2 is None:
        raise BundleError(
            f"{data['xenium_bundle_dir']}: the morphology overview needs the boundary and "
            "interior stain channels; the morphology image has only "
            f"{1 + (small1 is not None) + (small2 is not None)} channel(s)"
        )
    if (
        multistain_whole_sample is None
        or multistain_distance_map is None
        or multistain_distance_map2 is None
    ):
        raise ValueError(
            f"{data['xenium_bundle_dir']}: the boundary and interior channels are present, "
            "but the all-stain tissue mask or one of its distance maps is None"
        )
    figures_dir = data["figures_dir"]
    figures_source_dir = (figures_dir / "figures_source") if full_outputs else None
    if figures_source_dir is not None:
        figures_source_dir.mkdir(parents=True, exist_ok=True)
    pdf = full_outputs

    # The report embeds the combined distance figure, not the two single ones.
    tasks: list[Callable[[], Any]] = []
    if full_outputs:
        tasks += [
            functools.partial(
                plot_distance_map_edge,
                tissue_mask=multistain_whole_sample,
                distance_map=multistain_distance_map,
                pixel_size_um=pixel_size_um,
                figures_dir=figures_dir,
                figures_source_dir=figures_source_dir,
                pdf=pdf,
            ),
            functools.partial(
                plot_distance_map_holes,
                tissue_mask=multistain_whole_sample,
                distance_map2=multistain_distance_map2,
                pixel_size_um=pixel_size_um,
                figures_dir=figures_dir,
                figures_source_dir=figures_source_dir,
                pdf=pdf,
            ),
        ]
    tasks += [
        functools.partial(
            plot_distance_maps,
            tissue_mask=multistain_whole_sample,
            distance_map=multistain_distance_map,
            distance_map2=multistain_distance_map2,
            pixel_size_um=pixel_size_um,
            figures_dir=figures_dir,
            pdf=pdf,
        ),
        functools.partial(
            plot_morphology_overview,
            dense_intensity_regions=dense_intensity_regions,
            figures_dir=figures_dir,
            figures_source_dir=figures_source_dir,
            small0=small0,
            small1=small1,
            small2=small2,
            pdf=pdf,
        ),
        functools.partial(
            plot_imageqc_masks,
            dense_intensity_regions=dense_intensity_regions,
            figures_dir=figures_dir,
            figures_source_dir=figures_source_dir,
            holes=holes,
            multistain_whole_sample=multistain_whole_sample,
            small0=small0,
            pdf=pdf,
        ),
        functools.partial(
            plot_grid_roi_focus_heatmap,
            df_grid_roi,
            small0,
            figures_dir,
            figures_source_dir,
            focus_maps=focus_maps,
            focus_heatmap=focus_heatmap,
            min_tissue_coverage=min_tissue_coverage,
        ),
        functools.partial(
            plot_roi_focus_vs_intensity,
            df_grid_roi,
            figures_dir,
            figures_source_dir,
            max_points=max_scatter_points,
            pdf=pdf,
        ),
        functools.partial(
            plot_roi_focus_distribution, df_grid_roi, figures_dir, figures_source_dir, pdf=pdf
        ),
        functools.partial(
            plot_intensity_assessment,
            df_roi_intensities,
            intensity_stats,
            small0,
            figures_dir,
            figures_source_dir,
            pdf=pdf,
        ),
    ]
    if "neg_pct" in df_grid_roi.columns:
        tasks.append(
            functools.partial(
                plot_snr_roi_heatmap,
                df_grid_roi,
                small0,
                figures_dir,
                figures_source_dir,
                snr_thresholds=snr_thresholds,
            )
        )
    else:
        logger.info("Skipping SNR heatmap: no SNR columns in df_grid_roi")
    if "roi_tx_snr_ratio" in df_grid_roi.columns:
        tasks.append(
            functools.partial(
                plot_cross_section_concordance,
                df_grid_roi,
                figures_dir,
                figures_source_dir,
                snr_thresholds=snr_thresholds,
                max_points=max_scatter_points,
                pdf=pdf,
            )
        )
    else:
        logger.info("Skipping concordance plot: no SNR columns in df_grid_roi")

    run_figure_pool(tasks, phase="tile-based figures")

    logger.info("All tile-based figures generated successfully!")
    logger.info(f"Saved figures to {figures_dir}")
    if figures_source_dir is not None:
        logger.info(f"Saved source data to {figures_source_dir}")
