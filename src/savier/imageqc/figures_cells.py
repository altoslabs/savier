"""Cell figures and the driver that renders them."""

from __future__ import annotations

import functools
import logging
import shutil
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.container import BarContainer

from savier.figures import save_figure
from savier.imageqc.plotting import (
    SLIDE_PANEL_WIDTH,
    density_scatter,
    run_figure_pool,
    slide_panel_height,
)
from savier.writing import atomic_path, write_csv

logger = logging.getLogger(__name__)


#: Half-width of the linear part of both symlog axes of the GMM focus vs transcripts
#: scatter: one transcript, and one IQR of the focus score.
GMM_SCATTER_LINTHRESH = 1.0

#: Column of the cell cluster labels that the proportion figures group by.
CLUSTER_COLUMN = "Cluster_kmeans10"

#: Bar colours of the proportion figures: the flagged class (red, bottom), then the
#: other class (blue, top).
_PROPORTION_COLOURS = ["#d62728", "#1f77b4"]


def _record(written: list[Path], path: Path) -> Path:
    """Append ``path`` to ``written`` and return it."""
    written.append(path)
    return path


def _plot_stacked_proportions(
    df_temp: pd.DataFrame,
    category_col: str,
    categories: list[str],
    title: str,
    figures_dir: Path,
    figures_source_dir: Path | None,
    stem: str,
) -> list[Path]:
    """Stacked bar plot of the percentage of the cells of each cluster in each of the
    two *categories* of *category_col*; the CSV holds the counts.

    Logs the counts and the percentages. Returns the files written.
    """
    written: list[Path] = []
    proportions = df_temp.groupby([CLUSTER_COLUMN, category_col]).size().unstack(fill_value=0)
    proportions = proportions.div(proportions.sum(axis=1), axis=0) * 100
    # pandas stacks the columns from the bottom up and gives the colours in column order.
    # A class without cells is a column of zeros.
    proportions = proportions.reindex(columns=categories, fill_value=0)
    proportions.plot(kind="bar", stacked=True, color=_PROPORTION_COLOURS, figsize=(12, 6))
    fig = plt.gcf()

    plt.title(title, fontsize=14, pad=20)
    plt.xlabel(CLUSTER_COLUMN, fontsize=12)
    plt.ylabel("Percentage of Cells", fontsize=12)

    plt.xticks(rotation=45, ha="right")

    for c in plt.gca().containers:
        plt.gca().bar_label(cast(BarContainer, c), fmt="%.1f%%", label_type="center")

    plt.grid(True, axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()

    save_figure(fig, _record(written, figures_dir / f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    counts = df_temp.groupby([CLUSTER_COLUMN, category_col]).size()
    if figures_source_dir is not None:
        write_csv(
            counts.reset_index(name="count"),
            _record(written, figures_source_dir / f"{stem}.csv"),
            index=False,
        )

    summary_stats = counts.unstack(fill_value=0)
    logger.info(f"Count of cells by {category_col}:")
    logger.info(summary_stats)
    logger.info(f"Percentage of cells by {category_col}:")
    logger.info(summary_stats.div(summary_stats.sum(axis=1), axis=0) * 100)
    return written


def plot_nuclear_texture_proportions(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
    texture_threshold: float,
) -> list[Path]:
    """
    Create a stacked bar plot showing proportion of cells with high and low nuclear texture
    per cluster.

    Parameters:
    -----------
    new_df : pandas DataFrame
        DataFrame containing CCFS_DAPI and the CLUSTER_COLUMN column
    figures_dir : Path
        Directory of the PNG
    figures_source_dir : Path or None
        Directory of the source CSV; None writes no CSV
    texture_threshold : float
        Threshold to classify cells as high/low nuclear texture
    """
    df_temp = new_df.copy()
    # CCFS_DAPI <= threshold is low nuclear texture quality; above it is high.
    df_temp["texture_category"] = np.where(
        df_temp["CCFS_DAPI"] <= texture_threshold, "Low Quality", "High Quality"
    )
    logger.info("Summary statistics by cluster:")
    return _plot_stacked_proportions(
        df_temp,
        "texture_category",
        ["Low Quality", "High Quality"],
        f"Proportion of Cells by Nuclear Texture Quality (Threshold: {texture_threshold})",
        figures_dir,
        figures_source_dir,
        "nuclear_texture_proportions",
    )


def plot_tile_blur_proportions_roi(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
    *,
    roi_threshold: float,
    intensity_threshold: float,
) -> list[Path]:
    """
    Create a stacked bar plot showing proportion of cells with high and low tile-based blur
    scores per cluster. Uses GMM 2D classification if available, otherwise falls back to
    threshold-based method.

    Parameters:
    -----------
    new_df : pandas DataFrame
        DataFrame containing is_blurred_roi (or is_blurred_gmm_2d_roi), and the
        CLUSTER_COLUMN column
    figures_dir : Path
        Directory of the PNG
    figures_source_dir : Path or None
        Directory of the source CSV; None writes no CSV
    roi_threshold : float
        Raw focus-score threshold of is_blurred_roi; shown in the title when GMM 2D is not available
    intensity_threshold : float
        Tile intensity threshold of is_blurred_roi; shown in the title when GMM 2D is not available
    """
    has_gmm_2d = "is_blurred_gmm_2d_roi" in new_df.columns
    has_threshold = "is_blurred_roi" in new_df.columns

    if not has_gmm_2d and not has_threshold:
        logger.warning(
            "Warning: Tile-based blur scores not available. "
            "Skipping tile blur score proportions plot."
        )
        return []

    df_temp = new_df.copy()

    if has_gmm_2d:
        df_temp["blur_category"] = np.where(df_temp["is_blurred_gmm_2d_roi"], "Blurred", "In Focus")
        method_name = "2D GMM"
        title = "Proportion of Cells by Tile-based Blur Score (2D GMM Classification)"
    else:
        df_temp["blur_category"] = np.where(df_temp["is_blurred_roi"], "Blurred", "In Focus")
        method_name = "Threshold"
        title = (
            "Proportion of Cells by Tile-based Blur Score\n"
            f"(Raw score threshold: {roi_threshold:.2f}, "
            f"Intensity threshold: {intensity_threshold})"
        )

    logger.info(f"Summary statistics by cluster (tile-based, {method_name}):")
    return _plot_stacked_proportions(
        df_temp,
        "blur_category",
        ["Blurred", "In Focus"],
        title,
        figures_dir,
        figures_source_dir,
        "tile_blur_proportions_roi",
    )


def plot_tile_focus_gmm_spatial(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
) -> list[Path]:
    """Single-panel spatial map of tile-based focus, coloured by GMM 2D blur
    classification (red = blurred, blue = in-focus). Falls back to RFSnorm
    viridis colormap when GMM 2D classification is unavailable.
    """
    written: list[Path] = []
    if "DAPI_RFSnorm_roi" not in new_df.columns:
        logger.warning("No DAPI_RFSnorm_roi — skipping tile-focus GMM spatial plot")
        return written

    has_gmm_2d = "is_blurred_gmm_2d_roi" in new_df.columns
    valid_mask = new_df["DAPI_RFSnorm_roi"].notna()
    if valid_mask.sum() == 0:
        logger.warning("No valid DAPI_RFSnorm_roi values — skipping tile-focus GMM spatial plot")
        return written

    # Figure size follows the slide aspect ratio.
    _x = new_df.loc[valid_mask, "x"]
    _y = new_df.loc[valid_mask, "y"]
    panel_height = slide_panel_height(float(_y.max() - _y.min()), float(_x.max() - _x.min()))
    fig, ax = plt.subplots(1, 1, figsize=(SLIDE_PANEL_WIDTH, panel_height))
    if has_gmm_2d:
        gmm_valid = valid_mask & new_df["is_blurred_gmm_2d_roi"].notna()
        if gmm_valid.sum() > 0:
            colors = [
                "red" if blurred else "blue"
                for blurred in new_df.loc[gmm_valid, "is_blurred_gmm_2d_roi"]
            ]
            ax.scatter(
                new_df.loc[gmm_valid, "x"],
                -new_df.loc[gmm_valid, "y"],
                s=0.1,
                c=colors,
                rasterized=True,
            )
            ax.set_title(
                "Focus score, coloured by GMM 2D blur classification\n"
                "(red = blurred, blue = in focus)",
                fontsize=12,
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No valid GMM 2D classification data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=14,
            )
    else:
        roi_values = new_df.loc[valid_mask, "DAPI_RFSnorm_roi"]
        scatter = ax.scatter(
            new_df.loc[valid_mask, "x"],
            -new_df.loc[valid_mask, "y"],
            s=0.1,
            c=roi_values,
            cmap="viridis",
            rasterized=True,
        )
        ax.set_title("Focus score (DAPI_RFSnorm_roi)", fontsize=12)
        plt.colorbar(scatter, ax=ax, label="DAPI_RFSnorm_roi")
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    plt.tight_layout()
    save_figure(
        fig,
        _record(written, figures_dir / "tile_focus_gmm_spatial.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    src_cols = ["x", "y", "DAPI_RFSnorm_roi"]
    if has_gmm_2d:
        src_cols.append("is_blurred_gmm_2d_roi")
    src = new_df[[c for c in src_cols if c in new_df.columns]].dropna(subset=["DAPI_RFSnorm_roi"])
    if figures_source_dir is not None:
        write_csv(
            src, _record(written, figures_source_dir / "tile_focus_gmm_spatial.csv"), index=False
        )
    return written


def plot_cell_flagged_maps_combined(new_df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Two-panel spatial map combining the nuclear texture flagged and
    blurriness flagged cell views. Left panel mirrors the standalone
    ccfs_thresholded.png; right panel mirrors the standalone
    tile_focus_gmm_spatial.png. Both panels share the sample's coordinate system.
    """
    written: list[Path] = []
    needed = ("is_low_nuclear_texture", "is_blurred_gmm_2d_roi")
    if all(c not in new_df.columns for c in needed):
        logger.warning(
            "No nuclear texture or blurry-(GMM) columns — skipping combined cell-flagged maps"
        )
        return written

    if "x" not in new_df.columns or "y" not in new_df.columns:
        logger.warning("No x / y coordinates — skipping combined cell-flagged maps")
        return written

    _x = new_df["x"].dropna()
    _y = new_df["y"].dropna()
    if len(_x) == 0 or len(_y) == 0:
        logger.warning("Empty x / y — skipping combined cell-flagged maps")
        return written

    # A slide without extent on an axis counts as 1 wide on it.
    _x_range = float(_x.max() - _x.min()) if _x.max() > _x.min() else 1.0
    _y_range = float(_y.max() - _y.min()) if _y.max() > _y.min() else 1.0
    panel_height = slide_panel_height(_y_range, _x_range)
    fig, axes = plt.subplots(1, 2, figsize=(2 * SLIDE_PANEL_WIDTH + 2, panel_height))

    # Left panel: nuclear texture-flagged
    ax = axes[0]
    if "is_low_nuclear_texture" in new_df.columns:
        _mask_low = new_df["is_low_nuclear_texture"].fillna(False).astype(bool)
        _high = new_df[~_mask_low]
        _low = new_df[_mask_low]
        if len(_high) > 0:
            ax.scatter(_high["x"], -_high["y"], s=0.1, color="#64B5F6", rasterized=True)
        if len(_low) > 0:
            ax.scatter(_low["x"], -_low["y"], s=0.5, color="red", rasterized=True)
    ax.set_title(
        "Spatial distribution of low nuclear texture cells\n"
        "(red = low nuclear texture, blue = high)",
        fontsize=14,
    )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for _spine in ax.spines.values():
        _spine.set_edgecolor("black")
        _spine.set_linewidth(1.2)

    # Right panel: blurriness-flagged (cells take the GMM class of their tile)
    ax = axes[1]
    if "is_blurred_gmm_2d_roi" in new_df.columns:
        _valid_mask = new_df["is_blurred_gmm_2d_roi"].notna()
        if _valid_mask.any():
            _valid_df = new_df.loc[_valid_mask]
            _blur_mask = _valid_df["is_blurred_gmm_2d_roi"].astype(bool)
            _in_focus = _valid_df[~_blur_mask]
            _blurred = _valid_df[_blur_mask]
            if len(_in_focus) > 0:
                ax.scatter(
                    _in_focus["x"],
                    -_in_focus["y"],
                    s=0.1,
                    color="#64B5F6",
                    rasterized=True,
                )
            if len(_blurred) > 0:
                ax.scatter(_blurred["x"], -_blurred["y"], s=0.1, color="red", rasterized=True)
    ax.set_title(
        "Spatial distribution of blurry cells\n(red = blurred, blue = in focus)",
        fontsize=14,
    )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for _spine in ax.spines.values():
        _spine.set_edgecolor("black")
        _spine.set_linewidth(1.2)

    plt.tight_layout()
    save_figure(
        fig, _record(written, figures_dir / "cell_flagged_maps.png"), dpi=300, bbox_inches="tight"
    )
    plt.close(fig)
    return written


def plot_intensity_transcript_correlation(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
) -> list[Path]:
    """Spearman correlation heatmap between per-cell quality metrics and
    transcript counts.

    Includes six per-cell variables: nuclear texture (CCFS_DAPI), focus
    score (tile-level, propagated to cell), three channel intensities
    (DAPI / Boundary / IntRNA), and transcript counts.

    Saves `intensity_transcript_correlation.png` in *figures_dir*, and the source CSV
    when *figures_source_dir* is set.
    Logs a warning and skips the figure when fewer than 2 of the input columns, or fewer
    than 30 cells with all of them, are available.
    """
    written: list[Path] = []
    # All columns come from the one cell-aligned frame, so row N is the same cell in
    # every series.
    cols = {}
    # Order: image-quality metrics, stain intensities, transcript counts.
    if "CCFS_DAPI" in new_df.columns:
        cols["Nuclear texture"] = new_df["CCFS_DAPI"]
    if "DAPI_RFSnorm_roi" in new_df.columns:
        cols["Focus score"] = new_df["DAPI_RFSnorm_roi"]
    if "mean_intensity" in new_df.columns:
        cols["DAPI"] = new_df["mean_intensity"]
    if "mean_intensity_Boundary" in new_df.columns:
        cols["Boundary"] = new_df["mean_intensity_Boundary"]
    if "mean_intensity_IntRNA" in new_df.columns:
        cols["IntRNA"] = new_df["mean_intensity_IntRNA"]
    if "transcript_counts" in new_df.columns:
        cols["transcripts"] = new_df["transcript_counts"]

    if len(cols) < 2:
        logger.warning(
            "Fewer than 2 quality / transcript columns available — skipping "
            "per-cell correlation heatmap."
        )
        return written

    df_corr_input = pd.DataFrame(cols).dropna()
    if len(df_corr_input) < 30:
        logger.warning(
            "Fewer than 30 cells with all quality / transcript columns — "
            "skipping per-cell correlation heatmap (rho unstable)."
        )
        return written

    corr_matrix = df_corr_input.corr(method="spearman")

    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        cbar_kws={"label": "Spearman ρ", "shrink": 0.8},
        ax=ax,
        linewidths=0.5,
        linecolor="white",
    )
    ax.set_title(
        "Per-cell quality metrics vs transcript count correlation "
        f"(Spearman ρ; n={len(df_corr_input):,} cells)",
        fontsize=12,
    )
    plt.tight_layout()
    save_figure(
        fig,
        _record(written, figures_dir / "intensity_transcript_correlation.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    if figures_source_dir is not None:
        write_csv(
            df_corr_input,
            _record(written, figures_source_dir / "intensity_transcript_correlation.csv"),
            index=False,
        )
    return written


def plot_per_cell_intensity_vs_transcripts(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
    *,
    max_points: int,
) -> list[Path]:
    """Per-cell mean intensity (DAPI / Boundary / IntRNA) vs transcript counts.

    Three separate scatter plots, on log scales.

    Skips a channel when its intensity column is missing.

    Parameters
    ----------
    new_df : pandas.DataFrame
        Per-cell DataFrame; expected columns: `transcript_counts`,
        `mean_intensity`, `mean_intensity_Boundary`, `mean_intensity_IntRNA`.
    figures_dir : Path
        Directory of the PNGs
    figures_source_dir : Path or None
        Directory of the source CSVs; None writes no CSV
    max_points : int
        Most points drawn per plot; 0 draws all
    """
    written: list[Path] = []
    channels = [
        ("DAPI", "mean_intensity"),
        ("Boundary", "mean_intensity_Boundary"),
        ("IntRNA", "mean_intensity_IntRNA"),
    ]

    for ch_label, col in channels:
        if col not in new_df.columns:
            logger.warning(
                f"Column {col!r} not in per-cell DataFrame — "
                f"skipping {ch_label} intensity vs transcripts scatter."
            )
            continue

        _valid = new_df[[col, "transcript_counts"]].dropna()
        if len(_valid) == 0:
            logger.warning(
                f"No valid (non-NaN) cells for {ch_label} intensity vs transcripts — skipping."
            )
            continue

        fig = plt.figure(figsize=(12, 6))
        ax = plt.gca()
        x_vals = _valid["transcript_counts"].to_numpy().astype(np.float64)
        y_vals = _valid[col].to_numpy().astype(np.float64)

        density_scatter(ax, x_vals, y_vals, max_points, name=f"{ch_label} intensity vs transcripts")

        plt.title(
            f"Per-cell {ch_label} mean intensity vs transcript count (log scale)",
            fontsize=14,
            pad=20,
        )
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Transcript counts (log scale)", fontsize=12)
        plt.ylabel(f"{ch_label} mean intensity (16-bit counts, log scale)", fontsize=12)

        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()

        fname = f"{ch_label.lower()}_intensity_vs_transcripts_log"
        save_figure(
            fig, _record(written, figures_dir / f"{fname}.png"), dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

        if figures_source_dir is not None:
            write_csv(_valid, _record(written, figures_source_dir / f"{fname}.csv"), index=False)

        logger.info(
            f"Saved {fname}.png (n={len(_valid):,}, median intensity={_valid[col].median():.0f})"
        )
    return written


def plot_gmm_focus_vs_transcripts(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
) -> list[Path]:
    """Scatter plot of tile-level GMM focus score vs transcript counts, coloured by blur class.

    Uses the normalised tile focus score (DAPI_RFSnorm_roi) propagated to cells,
    with points coloured by GMM blur classification. Logs a warning and writes nothing
    when no cell has a value in every column.
    """
    written: list[Path] = []
    focus_col = "DAPI_RFSnorm_roi"
    tx_col = "transcript_counts"
    gmm_col = "is_blurred_gmm_2d_roi"

    if focus_col not in new_df.columns or tx_col not in new_df.columns:
        logger.warning(
            "Missing %s or %s — skipping GMM focus vs transcripts plot.",
            focus_col,
            tx_col,
        )
        return written

    df = new_df[[tx_col, focus_col] + ([gmm_col] if gmm_col in new_df.columns else [])].dropna()
    if df.empty:
        logger.warning(
            "No cell with a value in every column of %s — skipping GMM focus vs transcripts plot.",
            list(df.columns),
        )
        return written

    has_gmm = gmm_col in df.columns
    fig, ax = plt.subplots(figsize=(12, 6))

    if has_gmm:
        sharp = df[~df[gmm_col].astype(bool)]
        blurred = df[df[gmm_col].astype(bool)]
        ax.scatter(
            sharp[tx_col],
            sharp[focus_col],
            alpha=0.3,
            s=8,
            color="#1f77b4",
            label=f"In Focus ({len(sharp):,})",
            rasterized=True,
        )
        ax.scatter(
            blurred[tx_col],
            blurred[focus_col],
            alpha=0.3,
            s=8,
            color="#d62728",
            label=f"Blurred ({len(blurred):,})",
            rasterized=True,
        )
        ax.legend(fontsize=10)
    else:
        ax.scatter(df[tx_col], df[focus_col], alpha=0.3, s=8, rasterized=True)

    # symlog: DAPI_RFSnorm_roi is median-centred and IQR-scaled, so it can be 0
    # or negative, and a cell can have 0 transcripts.
    ax.set_xscale("symlog", linthresh=GMM_SCATTER_LINTHRESH)
    ax.set_yscale("symlog", linthresh=GMM_SCATTER_LINTHRESH)
    ax.set_xlabel("Transcript Counts (symlog scale)", fontsize=12)
    ax.set_ylabel("Tile Focus Score (DAPI_RFSnorm_roi, symlog scale)", fontsize=12)
    ax.set_title("GMM Tile Focus Score vs Transcript Counts", fontsize=14, pad=20)
    ax.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    save_figure(
        fig,
        _record(written, figures_dir / "gmm_focus_vs_transcripts.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    if figures_source_dir is not None:
        src_cols = [tx_col, focus_col]
        if has_gmm:
            src_cols.append(gmm_col)
        write_csv(
            df[src_cols],
            _record(written, figures_source_dir / "gmm_focus_vs_transcripts.csv"),
            index=False,
        )

    logger.info("GMM focus vs transcripts: %d cells plotted.", len(df))
    return written


def generate_cell_figures(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
    *,
    roi_threshold: float,
    roi_intensity_threshold: float,
    ccfs_low_texture_threshold: float,
    max_scatter_points: int,
    full_outputs: bool,
) -> list[Path]:
    """
    Generate the cell figures of the merged table in forked child processes.

    Parameters:
    -----------
    new_df : pandas DataFrame
        Merged DataFrame with cell data and ROI mappings
    figures_dir : Path
        Directory to save figures
    figures_source_dir : Path or None
        Directory to save source data; None writes no CSV
    roi_threshold : float
        Tile raw focus-score blur threshold, for display
    roi_intensity_threshold : float
        Tile intensity threshold, for display
    ccfs_low_texture_threshold : float
        CCFS_DAPI threshold at or below which a cell has low nuclear texture
    max_scatter_points : int
        Most points drawn per scatter figure; 0 draws all
    full_outputs : bool
        Also draw the spatial GMM focus map, which the report does not embed

    Returns:
    --------
    list of Path
        The files written: the figures, and their tables when figures_source_dir is set
    """
    if figures_source_dir is not None:
        figures_source_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating cell-based figures...")

    tasks = [
        functools.partial(
            plot_nuclear_texture_proportions,
            new_df,
            figures_dir,
            figures_source_dir,
            texture_threshold=ccfs_low_texture_threshold,
        ),
        functools.partial(
            plot_tile_blur_proportions_roi,
            new_df,
            figures_dir,
            figures_source_dir,
            roi_threshold=roi_threshold,
            intensity_threshold=roi_intensity_threshold,
        ),
        functools.partial(plot_gmm_focus_vs_transcripts, new_df, figures_dir, figures_source_dir),
        functools.partial(plot_cell_flagged_maps_combined, new_df, figures_dir),
        functools.partial(
            plot_intensity_transcript_correlation, new_df, figures_dir, figures_source_dir
        ),
        functools.partial(
            plot_per_cell_intensity_vs_transcripts,
            new_df,
            figures_dir,
            figures_source_dir,
            max_points=max_scatter_points,
        ),
    ]
    if full_outputs:
        tasks.insert(
            3,
            functools.partial(plot_tile_focus_gmm_spatial, new_df, figures_dir, figures_source_dir),
        )

    written = [
        path for paths in run_figure_pool(tasks, phase="cell-based figures") for path in paths
    ]

    logger.info("All cell-based figures generated successfully!")
    return written


def copy_figures(paths: list[Path], source_dir: Path, target_dir: Path) -> None:
    """Copy ``paths``, files under ``source_dir``, to the same relative paths under
    ``target_dir``."""
    for path in paths:
        target = target_dir / path.relative_to(source_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(target) as temporary:
            shutil.copyfile(path, temporary)
