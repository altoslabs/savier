"""Whole-sample figures and the driver that renders them."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from savier.figures import save_figure
from savier.imageqc.plotting import (
    SLIDE_PANEL_WIDTH,
    density_scatter,
    run_figure_pool,
    slide_panel_height,
    subsample_idx,
)
from savier.writing import write_csv

logger = logging.getLogger(__name__)


def plot_ccfs_thresholded(
    *,
    figures_dir: Path,
    figures_source_dir: Path | None,
    myData: pd.DataFrame,
    max_scatter_points: int,
) -> None:
    """Map of the high (grey) and the low (red) nuclear texture cells.

    Each class is capped on its own at *max_scatter_points* cells (0 draws all), so the
    map draws up to twice that number. The CSV holds every cell.
    """
    highC = myData[myData["is_high_nuclear_texture"]]
    lowC = myData[myData["is_low_nuclear_texture"]]
    idx7h = subsample_idx(np.ones(len(highC), dtype=bool), max_scatter_points)
    idx7l = subsample_idx(np.ones(len(lowC), dtype=bool), max_scatter_points)
    # Figure size follows the slide aspect ratio, computed from the full myData
    # coordinate range.
    _x = myData["centroid-1"]
    _y = myData["centroid-0"]
    _x_range = float(_x.max() - _x.min()) if len(_x) else 1.0
    _y_range = float(_y.max() - _y.min()) if len(_y) else 1.0
    fig, ax = plt.subplots(
        1, 1, figsize=(SLIDE_PANEL_WIDTH, slide_panel_height(_y_range, _x_range))
    )
    ax.scatter(
        highC["centroid-1"].iloc[idx7h],
        -highC["centroid-0"].iloc[idx7h],
        s=0.1,
        color="#999999",
        rasterized=True,
    )
    ax.scatter(
        lowC["centroid-1"].iloc[idx7l],
        -lowC["centroid-0"].iloc[idx7l],
        s=0.1,
        color="red",
        rasterized=True,
    )
    ax.set_title("Thresholded CCFS (red = low nuclear texture cells)")
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    plt.tight_layout()
    save_figure(fig, figures_dir / "ccfs_thresholded.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    df_ccfs_thresholded = pd.DataFrame(
        {
            "centroid-1": myData["centroid-1"],
            "centroid-0": myData["centroid-0"],
            "CCFS_DAPI": myData["CCFS_DAPI"],
            "is_low_nuclear_texture": myData["is_low_nuclear_texture"],
        }
    )
    if figures_source_dir is not None:
        write_csv(df_ccfs_thresholded, figures_source_dir / "ccfs_thresholded.csv", index=False)


def plot_nuclear_texture_vs_transcripts(
    new_df: pd.DataFrame,
    figures_dir: Path,
    figures_source_dir: Path | None,
    *,
    ccfs_low_texture_threshold: float,
    max_points: int,
) -> list[Path]:
    """
    Create a scatter plot of nuclear texture scores (CCFS_DAPI) vs transcript counts,
    on log scales.

    Logs a warning and writes nothing when no cell has both values.

    Parameters:
    -----------
    new_df : pandas DataFrame
        DataFrame containing CCFS_DAPI and transcript_counts columns
    figures_dir : Path
        Directory of the PNG
    figures_source_dir : Path or None
        Directory of the source CSV; None writes no CSV
    ccfs_low_texture_threshold : float
        CCFS_DAPI value of the low-texture threshold line
    max_points : int
        Most points drawn; 0 draws all

    Returns:
    --------
    list of Path
        The files written
    """
    _valid = new_df[["transcript_counts", "CCFS_DAPI"]].dropna()
    if len(_valid) == 0:
        logger.warning("No valid (non-NaN) cells for nuclear texture vs transcripts — skipping.")
        return []

    fig = plt.figure(figsize=(12, 6))
    ax = plt.gca()

    x_vals = _valid["transcript_counts"].to_numpy().astype(np.float64)
    y_vals = _valid["CCFS_DAPI"].to_numpy().astype(np.float64)

    density_scatter(ax, x_vals, y_vals, max_points, name="nuclear texture vs transcripts")

    plt.axhline(
        y=ccfs_low_texture_threshold,
        color="red",
        linestyle="--",
        alpha=0.5,
        label=f"Low Texture Threshold ({ccfs_low_texture_threshold})",
    )

    plt.title("Per-cell nuclear texture score vs transcript count (log scale)", fontsize=14, pad=20)
    plt.xscale("log")
    plt.xlabel("Transcript Counts (log scale)", fontsize=12)
    plt.yscale("log")
    plt.ylabel("CCFS_DAPI (Nuclear Texture Score) (log scale)", fontsize=12)

    plt.grid(True, linestyle="--", alpha=0.7)

    plt.legend()

    plt.tight_layout()

    png = figures_dir / "nuclear_texture_vs_transcripts_log.png"
    save_figure(fig, png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    written = [png]

    if figures_source_dir is not None:
        csv = figures_source_dir / "nuclear_texture_vs_transcripts_log.csv"
        write_csv(new_df[["transcript_counts", "CCFS_DAPI"]], csv, index=False)
        written.append(csv)

    logger.info("Summary statistics:")
    logger.info("Nuclear Texture Score (CCFS_DAPI):")
    logger.info(new_df["CCFS_DAPI"].describe().round(4))
    logger.info("Transcript Counts:")
    logger.info(new_df["transcript_counts"].describe())
    return written


def generate_all_figures(
    data: Mapping[str, Any],
    new_df: pd.DataFrame,
    myData: pd.DataFrame,
    ccfs_low_texture_threshold: float,
    *,
    full_outputs: bool,
    max_scatter_points: int,
) -> None:
    """Generate the sample figures in forked child processes.

    Each task writes one or more PNGs under ``data["figures_dir"]``. With
    *full_outputs*, the tasks also write the data of each plot as CSV under
    ``figures_source/``, and the CCFS map, which the report does not embed, is drawn
    too. The texture vs transcripts scatter draws at most
    ``max_scatter_points`` points; the CCFS map caps each texture class on its own at
    ``max_scatter_points``, so it draws up to twice that number (0 draws all). The other
    cell figures of ``figures/`` are drawn by
    :func:`savier.imageqc.figures_cells.generate_cell_figures`.
    """
    figures_dir = data["figures_dir"]
    figures_source_dir = (figures_dir / "figures_source") if full_outputs else None
    if figures_source_dir is not None:
        figures_source_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[Callable[[], Any]] = []
    if full_outputs:
        tasks.append(
            functools.partial(
                plot_ccfs_thresholded,
                figures_dir=figures_dir,
                figures_source_dir=figures_source_dir,
                myData=myData,
                max_scatter_points=max_scatter_points,
            )
        )
    tasks.append(
        functools.partial(
            plot_nuclear_texture_vs_transcripts,
            new_df,
            figures_dir,
            figures_source_dir,
            ccfs_low_texture_threshold=ccfs_low_texture_threshold,
            max_points=max_scatter_points,
        )
    )

    run_figure_pool(tasks, phase="figures")

    logger.info("All figures generated successfully!")
    logger.info(f"[OK] Saved figures to {figures_dir}")
    if figures_source_dir is not None:
        logger.info(f"[OK] Saved source data to {figures_source_dir}")
