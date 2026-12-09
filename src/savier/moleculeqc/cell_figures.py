"""Plots of the per-cell statistics: each one draws a figure and saves it, nothing more."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import seaborn as sns

from savier.figures import save_png_and_pdf
from savier.moleculeqc.figures import FIGURE_DPI

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from numpy.typing import NDArray


def plot_cell_size_distribution(
    cell_sizes: pd.DataFrame, *, mean: float, median: float, output_fig_dir: Path, pdf: bool
) -> None:
    """Density of ``cell_size`` with lines at *mean* and *median*, on a linear and a log x-axis.

    Writes ``cell_size_distribution[_log].png``, and the ``.pdf`` too when *pdf*.
    """
    for _scale, _suffix in (("linear", ""), ("log", "_log")):
        fig = plt.figure(figsize=(8, 4))
        sns.kdeplot(
            data=cell_sizes,
            x="cell_size",
            fill=True,
            color="skyblue",
            alpha=0.5,
            log_scale=(_scale == "log"),
        )
        plt.xlabel("Cell size (µm²)")
        plt.ylabel("Density")
        _scale_label = " (log scale)" if _scale == "log" else ""
        plt.title(f"Distribution of cell size{_scale_label}", fontsize=14, pad=20)

        plt.axvline(mean, color="red", linestyle="--", label="Mean")
        plt.axvline(median, color="green", linestyle="--", label="Median")
        plt.legend()
        plt.tight_layout()

        save_png_and_pdf(
            fig, output_fig_dir / f"cell_size_distribution{_suffix}", dpi=FIGURE_DPI, pdf=pdf
        )
        plt.close(fig)


def plot_nucleus_rna_fraction(fractions: pd.Series, output_fig_dir: Path, *, pdf: bool) -> None:
    """Density of the nucleus RNA fraction per cell.

    Writes ``nucleus_molecule_fraction_per_cell_distribution.png``, and the ``.pdf`` too when *pdf*.
    """
    fig = plt.figure(figsize=(8, 4))
    sns.kdeplot(x=fractions, fill=True, color="skyblue", alpha=0.5)
    plt.xlabel("Nucleus RNA fraction per cell")
    plt.ylabel("Density")
    plt.title(
        "Empty plot — no nuclear transcripts detected"
        if not (fractions > 0).any()
        else "Distribution of nucleus RNA fraction per cell",
        fontsize=14,
        pad=20,
    )
    plt.tight_layout()
    save_png_and_pdf(
        fig,
        output_fig_dir / "nucleus_molecule_fraction_per_cell_distribution",
        dpi=FIGURE_DPI,
        pdf=pdf,
    )
    plt.close(fig)


def plot_nucleus_area_fraction(ratio: pd.Series, output_fig_dir: Path, *, pdf: bool) -> None:
    """Density of the nucleus-to-cell area ratio.

    Writes ``nucleus_to_cell_size_fraction_per_cell_distribution.png``, and the ``.pdf`` too
    when *pdf*.
    """
    fig = plt.figure(figsize=(8, 4))
    sns.kdeplot(x=ratio, fill=True, color="skyblue", alpha=0.5)
    plt.xlabel("Nucleus to cell area ratio")
    plt.ylabel("Density")
    plt.title(
        "Distribution of nucleus-to-cell area ratio"
        if (ratio.fillna(0) > 0).any()
        else "Empty plot — no nucleus molecules detected",
        fontsize=14,
        pad=20,
    )
    plt.tight_layout()

    save_png_and_pdf(
        fig,
        output_fig_dir / "nucleus_to_cell_size_fraction_per_cell_distribution",
        dpi=FIGURE_DPI,
        pdf=pdf,
    )
    plt.close(fig)


def plot_per_cell_counts(
    counts: NDArray[Any],
    threshold: int | None,
    *,
    xlabel: str,
    title: str,
    stem: str,
    output_fig_dir: Path,
    pdf: bool,
) -> None:
    """Histogram of *counts* on a log x-axis, with a line at *threshold* when there is one.

    Writes ``<stem>.png``, and ``<stem>.pdf`` too when *pdf*.
    """
    fig = plt.figure(figsize=(8, 4))
    sns.histplot(counts, log_scale=True, bins=50, ax=plt.gca())
    plt.xlabel(xlabel)
    plt.ylabel("Num. cells")
    if threshold is not None:
        plt.axvline(x=threshold, color="grey", linestyle="--")
    plt.title(title, fontsize=14, pad=20)
    plt.tight_layout()
    save_png_and_pdf(fig, output_fig_dir / stem, dpi=FIGURE_DPI, pdf=pdf)
    plt.close(fig)
