"""Molecule QC figures drawn from computed tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from savier.figures import save_png_and_pdf
from savier.moleculeqc.stream import QV_THRESHOLD

#: The resolution of every molecule QC figure, in dots per inch.
FIGURE_DPI = 300

# Cap on the per-FoV quality figure height, in inches.
_FOV_FIG_MAX_HEIGHT_IN = 40


def plot_molecules_per_feature(
    per_feature: pd.DataFrame, threshold: float | None, output_fig_dir: Path, *, pdf: bool
) -> None:
    """Density of molecules per feature, genes against controls, with the noise threshold.

    Without a threshold (no negative control), the figure has no threshold line.

    Writes ``num_molecules_per_feature.png``, and the ``.pdf`` too when *pdf*.
    """
    fig = plt.figure(figsize=(8, 4))
    sns.kdeplot(
        data=per_feature,
        x="n_molecules",
        hue="is_gene",
        log_scale=True,
        fill=True,
        alpha=0.4,
        ax=plt.gca(),
    )
    plt.xlabel("Num. molecules")
    plt.ylabel("Density")
    if threshold is not None:
        plt.axvline(x=threshold, color="grey", linestyle="--")
    plt.title("Distribution of molecules per feature", fontsize=14, pad=20)
    plt.tight_layout()
    save_png_and_pdf(fig, output_fig_dir / "num_molecules_per_feature", dpi=FIGURE_DPI, pdf=pdf)
    plt.close(fig)


def plot_unassigned_per_gene(
    perc_unassigned: pd.Series, pct_unassigned: float, output_fig_dir: Path, *, pdf: bool
) -> None:
    """Histogram of the per-gene unassigned percentage; the dashed line is the sample rate.

    Writes ``unassigned_per_gene.png``, and the ``.pdf`` too when *pdf*.
    """
    fig = plt.figure(figsize=(8, 4))
    sns.histplot(perc_unassigned, bins=50, ax=plt.gca())
    plt.axvline(x=pct_unassigned, color="grey", linestyle="--")
    plt.xlabel("Transcripts not assigned to a cell, per gene (%)")
    plt.ylabel("Num. genes")
    plt.title("Per-gene transcript-to-cell assignment", fontsize=14, pad=20)
    plt.tight_layout()
    save_png_and_pdf(fig, output_fig_dir / "unassigned_per_gene", dpi=FIGURE_DPI, pdf=pdf)
    plt.close(fig)


def plot_quality_by_category(
    codeword_categories_order: list[str],
    df_spatial_quality: pd.DataFrame,
    output_fig_dir: Path,
    *,
    pdf: bool,
) -> None:
    """Draw the QV violin per codeword category, in *codeword_categories_order*.

    Writes ``quality_distributions_comprehensive.png``, and the ``.pdf`` too when *pdf*.
    """
    fig = plt.figure(figsize=(10, 6))
    sns.violinplot(
        data=df_spatial_quality,
        y="codeword_category",
        x="qv",
        hue="codeword_category",
        split=False,
        inner="box",
        palette="husl",
        density_norm="width",
        legend=False,
        order=codeword_categories_order,
    )
    plt.ylabel("Codeword Category", fontsize=12)
    plt.xlabel("Quality Value (qv)", fontsize=12)
    plt.title("Distribution of Transcript Quality by Codeword Category", fontsize=14, pad=20)
    plt.tight_layout()
    plt.axvline(x=QV_THRESHOLD, color="grey", linestyle="--")
    save_png_and_pdf(
        fig, output_fig_dir / "quality_distributions_comprehensive", dpi=FIGURE_DPI, pdf=pdf
    )
    plt.close(fig)


def plot_quality_by_fov(df_spatial_gene: pd.DataFrame, output_fig_dir: Path, *, pdf: bool) -> None:
    """Draw the QV violin per FoV of the gene molecules.

    Writes ``quality_by_fov.png``, and the ``.pdf`` too when *pdf*.
    """
    # Quality distribution by Field of View. Each FoV gets one row
    # and the figure height scales with FoV count.
    _n_fov = max(1, df_spatial_gene["fov_name"].nunique())
    _fov_fig_height = min(_FOV_FIG_MAX_HEIGHT_IN, max(6, 0.22 * _n_fov))
    fig = plt.figure(figsize=(10, _fov_fig_height))
    sns.violinplot(
        data=df_spatial_gene,
        y="fov_name",
        x="qv",
        color="steelblue",
        inner="box",
        density_norm="width",
    )
    plt.ylabel("Field of View", fontsize=12)
    plt.xlabel("Quality Value (qv)", fontsize=12)
    plt.title(
        "Distribution of Transcript Quality by Field of View\n(gene transcripts only)",
        fontsize=14,
        pad=20,
    )
    plt.tight_layout()
    plt.axvline(x=QV_THRESHOLD, color="grey", linestyle="--")
    save_png_and_pdf(fig, output_fig_dir / "quality_by_fov", dpi=FIGURE_DPI, pdf=pdf)
    plt.close(fig)
