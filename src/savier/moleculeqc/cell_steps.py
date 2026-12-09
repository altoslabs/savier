"""The per-cell steps of the molecule QC."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from savier.layout import (
    GENES_PER_CELL_TABLE,
    MOLECULES_PER_CELL_TABLE,
)
from savier.moleculeqc.cell_figures import (
    plot_cell_size_distribution,
    plot_nucleus_area_fraction,
    plot_nucleus_rna_fraction,
    plot_per_cell_counts,
)
from savier.moleculeqc.cell_io import (
    read_cell_areas,
    read_cell_feature_matrix,
    read_cell_sizes,
    read_nucleus_counts,
    read_transcript_counts,
    write_per_cell_counts,
    write_table,
)
from savier.moleculeqc.cells import (
    cell_size_center,
    cell_size_table,
    genes_per_cell,
    median_cell_size,
    min_count_threshold,
    molecules_per_cell,
    nucleus_area_ratio,
    nucleus_area_table,
    nucleus_rna_fraction_table,
    nucleus_rna_summary,
    percent_without_nucleus,
    percent_without_transcripts,
    retained_gene_matrix,
)

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from anndata import AnnData
    from numpy.typing import NDArray

    from savier.moleculeqc.stream import TranscriptStats

logger = logging.getLogger(__name__)


def cell_size_distribution(
    *, cells_parquet_path: Path, figures_source_dir: Path, output_fig_dir: Path, full_outputs: bool
) -> float | None:
    """Draw the cell size distributions; with *full_outputs* also their PDFs and
    ``cell_size_distribution.csv``.

    Returns the median cell size; None without a cell.
    """
    cell_sizes = read_cell_sizes(cells_parquet_path)
    mean, median = cell_size_center(cell_sizes)
    plot_cell_size_distribution(
        cell_sizes, mean=mean, median=median, output_fig_dir=output_fig_dir, pdf=full_outputs
    )
    if full_outputs:
        write_table(
            cell_size_table(cell_sizes, mean=mean, median=median),
            figures_source_dir / "cell_size_distribution.csv",
        )
    return median_cell_size(cell_sizes)


def cell_nucleus_and_transcript_presence(
    *, cells_parquet_path: Path
) -> tuple[float | None, float | None]:
    """Percent of transcript-carrying cells without a nucleus, and of cells without transcripts."""
    nucleus_counts = read_nucleus_counts(cells_parquet_path)
    pct_cells_no_nucleus = percent_without_nucleus(nucleus_counts)
    del nucleus_counts
    pct_cells_zero_transcripts = percent_without_transcripts(
        read_transcript_counts(cells_parquet_path)
    )
    return pct_cells_no_nucleus, pct_cells_zero_transcripts


def nucleus_rna_fraction(
    *, tx: TranscriptStats, figures_source_dir: Path, output_fig_dir: Path, full_outputs: bool
) -> dict[str, float | None]:
    """Fraction of each cell's transcripts that overlap its nucleus: figure, table and summary.

    The fraction is sum(overlaps_nucleus)/count per cell_id over all assigned
    transcripts (cell_id != UNASSIGNED; no QV or is_gene filter), over cells with
    at least 1 assigned transcript. Without such a cell, there is no figure and
    no table. The PDF and the table are written only with *full_outputs*.
    """
    fractions = tx.cell_nucleus_fraction
    if len(fractions) == 0:
        return nucleus_rna_summary(pd.Series(dtype=float))
    plot_nucleus_rna_fraction(fractions, output_fig_dir, pdf=full_outputs)
    if full_outputs:
        write_table(
            nucleus_rna_fraction_table(fractions),
            figures_source_dir / "nucleus_molecule_fraction_per_cell_distribution.csv",
        )
    return nucleus_rna_summary(fractions)


def nucleus_area_fraction(
    *, cells_parquet_path: Path, figures_source_dir: Path, output_fig_dir: Path, full_outputs: bool
) -> pd.Series:
    """Nucleus-to-cell area ratio per cell: figure, and with *full_outputs* its PDF and
    table. Returns the ratio."""
    areas = read_cell_areas(cells_parquet_path)
    ratio = nucleus_area_ratio(areas)
    plot_nucleus_area_fraction(ratio, output_fig_dir, pdf=full_outputs)
    if full_outputs:
        write_table(
            nucleus_area_table(areas, ratio),
            figures_source_dir / "nucleus_to_cell_size_fraction_per_cell_distribution.csv",
        )
    return ratio


def molecules_and_genes_per_cell(
    *,
    cell_feature_matrix_h5_path: Path,
    figures_source_dir: Path,
    outdir: Path,
    output_fig_dir: Path,
    retained_genes: pd.DataFrame,
    full_outputs: bool,
) -> tuple[AnnData, NDArray[np.signedinteger[Any]], int | None, NDArray[Any], int | None]:
    """Molecules and detected genes per cell from the cell-feature matrix: figures, and with
    *full_outputs* their PDFs and tables.

    Raises:
        TypeError: If the matrix is not a CSR matrix.
    """
    ad = retained_gene_matrix(read_cell_feature_matrix(cell_feature_matrix_h5_path), retained_genes)
    logger.info("AnnData object with n_obs × n_vars = %d × %d", ad.shape[0], ad.shape[1])

    n_mols_per_cell = molecules_per_cell(ad)
    n_mols_threshold_cell = min_count_threshold(n_mols_per_cell)
    plot_per_cell_counts(
        n_mols_per_cell,
        n_mols_threshold_cell,
        xlabel="Num. molecules",
        title="Distribution of molecules per Cell",
        stem="num_molecules_per_cell",
        output_fig_dir=output_fig_dir,
        pdf=full_outputs,
    )
    logger.info("Threshold for molecules per cell: %s", n_mols_threshold_cell)
    if full_outputs:
        write_per_cell_counts(
            n_mols_per_cell,
            n_mols_threshold_cell,
            source_columns=("n_molecules_per_cell", "n_mols_threshold_cell"),
            source_csv=figures_source_dir / "num_molecules_per_cell.csv",
            table_column="num_of_molecules",
            table_csv=outdir / MOLECULES_PER_CELL_TABLE,
        )
        logger.info(
            "Saved molecules-per-cell distribution to: %s", outdir / MOLECULES_PER_CELL_TABLE
        )

    n_genes_per_cell = genes_per_cell(ad)
    n_genes_threshold = min_count_threshold(n_genes_per_cell)
    plot_per_cell_counts(
        n_genes_per_cell,
        n_genes_threshold,
        xlabel="Num. genes",
        title="Distribution of number of detected genes per Cell",
        stem="num_genes_per_cell",
        output_fig_dir=output_fig_dir,
        pdf=full_outputs,
    )
    if full_outputs:
        write_per_cell_counts(
            n_genes_per_cell,
            n_genes_threshold,
            source_columns=("n_genes_per_cell", "n_genes_threshold"),
            source_csv=figures_source_dir / "num_genes_per_cell.csv",
            table_column="num_of_genes",
            table_csv=outdir / GENES_PER_CELL_TABLE,
        )
        logger.info("Saved gene distribution to: %s", outdir / GENES_PER_CELL_TABLE)
    return ad, n_genes_per_cell, n_genes_threshold, n_mols_per_cell, n_mols_threshold_cell
