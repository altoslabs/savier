"""Pure computations of the per-cell statistics: cell size, nucleus fractions, counts per cell."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from savier.stats import estimate_min_mols_per_cell

if TYPE_CHECKING:
    from anndata import AnnData


def min_count_threshold(counts: ArrayLike) -> int | None:
    """The minimum count per cell of ``estimate_min_mols_per_cell``, or None when not computable.

    Returns None for a constant or empty input, meaning "threshold not computable": callers skip
    the plot cutoff line and emit JSON ``null``.
    """
    arr = np.asarray(counts, dtype=float).ravel()
    if arr.size == 0 or arr.min() == arr.max():
        return None
    return estimate_min_mols_per_cell(arr)


#: The share entries of the nucleus RNA fraction summary, in key order.
_NUCLEUS_RNA_SHARES: dict[str, Callable[[pd.Series], pd.Series]] = {
    "pct_cells_above_60pct": lambda f: f > 0.60,
    "pct_cells_below_5pct": lambda f: f < 0.05,
}
#: The share entries of the nucleus-to-cell area ratio summary, in key order.
_AREA_RATIO_SHARES: dict[str, Callable[[pd.Series], pd.Series]] = {
    "pct_cells_below_5pct": lambda f: f < 0.05,
    "pct_cells_above_60pct": lambda f: f > 0.60,
    "pct_cells_above_80pct": lambda f: f > 0.80,
}


def _fraction_summary(
    fractions: pd.Series, shares: dict[str, Callable[[pd.Series], pd.Series]]
) -> dict[str, float | None]:
    """Mean, median and standard deviation of *fractions*, then the percent of cells in each share.

    NaN values are left out. Without a value, every entry is ``None``.
    """
    values = fractions.dropna()
    if len(values) == 0:
        return dict.fromkeys(["mean", "median", "stdev", *shares])
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "stdev": float(values.std()),
        **{key: float(share(values).mean() * 100) for key, share in shares.items()},
    }


# Cell size.


def cell_size_center(cell_sizes: pd.DataFrame) -> tuple[float, float]:
    """The mean and the median ``cell_size`` of *cell_sizes*; both NaN without a cell."""
    return cell_sizes["cell_size"].mean(), cell_sizes["cell_size"].median()


def cell_size_table(cell_sizes: pd.DataFrame, *, mean: float, median: float) -> pd.DataFrame:
    """``cell_id`` and ``cell_size`` of *cell_sizes*, with *mean* and *median* on each row."""
    table = cell_sizes[["cell_id", "cell_size"]].copy()
    table["mean_cell_size"] = mean
    table["median_cell_size"] = median
    return table


def median_cell_size(cell_sizes: pd.DataFrame) -> float | None:
    """The median ``cell_size`` of *cell_sizes*; None without a cell."""
    return float(cell_sizes["cell_size"].median()) if len(cell_sizes) > 0 else None


# Nucleus and transcript presence.


def percent_without_nucleus(nucleus_counts: pd.DataFrame) -> float:
    """Percent of the cells of *nucleus_counts* whose ``nucleus_count`` is 0; NaN without a cell."""
    # Fraction of cells with no in-plane nucleus. Denominator is the
    # total_counts > 0 population this read is filtered to (i.e. cells carrying
    # transcripts).
    return float((nucleus_counts["nucleus_count"] == 0).mean() * 100)


def percent_without_transcripts(transcript_counts: pd.DataFrame | None) -> float | None:
    """Percent of the cells whose ``transcript_counts`` is 0; None without the column or a cell."""
    if transcript_counts is None:
        return None
    return (
        float((transcript_counts["transcript_counts"] == 0).mean() * 100)
        if len(transcript_counts) > 0
        else None
    )


# Nucleus RNA fraction.


def nucleus_rna_summary(fractions: pd.Series) -> dict[str, float | None]:
    """Summary of the nucleus RNA fraction per cell; every entry is None without a value."""
    return _fraction_summary(fractions, _NUCLEUS_RNA_SHARES)


def nucleus_rna_fraction_table(fractions: pd.Series) -> pd.DataFrame:
    """One row per cell: ``cell_id`` (the index of *fractions*) and ``nucleus_fraction``."""
    return pd.DataFrame({"cell_id": fractions.index, "nucleus_fraction": fractions.values})


# Nucleus-to-cell area fraction.


def nucleus_area_ratio(areas: pd.DataFrame) -> pd.Series:
    """``nucleus_area / (cell_area + 1)`` of each cell of *areas*."""
    return areas["nucleus_area"] / (areas["cell_area"] + 1)


def nucleus_area_table(areas: pd.DataFrame, ratio: pd.Series) -> pd.DataFrame:
    """``nucleus_area``, ``cell_area`` and ``nucleus_size_fraction`` (*ratio*) of each cell."""
    return pd.DataFrame(
        {
            "nucleus_area": areas["nucleus_area"],
            "cell_area": areas["cell_area"],
            "nucleus_size_fraction": ratio,
        }
    )


# Molecules and genes per cell.


def retained_gene_matrix(ad: AnnData, retained_genes: pd.DataFrame) -> AnnData:
    """The genes of *ad* that are in the index of *retained_genes*, in the order of *ad*."""
    return ad[:, ad.var_names.isin(retained_genes.index)]


def _csr_counts(ad: AnnData) -> sparse.csr_matrix:
    """The counts of the cell-feature matrix *ad*.

    Raises:
        TypeError: If they are not a CSR matrix.
    """
    counts = ad.X
    if not isinstance(counts, sparse.csr_matrix):
        raise TypeError(f"the cell-feature matrix is {type(counts).__name__}, not a CSR matrix")
    return counts


def molecules_per_cell(ad: AnnData) -> NDArray[Any]:
    """The number of molecules of each cell of the cell-feature matrix *ad*.

    The values have the dtype of the matrix (float32 from ``scanpy.read_10x_h5``).
    """
    return _csr_counts(ad).sum(axis=1).A1


def genes_per_cell(ad: AnnData) -> NDArray[np.signedinteger[Any]]:
    """The number of genes with at least one molecule in each cell of *ad*."""
    return _csr_counts(ad).astype(bool).sum(axis=1).A1


def cell_summaries(
    *,
    n_genes_per_cell: NDArray[np.int64],
    n_mols_per_cell: NDArray[np.floating[Any]],
    nucleus_size_fraction: pd.Series,
) -> tuple[int, int, dict[str, float | None]]:
    """Median genes and molecules per cell and the nucleus-to-cell area ratio summary."""
    median_molecules_per_cell = int(np.median(n_mols_per_cell)) if len(n_mols_per_cell) > 0 else 0
    median_genes_per_cell = int(np.median(n_genes_per_cell)) if len(n_genes_per_cell) > 0 else 0

    nucleus_to_cell_area_ratio = _fraction_summary(nucleus_size_fraction, _AREA_RATIO_SHARES)
    return median_genes_per_cell, median_molecules_per_cell, nucleus_to_cell_area_ratio
