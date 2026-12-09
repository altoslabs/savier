"""Readers of the per-cell bundle files and writers of the per-cell tables."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc

from savier.bundle import read_parquet_columns
from savier.writing import write_csv

if TYPE_CHECKING:
    from pathlib import Path

    from anndata import AnnData
    from numpy.typing import NDArray


def read_cell_sizes(cells_parquet_path: Path) -> pd.DataFrame:
    """``cell_id`` and ``cell_size`` of each cell: the ``cell_area``, else the ``volume``."""
    available_columns = pq.ParquetFile(cells_parquet_path).schema.names
    cell_area_column = "cell_area" if "cell_area" in available_columns else "volume"
    cell_sizes = read_parquet_columns(cells_parquet_path, ["cell_id", cell_area_column])
    return cell_sizes.rename(columns={cell_area_column: "cell_size"})


def read_nucleus_counts(cells_parquet_path: Path) -> pd.DataFrame:
    """``nucleus_count`` and ``total_counts`` of each cell with ``total_counts`` above 0."""
    return read_parquet_columns(
        cells_parquet_path,
        ["nucleus_count", "total_counts"],
        filters=[("total_counts", ">", 0)],
    )


def read_transcript_counts(cells_parquet_path: Path) -> pd.DataFrame | None:
    """``transcript_counts`` of all cells; None when the cell table has no such column."""
    _cell_cols = pq.ParquetFile(cells_parquet_path).schema.names
    if "transcript_counts" in _cell_cols:
        return pd.read_parquet(cells_parquet_path, columns=["transcript_counts"])
    return None


def read_cell_areas(cells_parquet_path: Path) -> pd.DataFrame:
    """``nucleus_area`` and ``cell_area`` of each cell."""
    return read_parquet_columns(cells_parquet_path, ["nucleus_area", "cell_area"])


def read_cell_feature_matrix(cell_feature_matrix_h5_path: Path) -> AnnData:
    """The 10x cell-feature matrix: cells by features."""
    return sc.read_10x_h5(cell_feature_matrix_h5_path)


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Write *table* to the CSV file *path*, without its index."""
    write_csv(table, path, index=False)


def write_per_cell_counts(
    counts: NDArray[Any],
    threshold: int | None,
    *,
    source_columns: tuple[str, str],
    source_csv: Path,
    table_column: str,
    table_csv: Path,
) -> None:
    """Write *counts* and *threshold* to *source_csv*, and *counts* alone to *table_csv*."""
    count_column, threshold_column = source_columns
    write_csv(
        pd.DataFrame({count_column: counts, threshold_column: threshold}), source_csv, index=False
    )
    write_csv(pd.DataFrame(counts, columns=[table_column]), table_csv, index=False)
