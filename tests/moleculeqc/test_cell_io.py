"""Tests of savier.moleculeqc.cell_io."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from savier.exceptions import BundleError
from savier.moleculeqc import cell_io
from tests.moleculeqc.bundle import write_cell_feature_matrix

if TYPE_CHECKING:
    from pathlib import Path


class TestReadCellSizes:
    def test_reads_the_cell_area_as_the_cell_size(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame(
            {"cell_id": ["a", "b"], "cell_area": [10.0, 20.0], "volume": [1.0, 2.0]}
        ).to_parquet(path)
        sizes = cell_io.read_cell_sizes(path)
        assert sizes.to_dict("list") == {"cell_id": ["a", "b"], "cell_size": [10.0, 20.0]}

    def test_reads_the_volume_without_a_cell_area(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"cell_id": ["a", "b"], "volume": [4.0, 8.0]}).to_parquet(path)
        assert cell_io.read_cell_sizes(path)["cell_size"].tolist() == [4.0, 8.0]


class TestReadNucleusCounts:
    def test_keeps_only_the_cells_with_transcripts(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"nucleus_count": [0, 1, 1], "total_counts": [5, 0, 2]}).to_parquet(path)
        counts = cell_io.read_nucleus_counts(path)
        assert counts.to_dict("list") == {"nucleus_count": [0, 1], "total_counts": [5, 2]}

    def test_a_cell_table_without_total_counts_raises_naming_it(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"nucleus_count": [1]}).to_parquet(path)
        with pytest.raises(BundleError, match=rf"{path} has no column\(s\) \['total_counts'\]"):
            cell_io.read_nucleus_counts(path)


class TestReadTranscriptCounts:
    def test_reads_the_column_of_all_cells(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"transcript_counts": [5, 0], "total_counts": [0, 0]}).to_parquet(path)
        counts = cell_io.read_transcript_counts(path)
        assert counts is not None
        assert counts.to_dict("list") == {"transcript_counts": [5, 0]}

    def test_no_column_is_none(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"total_counts": [5]}).to_parquet(path)
        assert cell_io.read_transcript_counts(path) is None


def test_read_cell_areas_reads_the_nucleus_and_cell_areas(tmp_path: Path) -> None:
    path = tmp_path / "cells.parquet"
    pd.DataFrame({"cell_id": ["a"], "nucleus_area": [1.0], "cell_area": [9.0]}).to_parquet(path)
    assert cell_io.read_cell_areas(path).to_dict("list") == {
        "nucleus_area": [1.0],
        "cell_area": [9.0],
    }


def test_read_cell_feature_matrix_is_cells_by_features(tmp_path: Path) -> None:
    h5 = tmp_path / "cell_feature_matrix.h5"
    write_cell_feature_matrix(h5, pd.DataFrame({"c1": [3, 0], "c2": [1, 2]}, index=["g1", "g2"]))
    ad = cell_io.read_cell_feature_matrix(h5)
    assert (list(ad.obs_names), list(ad.var_names)) == (["c1", "c2"], ["g1", "g2"])


def test_write_table_writes_the_csv_without_the_index(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    cell_io.write_table(pd.DataFrame({"x": [1, 2]}, index=["a", "b"]), path)
    assert path.read_text() == "x\n1\n2\n"


class TestWritePerCellCounts:
    def test_writes_the_counts_with_and_without_the_threshold(self, tmp_path: Path) -> None:
        cell_io.write_per_cell_counts(
            np.array([3, 1]),
            2,
            source_columns=("n", "t"),
            source_csv=tmp_path / "source.csv",
            table_column="count",
            table_csv=tmp_path / "table.csv",
        )
        assert (tmp_path / "source.csv").read_text() == "n,t\n3,2\n1,2\n"
        assert (tmp_path / "table.csv").read_text() == "count\n3\n1\n"

    def test_no_threshold_is_an_empty_column(self, tmp_path: Path) -> None:
        cell_io.write_per_cell_counts(
            np.array([3]),
            None,
            source_columns=("n", "t"),
            source_csv=tmp_path / "source.csv",
            table_column="count",
            table_csv=tmp_path / "table.csv",
        )
        assert (tmp_path / "source.csv").read_text() == "n,t\n3,\n"
