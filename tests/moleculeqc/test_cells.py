"""Tests of savier.moleculeqc.cells."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from savier.moleculeqc import cells
from tests.moleculeqc.cell_helpers import NUCLEUS_RNA_KEYS

AREA_RATIO_KEYS = [
    "mean",
    "median",
    "stdev",
    "pct_cells_below_5pct",
    "pct_cells_above_60pct",
    "pct_cells_above_80pct",
]


class TestMinCountThreshold:
    @pytest.mark.parametrize("counts", [[], [5, 5, 5]])
    def test_an_empty_or_constant_input_has_no_threshold(self, counts: list[int]) -> None:
        assert cells.min_count_threshold(counts) is None

    def test_a_spread_input_has_a_threshold(self) -> None:
        counts = np.random.default_rng(0).integers(1, 500, 1000)
        assert isinstance(cells.min_count_threshold(counts), int | np.integer)


class TestCellSizeCompute:
    def test_the_center_is_the_mean_and_the_median(self) -> None:
        sizes = pd.DataFrame({"cell_id": ["a", "b", "c"], "cell_size": [10.0, 20.0, 60.0]})
        assert cells.cell_size_center(sizes) == (30.0, 20.0)

    def test_no_cell_has_a_nan_center(self) -> None:
        sizes = pd.DataFrame({"cell_id": [], "cell_size": []}, dtype=float)
        assert np.isnan(cells.cell_size_center(sizes)).all()

    def test_the_table_puts_the_mean_and_median_on_each_row(self) -> None:
        sizes = pd.DataFrame({"cell_id": ["a", "b", "c"], "cell_size": [10.0, 20.0, 60.0]})
        table = cells.cell_size_table(sizes, mean=30.0, median=20.0)
        assert list(table.columns) == ["cell_id", "cell_size", "mean_cell_size", "median_cell_size"]
        assert (table["mean_cell_size"].tolist(), table["median_cell_size"].tolist()) == (
            [30.0] * 3,
            [20.0] * 3,
        )

    def test_the_table_leaves_its_input_unchanged(self) -> None:
        sizes = pd.DataFrame({"cell_id": ["a"], "cell_size": [5.0]})
        cells.cell_size_table(sizes, mean=5.0, median=5.0)
        assert list(sizes.columns) == ["cell_id", "cell_size"]

    def test_the_median_is_a_float(self) -> None:
        sizes = pd.DataFrame({"cell_id": ["a", "b"], "cell_size": [4.0, 9.0]})
        assert cells.median_cell_size(sizes) == 6.5

    def test_no_cell_has_no_median(self) -> None:
        sizes = pd.DataFrame({"cell_id": [], "cell_size": []})
        assert cells.median_cell_size(sizes) is None


class TestPresenceCompute:
    def test_the_percent_without_nucleus_counts_the_zero_nucleus_counts(self) -> None:
        counts = pd.DataFrame({"nucleus_count": [0, 1, 1], "total_counts": [5, 3, 2]})
        assert cells.percent_without_nucleus(counts) == pytest.approx(100 / 3)

    def test_no_cell_has_a_nan_percent_without_nucleus(self) -> None:
        counts = pd.DataFrame({"nucleus_count": [], "total_counts": []}, dtype="int64")
        assert np.isnan(cells.percent_without_nucleus(counts))

    def test_the_percent_without_transcripts_counts_the_zero_counts(self) -> None:
        counts = pd.DataFrame({"transcript_counts": [5, 3, 0, 0]})
        assert cells.percent_without_transcripts(counts) == 50.0

    @pytest.mark.parametrize(
        "counts", [None, pd.DataFrame({"transcript_counts": []}, dtype="int64")]
    )
    def test_no_column_or_no_cell_has_no_percent_without_transcripts(
        self, counts: pd.DataFrame | None
    ) -> None:
        assert cells.percent_without_transcripts(counts) is None


class TestNucleusRnaCompute:
    def test_the_summary_has_the_shares_in_key_order(self) -> None:
        summary = cells.nucleus_rna_summary(pd.Series([0.0, 0.02, 0.5, 0.7, 0.9]))
        assert list(summary) == NUCLEUS_RNA_KEYS
        assert (summary["pct_cells_above_60pct"], summary["pct_cells_below_5pct"]) == (40.0, 40.0)

    def test_no_value_gives_an_empty_summary(self) -> None:
        assert cells.nucleus_rna_summary(pd.Series([np.nan])) == dict.fromkeys(NUCLEUS_RNA_KEYS)

    def test_the_table_has_one_row_per_cell(self) -> None:
        table = cells.nucleus_rna_fraction_table(pd.Series([0.25, 0.5], index=["c1", "c2"]))
        assert table.to_dict("list") == {"cell_id": ["c1", "c2"], "nucleus_fraction": [0.25, 0.5]}


class TestNucleusAreaCompute:
    AREAS = pd.DataFrame({"nucleus_area": [1.0, np.nan, 3.0], "cell_area": [9.0, 5.0, 5.0]})

    def test_the_ratio_divides_by_the_cell_area_plus_one(self) -> None:
        ratio = cells.nucleus_area_ratio(self.AREAS)
        assert ratio.tolist() == pytest.approx([0.1, np.nan, 0.5], nan_ok=True)

    def test_the_table_has_the_areas_and_the_ratio(self) -> None:
        ratio = cells.nucleus_area_ratio(self.AREAS)
        table = cells.nucleus_area_table(self.AREAS, ratio)
        assert list(table.columns) == ["nucleus_area", "cell_area", "nucleus_size_fraction"]
        assert table["nucleus_size_fraction"].equals(ratio.rename("nucleus_size_fraction"))


class TestPerCellCounts:
    @pytest.fixture
    def matrix(self) -> AnnData:
        counts = np.array([[3, 1, 0], [0, 2, 0], [1, 0, 5]], dtype=np.float32)
        return AnnData(
            X=csr_matrix(counts),
            obs=pd.DataFrame(index=["c1", "c2", "c3"]),
            var=pd.DataFrame(index=["g1", "g2", "NegControl_1"]),
        )

    def test_the_retained_genes_keep_the_matrix_order(self, matrix: AnnData) -> None:
        kept = cells.retained_gene_matrix(matrix, pd.DataFrame(index=["NegControl_1", "g1"]))
        assert list(kept.var_names) == ["g1", "NegControl_1"]

    def test_molecules_per_cell_sum_each_row(self, matrix: AnnData) -> None:
        assert cells.molecules_per_cell(matrix).tolist() == [4.0, 2.0, 6.0]

    def test_genes_per_cell_count_the_nonzero_genes(self, matrix: AnnData) -> None:
        assert cells.genes_per_cell(matrix).tolist() == [2, 1, 2]


class TestCellSummaries:
    def test_medians_and_area_ratio(self) -> None:
        genes, molecules, ratio = cells.cell_summaries(
            n_genes_per_cell=np.array([1, 2, 9]),
            n_mols_per_cell=np.array([3.0, 4.0, 10.0]),
            nucleus_size_fraction=pd.Series([0.01, 0.7, 0.9, np.nan]),
        )
        assert (genes, molecules) == (2, 4)
        assert list(ratio) == AREA_RATIO_KEYS
        assert ratio["pct_cells_above_80pct"] == pytest.approx(100 / 3)

    def test_no_cells_give_zero_medians_and_an_empty_ratio(self) -> None:
        genes, molecules, ratio = cells.cell_summaries(
            n_genes_per_cell=np.array([], dtype=np.int64),
            n_mols_per_cell=np.array([]),
            nucleus_size_fraction=pd.Series([np.nan]),
        )
        assert (genes, molecules) == (0, 0)
        assert ratio == dict.fromkeys(AREA_RATIO_KEYS)
        assert list(ratio) == AREA_RATIO_KEYS
