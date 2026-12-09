"""Tests of savier.moleculeqc.cell_steps."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest

from savier.exceptions import BundleError
from savier.moleculeqc import cell_steps
from tests.moleculeqc.bundle import write_cell_feature_matrix
from tests.moleculeqc.cell_helpers import NUCLEUS_RNA_KEYS, file_names

if TYPE_CHECKING:
    from savier.moleculeqc.stream import TranscriptStats


@pytest.fixture
def dirs(tmp_path: Path) -> SimpleNamespace:
    out = SimpleNamespace(
        outdir=tmp_path, figures=tmp_path / "figures", source=tmp_path / "figures_source"
    )
    out.figures.mkdir()
    out.source.mkdir()
    return out


class TestCellSizeDistribution:
    def test_writes_both_scales_and_returns_the_median(
        self, tmp_path: Path, dirs: SimpleNamespace
    ) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"cell_id": ["a", "b", "c"], "cell_area": [10.0, 20.0, 60.0]}).to_parquet(path)
        median = cell_steps.cell_size_distribution(
            cells_parquet_path=path,
            figures_source_dir=dirs.source,
            output_fig_dir=dirs.figures,
            full_outputs=True,
        )
        assert median == 20.0
        assert file_names(dirs.figures) == {
            "cell_size_distribution.pdf",
            "cell_size_distribution.png",
            "cell_size_distribution_log.pdf",
            "cell_size_distribution_log.png",
        }
        table = pd.read_csv(dirs.source / "cell_size_distribution.csv")
        assert list(table.columns) == ["cell_id", "cell_size", "mean_cell_size", "median_cell_size"]
        assert table["mean_cell_size"].tolist() == [30.0] * 3

    def test_reads_the_volume_without_a_cell_area(
        self, tmp_path: Path, dirs: SimpleNamespace
    ) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"cell_id": ["a", "b"], "volume": [4.0, 8.0]}).to_parquet(path)
        median = cell_steps.cell_size_distribution(
            cells_parquet_path=path,
            figures_source_dir=dirs.source,
            output_fig_dir=dirs.figures,
            full_outputs=True,
        )
        assert median == 6.0


class TestNucleusAndTranscriptPresence:
    def test_percentages(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame(
            {
                "nucleus_count": [0, 1, 1, 0],
                "total_counts": [5, 3, 2, 0],
                "transcript_counts": [5, 3, 0, 0],
            }
        ).to_parquet(path)
        no_nucleus, zero_transcripts = cell_steps.cell_nucleus_and_transcript_presence(
            cells_parquet_path=path
        )
        # Of the three cells with transcripts, one has no nucleus; two of four have none.
        assert (no_nucleus, zero_transcripts) == (pytest.approx(100 / 3), 50.0)

    def test_no_transcript_counts_column_is_none(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"nucleus_count": [1], "total_counts": [5]}).to_parquet(path)
        assert cell_steps.cell_nucleus_and_transcript_presence(cells_parquet_path=path)[1] is None

    def test_a_cell_table_without_total_counts_raises_naming_it(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"nucleus_count": [1]}).to_parquet(path)
        with pytest.raises(BundleError, match=rf"{path} has no column\(s\) \['total_counts'\]"):
            cell_steps.cell_nucleus_and_transcript_presence(cells_parquet_path=path)


class TestNucleusRnaFraction:
    def test_no_assigned_cells_give_an_empty_summary(self, dirs: SimpleNamespace) -> None:
        fraction = pd.Series(dtype=float)
        summary = cell_steps.nucleus_rna_fraction(
            tx=cast("TranscriptStats", SimpleNamespace(cell_nucleus_fraction=fraction)),
            figures_source_dir=dirs.source,
            output_fig_dir=dirs.figures,
            full_outputs=True,
        )
        assert summary == dict.fromkeys(NUCLEUS_RNA_KEYS)
        assert list(summary) == NUCLEUS_RNA_KEYS
        assert file_names(dirs.figures) == set()

    def test_summary_figure_and_table(self, dirs: SimpleNamespace) -> None:
        fraction = pd.Series([0.0, 0.02, 0.5, 0.7, 0.9], index=["a", "b", "c", "d", "e"])
        summary = cell_steps.nucleus_rna_fraction(
            tx=cast("TranscriptStats", SimpleNamespace(cell_nucleus_fraction=fraction)),
            figures_source_dir=dirs.source,
            output_fig_dir=dirs.figures,
            full_outputs=True,
        )
        assert list(summary) == NUCLEUS_RNA_KEYS
        assert summary["median"] == 0.5
        assert (summary["pct_cells_above_60pct"], summary["pct_cells_below_5pct"]) == (40.0, 40.0)
        assert file_names(dirs.figures) == {
            "nucleus_molecule_fraction_per_cell_distribution.pdf",
            "nucleus_molecule_fraction_per_cell_distribution.png",
        }
        table = pd.read_csv(dirs.source / "nucleus_molecule_fraction_per_cell_distribution.csv")
        assert table["cell_id"].tolist() == list("abcde")


def test_nucleus_area_fraction_divides_by_the_cell_area_plus_one(
    tmp_path: Path, dirs: SimpleNamespace
) -> None:
    path = tmp_path / "cells.parquet"
    pd.DataFrame({"nucleus_area": [1.0, 3.0], "cell_area": [9.0, 5.0]}).to_parquet(path)
    ratio = cell_steps.nucleus_area_fraction(
        cells_parquet_path=path,
        figures_source_dir=dirs.source,
        output_fig_dir=dirs.figures,
        full_outputs=True,
    )
    assert ratio.tolist() == [0.1, 0.5]
    assert file_names(dirs.figures) == {
        "nucleus_to_cell_size_fraction_per_cell_distribution.pdf",
        "nucleus_to_cell_size_fraction_per_cell_distribution.png",
    }
    table = pd.read_csv(dirs.source / "nucleus_to_cell_size_fraction_per_cell_distribution.csv")
    assert list(table.columns) == ["nucleus_area", "cell_area", "nucleus_size_fraction"]


def test_molecules_and_genes_per_cell_count_the_retained_genes(
    tmp_path: Path, dirs: SimpleNamespace
) -> None:
    counts = pd.DataFrame(
        {"c1": [3, 0, 1], "c2": [1, 2, 0], "c3": [0, 0, 5]}, index=["g1", "g2", "NegControl_1"]
    )
    h5 = tmp_path / "cell_feature_matrix.h5"
    write_cell_feature_matrix(h5, counts)
    ad, n_genes, _, n_mols, _ = cell_steps.molecules_and_genes_per_cell(
        cell_feature_matrix_h5_path=h5,
        figures_source_dir=dirs.source,
        outdir=dirs.outdir,
        output_fig_dir=dirs.figures,
        retained_genes=pd.DataFrame(index=["g1", "g2"]),
        full_outputs=True,
    )
    assert list(ad.var_names) == ["g1", "g2"]
    assert (n_mols.tolist(), n_genes.tolist()) == ([3, 3, 0], [1, 2, 0])
    assert file_names(dirs.figures) == {
        "num_molecules_per_cell.pdf",
        "num_molecules_per_cell.png",
        "num_genes_per_cell.pdf",
        "num_genes_per_cell.png",
    }
    molecules = pd.read_csv(dirs.outdir / "num_molecules_per_cell.csv")
    genes = pd.read_csv(dirs.outdir / "num_genes_per_cell.csv")
    assert (molecules["num_of_molecules"].tolist(), genes["num_of_genes"].tolist()) == (
        [3, 3, 0],
        [1, 2, 0],
    )
    assert set(pd.read_csv(dirs.source / "num_genes_per_cell.csv").columns) == {
        "n_genes_per_cell",
        "n_genes_threshold",
    }
