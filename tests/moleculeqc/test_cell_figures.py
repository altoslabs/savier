"""Tests of savier.moleculeqc.cell_figures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from savier.moleculeqc import cell_figures
from tests.moleculeqc.cell_helpers import file_names

if TYPE_CHECKING:
    from pathlib import Path


def _expected(stems: list[str], pdf: bool) -> set[str]:
    suffixes = (".pdf", ".png") if pdf else (".png",)
    return {f"{stem}{suffix}" for stem in stems for suffix in suffixes}


@pytest.mark.parametrize("pdf", [False, True])
class TestPlots:
    def test_the_cell_size_distribution_has_both_scales(self, tmp_path: Path, pdf: bool) -> None:
        sizes = pd.DataFrame({"cell_id": ["a", "b", "c"], "cell_size": [10.0, 20.0, 60.0]})
        cell_figures.plot_cell_size_distribution(
            sizes, mean=30.0, median=20.0, output_fig_dir=tmp_path, pdf=pdf
        )
        assert file_names(tmp_path) == _expected(
            ["cell_size_distribution", "cell_size_distribution_log"], pdf
        )

    def test_the_nucleus_rna_fraction(self, tmp_path: Path, pdf: bool) -> None:
        cell_figures.plot_nucleus_rna_fraction(pd.Series([0.0, 0.2, 0.7]), tmp_path, pdf=pdf)
        assert file_names(tmp_path) == _expected(
            ["nucleus_molecule_fraction_per_cell_distribution"], pdf
        )

    def test_the_nucleus_area_fraction(self, tmp_path: Path, pdf: bool) -> None:
        cell_figures.plot_nucleus_area_fraction(pd.Series([0.1, np.nan, 0.5]), tmp_path, pdf=pdf)
        assert file_names(tmp_path) == _expected(
            ["nucleus_to_cell_size_fraction_per_cell_distribution"], pdf
        )

    @pytest.mark.parametrize("threshold", [None, 3])
    def test_the_per_cell_counts(self, tmp_path: Path, pdf: bool, threshold: int | None) -> None:
        cell_figures.plot_per_cell_counts(
            np.array([1.0, 4.0, 9.0, 12.0]),
            threshold,
            xlabel="Num. molecules",
            title="Distribution of molecules per Cell",
            stem="num_molecules_per_cell",
            output_fig_dir=tmp_path,
            pdf=pdf,
        )
        assert file_names(tmp_path) == _expected(["num_molecules_per_cell"], pdf)
