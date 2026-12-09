"""Tests of savier.moleculeqc.figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from savier.moleculeqc import figures


def test_the_per_feature_density_writes_pdf_and_png(tmp_path: Path) -> None:
    per_feature = pd.DataFrame(
        {"n_molecules": [500, 300, 40, 30, 3, 2], "is_gene": [True] * 4 + [False] * 2}
    )
    figures.plot_molecules_per_feature(per_feature, 10.0, tmp_path, pdf=True)
    assert {p.name for p in tmp_path.iterdir()} == {
        "num_molecules_per_feature.pdf",
        "num_molecules_per_feature.png",
    }


def test_the_unassigned_histogram_writes_pdf_and_png(tmp_path: Path) -> None:
    figures.plot_unassigned_per_gene(pd.Series([1.0, 5.0, 10.0, 12.0]), 7.0, tmp_path, pdf=True)
    assert {p.name for p in tmp_path.iterdir()} == {
        "unassigned_per_gene.pdf",
        "unassigned_per_gene.png",
    }


def _molecules(category: str, qvs: list[float], fov: str = "A1") -> pd.DataFrame:
    return pd.DataFrame(
        {"qv": qvs, "codeword_category": category, "fov_name": fov, "feature_name": "f"}
    )


def test_the_category_violin_writes_pdf_and_png(tmp_path: Path) -> None:
    sample = pd.concat(
        [
            _molecules("negative_control_probe", [8.0, 12.0, 15.0]),
            _molecules("predesigned_gene", [30.0, 35.0, 38.0]),
        ]
    )
    figures.plot_quality_by_category(
        ["predesigned_gene", "negative_control_probe"], sample, tmp_path, pdf=True
    )
    assert {p.name for p in tmp_path.iterdir()} == {
        "quality_distributions_comprehensive.pdf",
        "quality_distributions_comprehensive.png",
    }


def test_the_fov_violin_writes_only_the_png_without_pdf(tmp_path: Path) -> None:
    genes = pd.concat(
        [
            _molecules("predesigned_gene", [30.0, 35.0, 38.0], "A1"),
            _molecules("predesigned_gene", [20.0, 25.0, 28.0], "B2"),
        ]
    )
    figures.plot_quality_by_fov(genes, tmp_path, pdf=False)
    assert {p.name for p in tmp_path.iterdir()} == {"quality_by_fov.png"}
