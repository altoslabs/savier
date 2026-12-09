"""Tests of savier.moleculeqc.quality."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from savier.moleculeqc.quality import quality_sample

COLUMNS = ["qv", "codeword_category", "fov_name", "feature_name"]


def _molecules(category: str, qvs: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "qv": qvs,
            "codeword_category": category,
            "fov_name": "A1",
            "feature_name": f"{category}_1",
        }
    )


@pytest.fixture
def counts() -> pd.Series:
    return pd.Series(
        [50, 9, 7, 3],
        index=["predesigned_gene", "negative_control_probe", "custom_gene", "deprecated_codeword"],
    )


def test_the_categories_list_the_genes_first(counts: pd.Series) -> None:
    order, _ = quality_sample(
        codeword_category_counts=counts,
        df_spatial_gene=_molecules("predesigned_gene", [30.0]),
        df_spatial_nongene=_molecules("negative_control_probe", [10.0]),
    )
    assert order == [
        "predesigned_gene",
        "custom_gene",
        "deprecated_codeword",
        "negative_control_probe",
    ]


def test_the_sample_holds_the_non_gene_rows_then_the_gene_rows(counts: pd.Series) -> None:
    gene = _molecules("predesigned_gene", [30.0, 35.0])
    nongene = _molecules("negative_control_probe", [10.0])
    _, sample = quality_sample(
        codeword_category_counts=counts, df_spatial_gene=gene, df_spatial_nongene=nongene
    )
    pd.testing.assert_frame_equal(sample, pd.concat([nongene, gene]))


def test_a_sample_without_non_gene_rows_is_the_gene_rows(counts: pd.Series) -> None:
    gene = _molecules("predesigned_gene", [30.0, 35.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _, sample = quality_sample(
            codeword_category_counts=counts,
            df_spatial_gene=gene,
            df_spatial_nongene=pd.DataFrame(columns=COLUMNS),
        )
    pd.testing.assert_frame_equal(sample, gene)
