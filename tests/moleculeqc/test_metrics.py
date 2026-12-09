"""Tests of savier.moleculeqc.metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from savier.moleculeqc import metrics
from savier.moleculeqc.features import MIN_GENE_COUNT_FOR_UNASSIGNED, FeatureFilter
from savier.moleculeqc.fov import FovDensity
from tests.moleculeqc.metric_keys import EXPECTED_TOP_LEVEL_KEYS

FOV_ROWS = [{"fov_id": "aa_1", "n_molecules": 10}]


def _inputs(**overrides: Any) -> dict[str, Any]:
    """Keyword arguments of ``molecule_metrics``, with numpy scalars where evaluate passes them."""
    inputs: dict[str, Any] = {
        "total_molecules": np.int64(1000),
        "selected_molecules": 900,
        "total_features": 50,
        "codeword_category_counts": pd.Series(
            [np.int64(800), np.int64(100)], index=["predesigned_gene", "negative_control_probe"]
        ),
        "feature_filter": FeatureFilter(
            total_genes_count=40,
            filtered_genes_count=3,
            median_molecules_per_gene_feature=20.0,
            median_molecules_per_control_feature=2.0,
            log2_gene_vs_control_median_ratio=3.3,
        ),
        "neg_control_quantile": np.float64(7.0),
        "min_molecules_per_cell": np.int64(12),
        "min_genes_per_cell": np.int64(4),
        "retained_genes_count": 37,
        "total_cells": 200,
        "analyzed_genes": 37,
        "pct_molecules_above_qv20": np.float64(91.5),
        "mean_qv": np.float32(30.25),
        "fov": FovDensity(
            eligible_count=4,
            outlier_count=0,
            warn_count=1,
            pct_fail=0.0,
            pct_warn=25.0,
            dropout_count=0,
            pct_dropout=0.0,
            summary=FOV_ROWS,
        ),
        "median_molecules_per_cell": 40,
        "median_genes_per_cell": 15,
        "nucleus_to_cell_area_ratio": {"mean": 0.3},
        "median_cell_size": 120.0,
        "nucleus_molecule_fraction_summary": {"mean": 0.4},
        "pct_transcripts_unassigned_to_cell": 20.0,
        "unassigned_per_gene_cv": 0.1,
        "pct_cells_no_nucleus": 5.0,
        "pct_cells_zero_transcripts": 1.0,
        "bundle_metrics": {"num_cells_detected": 200},
        "xoa_version": "xenium-4.0.1.0",
        "segmentation_software": "Xenium Onboard Analysis",
    }
    return {**inputs, **overrides}


def test_the_keys_are_in_the_order_of_the_metrics_file() -> None:
    assert list(metrics.molecule_metrics(**_inputs())) == EXPECTED_TOP_LEVEL_KEYS[:-1]


def test_numpy_scalars_become_python_numbers() -> None:
    out = metrics.molecule_metrics(**_inputs())
    picked = {
        key: out[key]
        for key in (
            "total_molecules",
            "neg_control_quantile",
            "min_molecules_per_cell",
            "min_genes_per_cell",
            "pct_molecules_above_qv20",
            "mean_qv",
        )
    }
    assert picked == {
        "total_molecules": 1000,
        "neg_control_quantile": 7,
        "min_molecules_per_cell": 12,
        "min_genes_per_cell": 4,
        "pct_molecules_above_qv20": 91.5,
        "mean_qv": 30.25,
    }
    assert [type(v) for v in picked.values()] == [int, int, int, int, float, float]


def test_the_codeword_counts_keep_their_order_as_python_ints() -> None:
    counts = metrics.molecule_metrics(**_inputs())["codeword_category_counts"]
    assert counts == {"predesigned_gene": 800, "negative_control_probe": 100}
    assert list(counts) == ["predesigned_gene", "negative_control_probe"]
    assert {type(v) for v in counts.values()} == {int}


@pytest.mark.parametrize(
    "key",
    [
        "neg_control_quantile",
        "min_molecules_per_cell",
        "min_genes_per_cell",
        "median_cell_size",
        "pct_cells_zero_transcripts",
        "xoa_version",
    ],
)
def test_a_value_that_is_not_computable_stays_none(key: str) -> None:
    assert metrics.molecule_metrics(**_inputs(**{key: None}))[key] is None


def test_the_records_fill_their_keys() -> None:
    out = metrics.molecule_metrics(**_inputs())
    assert (out["filtered_genes_count"], out["log2_gene_vs_control_median_ratio"]) == (3, 3.3)
    assert (out["fov_summary"], out["fov_warn_count"], out["fov_density_pct_dropout"]) == (
        FOV_ROWS,
        1,
        0.0,
    )


def test_the_nested_blocks() -> None:
    out = metrics.molecule_metrics(**_inputs(unassigned_per_gene_cv=None))
    assert out["transcript_assignment"] == {
        "pct_transcripts_unassigned_to_cell": 20.0,
        "unassigned_per_gene_cv": None,
        "per_gene_min_count": MIN_GENE_COUNT_FOR_UNASSIGNED,
    }
    assert out["cells_without_nucleus"] == {
        "pct_cells_no_nucleus": 5.0,
        "denominator": "cells_with_total_counts_gt_0",
    }
