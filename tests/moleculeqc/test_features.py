"""Tests of savier.moleculeqc.features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from savier import feature_names
from savier.moleculeqc import features
from savier.moleculeqc.stream import TranscriptStats
from savier.stats import calculate_noise_bound

NEG = feature_names.NEG_CONTROL_PREFIXES


def _stats(gene: pd.DataFrame, n_rows: int = 1000, n_gene_rows: int = 900) -> TranscriptStats:
    return TranscriptStats(
        n_rows=n_rows,
        n_gene_rows=n_gene_rows,
        n_unassigned=100,
        qv_sum=30.0 * n_rows,
        qv_above_threshold=n_rows,
        codeword_counts=pd.Series(dtype=np.int64),
        fov=pd.DataFrame(),
        gene=gene,
        cell_nucleus_fraction=pd.Series(dtype=np.float64),
    )


def _genes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n_molecules": [500, 300, 5, 40, 3, 2],
            "n_unassigned": [50, 3, 1, 4, 0, 1],
            "is_gene": [True, True, True, True, False, False],
        },
        index=pd.Index(
            ["GeneA", "GeneB", "GeneC", "GeneD", "NegControlProbe_1", "NegControlProbe_2"],
            name="feature_name",
        ),
    )


def test_the_noise_threshold_scales_with_the_sampled_share_of_controls() -> None:
    names = pd.Series(["NegControlProbe_1"] * 3 + ["NegControlProbe_2"] * 2 + ["Other"] * 5)
    full, scale, n_sampled, n_total = features.scaled_noise_threshold(
        names, n_nongene_total=20, neg_prefixes=NEG
    )
    alone, *_ = features.scaled_noise_threshold(names, n_nongene_total=10, neg_prefixes=NEG)
    assert (scale, n_sampled, n_total) == (2.0, 10, 20)
    assert alone is not None
    assert full == pytest.approx(2 * alone)


def test_retained_genes_are_the_genes_above_the_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(features, "scaled_noise_threshold", lambda *a, **k: (10.0, 1.0, 5, 5))
    nongene = pd.DataFrame({"feature_name": ["NegControlProbe_1"] * 5})
    threshold, per_feature, retained = features.noise_threshold(_stats(_genes()), nongene, NEG)
    assert threshold == 10.0
    assert list(per_feature.columns) == ["n_molecules", "is_gene"]
    assert list(retained.index) == ["GeneA", "GeneB", "GeneD"]


def test_the_per_feature_table_carries_the_threshold() -> None:
    table = features.molecules_per_feature_table(_genes()[["n_molecules", "is_gene"]], 7.5)
    assert (table["n_mols_threshold"] == 7.5).all()


def test_unassigned_per_gene_gates_on_the_count_and_sorts_stably() -> None:
    result = features.unassigned_per_gene(_stats(_genes()))
    assert result.pct_unassigned == 10.0
    assert list(result.gated.index) == ["GeneA", "GeneB", "GeneD"]  # GeneC has 5 < 10
    assert list(result.table()["feature_name"]) == ["GeneA", "GeneD", "GeneB"]
    pct = result.gated["perc_unassigned"]
    assert result.cv == pytest.approx(pct.std() / pct.mean())


def test_the_gene_to_control_ratio_needs_both_kinds() -> None:
    counts = features.feature_filter_counts(
        n_mols_per_gene_df=_genes()[["n_molecules", "is_gene"]], n_mols_threshold=10
    )
    assert (counts.filtered_genes_count, counts.total_genes_count) == (1, 4)
    assert (
        counts.median_molecules_per_gene_feature,
        counts.median_molecules_per_control_feature,
    ) == (
        170.0,
        2.5,
    )
    assert counts.log2_gene_vs_control_median_ratio == pytest.approx(np.log2(170.0 / 2.5))


class TestNoNegativeControls:
    NAMES = pd.Series(["UnassignedCodeword_1"] * 4)

    def test_there_is_no_noise_threshold(self) -> None:
        threshold, *_ = features.scaled_noise_threshold(
            self.NAMES, n_nongene_total=4, neg_prefixes=NEG
        )
        assert threshold is None

    def test_every_gene_is_retained(self) -> None:
        threshold, _, retained = features.noise_threshold(
            _stats(_genes()), pd.DataFrame({"feature_name": self.NAMES}), NEG
        )
        assert threshold is None
        assert list(retained.index) == ["GeneA", "GeneB", "GeneC", "GeneD"]

    def test_no_gene_count_is_filtered(self) -> None:
        counts = features.feature_filter_counts(
            n_mols_per_gene_df=_genes()[["n_molecules", "is_gene"]], n_mols_threshold=None
        )
        assert (counts.filtered_genes_count, counts.total_genes_count) == (None, 4)


@pytest.mark.parametrize("control", ["Blank-0001", "BLANK_0097", "antisense_PROX1"])
def test_blank_and_antisense_probes_feed_the_noise_model(control: str) -> None:
    names = pd.Series([control] * 3 + ["UnassignedCodeword_1"] * 2)
    threshold, *_ = features.scaled_noise_threshold(names, n_nongene_total=5, neg_prefixes=NEG)
    assert threshold is not None


def test_the_noise_model_counts_the_negative_controls_of_image_qc() -> None:
    names = pd.Series(
        ["NegControlProbe_1"] * 4
        + ["Blank-0001"] * 2
        + ["antisense_X"] * 7
        + ["UnassignedCodeword_1"] * 9
        + ["DeprecatedCodeword_1"] * 5
    )
    threshold, *_ = features.scaled_noise_threshold(
        names, n_nongene_total=len(names), neg_prefixes=NEG
    )
    controls = names[feature_names.neg_mask_for_column(names, NEG)]
    _, expected = calculate_noise_bound(controls.value_counts())
    assert threshold == pytest.approx(float(expected))
