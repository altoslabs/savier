"""Molecules per feature: the noise threshold, the retained genes and the per-gene assignment."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from savier.feature_names import neg_mask_for_column
from savier.stats import calculate_noise_bound, ratio_percent

if TYPE_CHECKING:
    from savier.moleculeqc.stream import TranscriptStats

logger = logging.getLogger(__name__)

# Minimum observed molecule count for a gene to enter the per-gene
# unassigned-fraction breakdown.
MIN_GENE_COUNT_FOR_UNASSIGNED = 10


def scaled_noise_threshold(
    nongene_feature_names: pd.Series,
    n_nongene_total: int,
    neg_prefixes: tuple[str, ...],
) -> tuple[float | None, float, int, int]:
    """Noise threshold on the FULL-table scale, from a sampled non-gene column.

    Returns ``(threshold, scale, n_sampled, n_total)``. The threshold is ``None`` when
    no sampled feature is a negative-control probe
    (:func:`savier.feature_names.neg_mask_for_column`): there is no noise model.

    `calculate_noise_bound` is fed negative-control counts drawn from a *sample* of at
    most ``savier.moleculeqc.stream.DEFAULT_SAMPLE_ROWS`` non-gene rows, while the per-gene
    counts it is compared against are exact over the whole table. The threshold is
    scaled up by how much of the non-gene population was sampled.
    """
    sampled = nongene_feature_names
    n_sampled = int(len(sampled))
    n_total = int(max(0, n_nongene_total))
    scale = (n_total / n_sampled) if n_sampled and n_total else 1.0
    # Only negative-control features feed the noise model.
    controls = sampled[neg_mask_for_column(sampled, neg_prefixes)]
    if controls.empty:
        return None, scale, n_sampled, n_total
    _, threshold = calculate_noise_bound(controls.value_counts())
    return float(threshold) * scale, scale, n_sampled, n_total


def noise_threshold(
    tx: TranscriptStats, df_spatial_nongene: pd.DataFrame, neg_prefixes: tuple[str, ...]
) -> tuple[float | None, pd.DataFrame, pd.DataFrame]:
    """Noise threshold on molecules per feature, the per-feature counts and the retained genes.

    Returns ``(threshold, per_feature, retained_genes)``: ``per_feature`` holds
    ``n_molecules`` and ``is_gene`` per feature; ``retained_genes`` the genes above
    the threshold, or every gene when there is no threshold (no negative control).
    """
    threshold, scale, n_sampled, n_total = scaled_noise_threshold(
        df_spatial_nongene["feature_name"],
        n_nongene_total=max(0, tx.n_rows - tx.n_gene_rows),
        neg_prefixes=neg_prefixes,
    )
    per_feature = tx.gene[["n_molecules", "is_gene"]].copy()
    if threshold is None:
        logger.warning(
            "No sampled non-gene molecule has a negative-control prefix in %s: no "
            "noise threshold, every gene is retained",
            neg_prefixes,
        )
        retained_genes = per_feature.query("is_gene == True")
    else:
        logger.info(
            "Noise threshold for genes' molecule count: %.0f molecules "
            "(from %s of %s non-gene molecules, scale x%.2f)",
            threshold,
            f"{n_sampled:,}",
            f"{n_total:,}",
            scale,
        )
        retained_genes = per_feature.query("n_molecules > @threshold and is_gene == True")
    logger.info(
        "Number of genes with a total molecule count higher than the threshold : %s",
        f"{len(retained_genes):,}",
    )
    return threshold, per_feature, retained_genes


def molecules_per_feature_table(per_feature: pd.DataFrame, threshold: float | None) -> pd.DataFrame:
    """The per-feature counts with the noise threshold as a column."""
    table = per_feature.copy()
    table["n_mols_threshold"] = threshold
    return table


@dataclass(frozen=True)
class UnassignedPerGene:
    """Transcripts not assigned to a cell, sample-wide and per gene."""

    #: Percent of all transcripts not assigned to a cell.
    pct_unassigned: float
    #: Coefficient of variation of the per-gene percentages, or None.
    cv: float | None
    #: Genes with at least MIN_GENE_COUNT_FOR_UNASSIGNED molecules:
    #: ``total``, ``unassigned`` and ``perc_unassigned``.
    gated: pd.DataFrame

    def table(self) -> pd.DataFrame:
        """The gated genes, highest percentage first (ties in feature order)."""
        return self.gated.sort_values(
            "perc_unassigned", ascending=False, kind="stable"
        ).reset_index()


def unassigned_per_gene(tx: TranscriptStats) -> UnassignedPerGene:
    """Percent of each gene's transcripts not assigned to a cell, and its spread across genes."""
    genes = tx.gene[tx.gene["is_gene"]]
    per_gene = pd.DataFrame({"total": genes["n_molecules"], "unassigned": genes["n_unassigned"]})
    per_gene["perc_unassigned"] = ratio_percent(per_gene["unassigned"], per_gene["total"])
    gated = per_gene[per_gene["total"] >= MIN_GENE_COUNT_FOR_UNASSIGNED]
    if len(gated) > 1 and gated["perc_unassigned"].mean() > 0:
        cv = float(gated["perc_unassigned"].std() / gated["perc_unassigned"].mean())
    else:
        cv = None
    return UnassignedPerGene(pct_unassigned=float(tx.pct_unassigned), cv=cv, gated=gated)


class FeatureFilter(NamedTuple):
    """Genes at or below the noise threshold, and the gene to non-gene count ratio.

    The "control" in the field names is every non-gene feature (``is_gene`` False),
    not only the negative-control probes of :mod:`savier.feature_names`.
    """

    total_genes_count: int
    #: Genes at or below the threshold; ``None`` without a noise threshold.
    filtered_genes_count: int | None
    median_molecules_per_gene_feature: float | None
    median_molecules_per_control_feature: float | None
    log2_gene_vs_control_median_ratio: float | None


def feature_filter_counts(
    *, n_mols_per_gene_df: pd.DataFrame, n_mols_threshold: float | None
) -> FeatureFilter:
    """Genes at or below the noise threshold, and the gene to non-gene count ratio.

    The "control" features are every non-gene feature (``is_gene`` False).
    """
    # The noise bound applies to genes, not to all features.
    gene_feat = n_mols_per_gene_df.query("is_gene == True")
    ctrl_feat = n_mols_per_gene_df.query("is_gene == False")
    filtered = (
        None
        if n_mols_threshold is None
        else int((gene_feat["n_molecules"] <= n_mols_threshold).sum())
    )
    if len(gene_feat) == 0 or len(ctrl_feat) == 0:
        return FeatureFilter(len(gene_feat), filtered, None, None, None)
    median_gene = float(gene_feat["n_molecules"].median())
    median_ctrl = float(ctrl_feat["n_molecules"].median())
    ratio = float(np.log2(median_gene / median_ctrl)) if median_ctrl > 0 else None
    return FeatureFilter(len(gene_feat), filtered, median_gene, median_ctrl, ratio)
