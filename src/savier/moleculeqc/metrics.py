"""The ``molecule_qc_metrics.json`` mapping of the molecule QC, from computed values.

:func:`molecule_metrics` reads no file. Its key order is the key order of the JSON file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from savier.moleculeqc.features import MIN_GENE_COUNT_FOR_UNASSIGNED

if TYPE_CHECKING:
    import pandas as pd

    from savier.moleculeqc.features import FeatureFilter
    from savier.moleculeqc.fov import FovDensity

__all__ = ["molecule_metrics"]


def molecule_metrics(
    *,
    total_molecules: int,
    selected_molecules: int,
    total_features: int,
    codeword_category_counts: pd.Series,
    feature_filter: FeatureFilter,
    neg_control_quantile: float | None,
    min_molecules_per_cell: int | None,
    min_genes_per_cell: int | None,
    retained_genes_count: int,
    total_cells: int,
    analyzed_genes: int,
    pct_molecules_above_qv20: float,
    mean_qv: float,
    fov: FovDensity,
    median_molecules_per_cell: int,
    median_genes_per_cell: int,
    nucleus_to_cell_area_ratio: dict[str, float | None],
    median_cell_size: float | None,
    nucleus_molecule_fraction_summary: dict[str, float | None],
    pct_transcripts_unassigned_to_cell: float,
    unassigned_per_gene_cv: float | None,
    pct_cells_no_nucleus: float | None,
    pct_cells_zero_transcripts: float | None,
    bundle_metrics: dict[str, Any],
    xoa_version: str | None,
    segmentation_software: str,
) -> dict[str, Any]:
    """The molecule QC metrics, without the ``grading`` block, in the key order of the JSON file.

    ``pct_transcripts_unassigned_to_cell`` and the per-gene unassigned percent follow
    SegTraQ (Lazic, Meyer-Bender, Emons; github.com/LazDaria/SegTraQ, MIT).

    Args:
        total_molecules: Rows of ``transcripts.parquet``.
        selected_molecules: Rows that the analysis read.
        total_features: Features of the transcript table.
        codeword_category_counts: Molecules per codeword category.
        feature_filter: Genes at or below the noise threshold and the shift from the
            non-gene features (the "control" fields) to the genes.
        neg_control_quantile: The noise threshold; None without a negative control.
        min_molecules_per_cell: Minimum molecules per cell; None when not computable
            (see :func:`savier.moleculeqc.cells.min_count_threshold`).
        min_genes_per_cell: Minimum genes per cell; None when not computable.
        retained_genes_count: Genes above the noise threshold.
        total_cells: Cells of the cell-feature matrix.
        analyzed_genes: Retained genes of the cell-feature matrix.
        pct_molecules_above_qv20: Percent of molecules with QV above 20.
        mean_qv: Mean QV of the molecules.
        fov: Per-FoV summary rows and their roll-ups.
        median_molecules_per_cell: Median molecules per cell.
        median_genes_per_cell: Median genes per cell.
        nucleus_to_cell_area_ratio: Summary of the nucleus-to-cell area ratio.
        median_cell_size: Median cell size; None without a cell.
        nucleus_molecule_fraction_summary: Summary of the nucleus RNA fraction.
        pct_transcripts_unassigned_to_cell: Percent of transcripts not assigned to a cell.
        unassigned_per_gene_cv: Spread of the per-gene unassigned percent, or None.
        pct_cells_no_nucleus: Percent of transcript-carrying cells without a nucleus.
        pct_cells_zero_transcripts: Percent of cells without a gene transcript; None
            without ``transcript_counts``.
        bundle_metrics: The 10x metrics of ``metrics_summary.csv``.
        xoa_version: The onboard analysis version of the bundle, e.g. ``"xenium-4.0.1.0"``.
        segmentation_software: The software that segmented the bundle.
    """
    return {
        "total_molecules": int(total_molecules),
        "selected_molecules": int(selected_molecules),
        "total_features": int(total_features),
        "total_genes_count": feature_filter.total_genes_count,
        "filtered_genes_count": feature_filter.filtered_genes_count,
        "codeword_category_counts": {str(k): int(v) for k, v in codeword_category_counts.items()},
        "neg_control_quantile": (
            None if neg_control_quantile is None else int(neg_control_quantile)
        ),
        "min_molecules_per_cell": (
            int(min_molecules_per_cell) if min_molecules_per_cell is not None else None
        ),
        "min_genes_per_cell": (int(min_genes_per_cell) if min_genes_per_cell is not None else None),
        "retained_genes_count": retained_genes_count,
        "total_cells": int(total_cells),
        "analyzed_genes": int(analyzed_genes),
        "pct_molecules_above_qv20": float(pct_molecules_above_qv20),
        "mean_qv": float(mean_qv),
        "fov_summary": fov.summary,
        "fov_eligible_count": fov.eligible_count,
        "fov_outlier_count": fov.outlier_count,
        "fov_warn_count": fov.warn_count,
        "fov_pct_fail": fov.pct_fail,
        "fov_pct_warn": fov.pct_warn,
        "median_molecules_per_cell": median_molecules_per_cell,
        "median_genes_per_cell": median_genes_per_cell,
        "nucleus_to_cell_area_ratio": nucleus_to_cell_area_ratio,
        "median_cell_size": median_cell_size,
        "nucleus_molecule_fraction_summary": nucleus_molecule_fraction_summary,
        "median_molecules_per_gene_feature": feature_filter.median_molecules_per_gene_feature,
        "median_molecules_per_control_feature": feature_filter.median_molecules_per_control_feature,
        "log2_gene_vs_control_median_ratio": feature_filter.log2_gene_vs_control_median_ratio,
        "transcript_assignment": {
            "pct_transcripts_unassigned_to_cell": pct_transcripts_unassigned_to_cell,
            "unassigned_per_gene_cv": unassigned_per_gene_cv,
            "per_gene_min_count": MIN_GENE_COUNT_FOR_UNASSIGNED,
        },
        "cells_without_nucleus": {
            "pct_cells_no_nucleus": pct_cells_no_nucleus,
            "denominator": "cells_with_total_counts_gt_0",
        },
        "pct_cells_zero_transcripts": pct_cells_zero_transcripts,
        "fov_density_dropout_count": fov.dropout_count,
        "fov_density_pct_dropout": fov.pct_dropout,
        "bundle_metrics": bundle_metrics,
        "xoa_version": xoa_version,
        "segmentation_software": segmentation_software,
    }
