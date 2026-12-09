"""The cell-level QC summaries: ``image_qc_cell_metrics.json`` and ``image_qc_metrics.json``.

Pure functions of the cell table; outputs.py writes them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, SupportsInt, cast

import numpy as np
import pandas as pd

from savier.imageqc.geometry import MAJORITY_TISSUE_COVERAGE
from savier.imageqc.outliers import detect_cluster_outliers
from savier.stats import percent


def cell_qc_summary(new_df: pd.DataFrame, *, roi_size: int) -> dict[str, Any]:
    """The summary of the cell table in ``image_qc_cell_metrics.json``.

    The tile focus keys are there only when the cells carry the tile scores
    (``DAPI_RFS_roi``).
    """
    qc_metrics: dict[str, Any] = {
        "total_cells": len(new_df),
        "cells_with_transcripts": len(new_df[new_df["transcript_counts"] > 0]),
        "mean_transcript_count": float(new_df["transcript_counts"].mean()),
        "median_transcript_count": float(new_df["transcript_counts"].median()),
        "std_transcript_count": float(new_df["transcript_counts"].std()),
        "mean_ccfs_dapi": float(new_df["CCFS_DAPI"].mean()),
        "cells_high_nuclear_texture": len(new_df[new_df["is_high_nuclear_texture"]]),
        "cells_low_nuclear_texture": len(new_df[new_df["is_low_nuclear_texture"]]),
        "cells_near_edge": len(new_df[new_df["is_near_edge"]]),
        "cells_near_holes": len(new_df[new_df["is_near_hole"]]),
        "cells_with_dense_intensity_regions": len(new_df[new_df["has_dense_intensity_regions"]]),
        "unique_dense_intensity_regions": sorted(
            new_df["Dense-Intensity-Region-ID"].unique().tolist()
        ),
        "total_dense_intensity_regions": len(
            new_df[new_df["Dense-Intensity-Region-ID"] > 0]["Dense-Intensity-Region-ID"].unique()
        ),
        "clusters_present": sorted(new_df["Cluster_kmeans10"].unique().tolist()),
        "segmentation_methods": sorted(new_df["segmentation_method"].unique().tolist()),
    }

    if "DAPI_RFS_roi" in new_df.columns:
        qc_metrics["roi_size_used"] = int(roi_size)
        qc_metrics["mean_dapi_rfs_roi"] = float(new_df["DAPI_RFS_roi"].mean())
        qc_metrics["median_dapi_rfs_roi"] = float(new_df["DAPI_RFS_roi"].median())
        qc_metrics["mean_dapi_rfsnorm_roi"] = float(new_df["DAPI_RFSnorm_roi"].mean())
        qc_metrics["median_dapi_rfsnorm_roi"] = float(new_df["DAPI_RFSnorm_roi"].median())

        if "is_blurred_gmm_2d_roi" in new_df.columns:
            qc_metrics["cells_high_focus_gmm_2d_roi"] = len(
                new_df[~new_df["is_blurred_gmm_2d_roi"]]
            )
            qc_metrics["cells_blurred_gmm_2d_roi"] = len(new_df[new_df["is_blurred_gmm_2d_roi"]])
            if "blur_prob_gmm_2d_roi" in new_df.columns:
                valid_probs = new_df["blur_prob_gmm_2d_roi"].dropna()
                if len(valid_probs) > 0:
                    qc_metrics["mean_blur_prob_gmm_2d_roi"] = float(valid_probs.mean())
                    qc_metrics["median_blur_prob_gmm_2d_roi"] = float(valid_probs.median())

        if "is_blurred_roi" in new_df.columns:
            qc_metrics["cells_high_focus_roi"] = len(new_df[new_df["is_high_focus_roi"]])
            qc_metrics["cells_blurred_roi"] = len(new_df[new_df["is_blurred_roi"]])

        # Nucleus-based vs tile-based focus: Spearman correlation and class agreement.
        if "CCFS_DAPI" in new_df.columns and "DAPI_RFSnorm_roi" in new_df.columns:
            correlation = new_df["CCFS_DAPI"].corr(new_df["DAPI_RFSnorm_roi"], method="spearman")
            qc_metrics["ccfs_vs_rfs_correlation"] = (
                float(correlation) if not np.isnan(correlation) else None
            )
            qc_metrics["ccfs_vs_rfs_correlation_method"] = "spearman"

            if "is_low_nuclear_texture" in new_df.columns:
                if "is_blurred_gmm_2d_roi" in new_df.columns:
                    agreement_gmm_2d = (
                        new_df["is_low_nuclear_texture"] == new_df["is_blurred_gmm_2d_roi"]
                    ).sum()
                    agreement_rate_gmm_2d = agreement_gmm_2d / len(new_df)
                    qc_metrics["classification_agreement_gmm_2d"] = float(agreement_rate_gmm_2d)
                    qc_metrics["classification_agreement_gmm_2d_count"] = int(agreement_gmm_2d)
                    qc_metrics["classification_disagreement_gmm_2d_count"] = int(
                        len(new_df) - agreement_gmm_2d
                    )

                if "is_blurred_roi" in new_df.columns:
                    agreement = (new_df["is_low_nuclear_texture"] == new_df["is_blurred_roi"]).sum()
                    agreement_rate = agreement / len(new_df)
                    qc_metrics["classification_agreement"] = float(agreement_rate)
                    qc_metrics["classification_agreement_count"] = int(agreement)
                    qc_metrics["classification_disagreement_count"] = int(len(new_df) - agreement)

    return qc_metrics


def image_qc_metrics(
    new_df: pd.DataFrame,
    *,
    ccfs_low_texture_threshold: float,
    min_tissue_coverage: float,
    pick_critical: Callable[[str], float],
) -> dict[str, Any]:
    """The cell-level summary of the run in ``image_qc_metrics.json``.

    *pick_critical* gives the intensity floor of a channel (the XOA-version floor of the
    tile intensity grade); *min_tissue_coverage* is the solid-tissue cut of the blur share.
    """
    n_total = len(new_df)
    n_ccfs_low_texture = int(new_df["is_low_nuclear_texture"].sum())
    qc_metrics: dict[str, Any] = {
        "total_cells": n_total,
        "cells_with_transcripts": len(new_df[new_df["transcript_counts"] > 0]),
        "mean_transcript_count": float(new_df["transcript_counts"].mean()),
        "median_transcript_count": float(new_df["transcript_counts"].median()),
        "mean_ccfs_dapi": float(new_df["CCFS_DAPI"].mean()),
        "median_ccfs_dapi": float(new_df["CCFS_DAPI"].median()),
        "ccfs_low_texture_threshold": float(ccfs_low_texture_threshold),
        "cells_high_nuclear_texture": len(new_df[new_df["is_high_nuclear_texture"]]),
        "cells_low_nuclear_texture": n_ccfs_low_texture,
        "pct_low_nuclear_texture": round(percent(n_ccfs_low_texture, n_total), 4)
        if n_total > 0
        else 0.0,
        "cells_near_edge": len(new_df[new_df["is_near_edge"]]),
        "cells_near_holes": len(new_df[new_df["is_near_hole"]]),
        "cells_with_artifacts": int(new_df["has_artifacts"].sum()),
        "clusters_present": sorted(new_df["Cluster_kmeans10"].unique().tolist()),
        "segmentation_methods": sorted(new_df["segmentation_method"].unique().tolist()),
    }
    # The DAPI column `mean_intensity` has no suffix; its keys add `_DAPI`.
    for _src_col, _agg_key_base, _decimals in (
        ("mean_intensity", "intensity_DAPI", 4),
        ("mean_intensity_Boundary", "intensity_Boundary", 4),
        ("mean_intensity_IntRNA", "intensity_IntRNA", 4),
        ("area_nucleus", "area_nucleus", 2),
        ("area_cell", "area_cell", 2),
    ):
        if _src_col not in new_df.columns:
            continue
        _series = new_df[_src_col]
        _mean = _series.mean()
        _median = _series.median()
        if pd.notna(_mean):
            qc_metrics[f"mean_{_agg_key_base}"] = round(float(_mean), _decimals)
        if pd.notna(_median):
            qc_metrics[f"median_{_agg_key_base}"] = round(float(_median), _decimals)

    # % cells below the per-channel intensity floor.
    # Uses the SAME XOA-version-specific floors as the tile-level intensity QC
    # (via pick_critical). NaN-intensity cells are excluded from the
    # numerator (NaN < cutoff → False) but stay in the n_total denominator.
    if n_total > 0:
        _cell_intensity_emissions = (
            (
                "mean_intensity",
                pick_critical("DAPI"),
                "pct_cells_below_intensity_DAPI",
            ),
            (
                "mean_intensity_Boundary",
                pick_critical("boundary"),
                "pct_cells_below_intensity_Boundary",
            ),
            (
                "mean_intensity_IntRNA",
                pick_critical("intRNA"),
                "pct_cells_below_intensity_IntRNA",
            ),
        )
        for _src_col, _cutoff, _emit_key in _cell_intensity_emissions:
            if _src_col not in new_df.columns:
                continue
            _n_below = int((new_df[_src_col] < _cutoff).sum())
            qc_metrics[_emit_key] = round(percent(_n_below, n_total), 4)

    # % cells in low-coverage tiles (roi_tissue_coverage < MAJORITY_TISSUE_COVERAGE).
    # NaN coverage cells are excluded (NaN < 0.5 → False), so
    # the count reflects only cells with assigned ROI tile coverage data.
    # NOT disjoint from cells_evaluated_for_blur below, which uses
    # min_tissue_coverage_for_intensity_qc as its floor.
    # roi_tissue_coverage here is DAPI-based.
    if n_total > 0:
        _n_low_cov = int((new_df["roi_tissue_coverage"] < MAJORITY_TISSUE_COVERAGE).sum())
        qc_metrics["cells_in_low_coverage_tiles"] = _n_low_cov
        qc_metrics["pct_cells_in_low_coverage_tiles"] = round(percent(_n_low_cov, n_total), 4)

    # GMM-ROI blur metrics (if cell-to-ROI mapping was performed).
    # pct_blurred_gmm_2d_roi is reported over SOLID-tissue cells
    # (roi_tissue_coverage >= min_tissue_coverage_for_intensity_qc).
    # The all-cells value is also emitted.
    if "is_blurred_gmm_2d_roi" in new_df.columns:
        _blur = new_df["is_blurred_gmm_2d_roi"]
        _n_blur_all = int(_blur.sum())
        qc_metrics["pct_blurred_gmm_2d_roi_all_cells"] = (
            round(percent(_n_blur_all, n_total), 4) if n_total > 0 else 0.0
        )
        _solid = new_df["roi_tissue_coverage"] >= min_tissue_coverage
        _n_solid = int(_solid.sum())
        n_gmm = int(_blur[_solid].sum())
        qc_metrics["cells_blurred_gmm_2d_roi"] = n_gmm
        qc_metrics["cells_evaluated_for_blur"] = _n_solid
        qc_metrics["pct_blurred_gmm_2d_roi"] = (
            round(percent(n_gmm, _n_solid), 4) if _n_solid > 0 else 0.0
        )
        qc_metrics["pct_blurred_gmm_2d_roi_denominator"] = (
            f"solid_tissue_cells_coverage_ge_{min_tissue_coverage:g}"
        )
        agreement = int((new_df["is_low_nuclear_texture"] == new_df["is_blurred_gmm_2d_roi"]).sum())
        qc_metrics["ccfs_gmm_agreement_pct"] = (
            round(percent(agreement, n_total), 4) if n_total > 0 else 0.0
        )
    # Per-cluster blur stats for cluster-outlier detection
    if "Cluster_kmeans10" in new_df.columns:
        blur_col = (
            "is_blurred_gmm_2d_roi"
            if "is_blurred_gmm_2d_roi" in new_df.columns
            else "is_low_nuclear_texture"
        )
        cluster_blur = _cluster_shares(new_df, blur_col, "n_blurred", "pct_blurred")
        qc_metrics["cluster_blur"] = cluster_blur
        qc_metrics["cluster_blur_method"] = blur_col
        # Flag clusters that stand apart from the rest (robust MAD z-score +
        # absolute floor). See detect_cluster_outliers.
        outlier_clusters = detect_cluster_outliers(cluster_blur, "pct_blurred")
        if outlier_clusters:
            qc_metrics["cluster_blur_outliers"] = outlier_clusters

    # Per-cluster CCFS-low-texture stats for cluster-outlier detection.
    # Parallel to cluster_blur above, but always derived from
    # is_low_nuclear_texture.
    if "Cluster_kmeans10" in new_df.columns and "is_low_nuclear_texture" in new_df.columns:
        cluster_ccfs = _cluster_shares(
            new_df, "is_low_nuclear_texture", "n_low_texture", "pct_low_texture"
        )
        qc_metrics["cluster_ccfs"] = cluster_ccfs
        # Same robust rule as cluster_blur. The absolute floor backstops the
        # MAD=0 case.
        ccfs_outlier_clusters = detect_cluster_outliers(cluster_ccfs, "pct_low_texture")
        if ccfs_outlier_clusters:
            qc_metrics["cluster_ccfs_outliers"] = ccfs_outlier_clusters

    return qc_metrics


def _cluster_shares(
    new_df: pd.DataFrame, flag_col: str, count_key: str, pct_key: str
) -> dict[int, dict[str, Any]]:
    """Per cluster: cells, flagged cells (*flag_col*), their share in % and the median CCFS."""
    shares: dict[int, dict[str, Any]] = {}
    for cl, grp in new_df.groupby("Cluster_kmeans10"):
        n_cl = len(grp)
        n_flag = int(grp[flag_col].sum())
        shares[int(cast(SupportsInt, cl))] = {
            "n_cells": n_cl,
            count_key: n_flag,
            pct_key: round(percent(n_flag, n_cl), 2) if n_cl > 0 else 0.0,
            "median_ccfs_dapi": round(float(grp["CCFS_DAPI"].median()), 4)
            if not pd.isna(grp["CCFS_DAPI"].median())
            else 0.0,
        }
    return shares


def dense_region_summary(new_df: pd.DataFrame) -> pd.DataFrame:
    """One row per dense intensity region: its cell count, mean position and an empty
    ``annotation`` column."""
    region_summary = (
        new_df[new_df["Dense-Intensity-Region-ID"] > 0]
        .groupby("Dense-Intensity-Region-ID")
        .agg({"cell_id": "count", "x": "mean", "y": "mean"})
        .reset_index()
    )
    region_summary.columns = [
        "Dense-Intensity-Region-ID",
        "cell_count",
        "mean_x",
        "mean_y",
    ]
    region_summary = region_summary.sort_values("Dense-Intensity-Region-ID")
    region_summary["annotation"] = ""
    return region_summary
