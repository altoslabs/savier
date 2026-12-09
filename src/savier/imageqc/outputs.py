"""The writers of the image QC metrics files."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from numpy.typing import NDArray

from savier.imageqc.blur import TileBlur, blur_threshold_config
from savier.imageqc.cell_metrics import cell_qc_summary, dense_region_summary, image_qc_metrics
from savier.imageqc.geometry import (
    EDGE_DISTANCE_THRESHOLD_PX_DS,
    HOLE_DISTANCE_THRESHOLD_PX_DS,
)
from savier.imageqc.tile_metrics import roi_qc_metrics
from savier.jsonfile import write_json
from savier.layout import (
    BLUR_THRESHOLD_FILE,
    CELL_METRICS_FILE,
    CELL_METRICS_TABLE,
    CELL_TABLE,
    CELL_TABLE_JSON,
    DENSE_REGIONS_TABLE,
    INTENSITY_FILE,
    ROI_COUNT_FILE,
    ROI_METRICS_FILE,
    ROI_SIZE_FILE,
)
from savier.writing import write_csv, write_text

if TYPE_CHECKING:
    from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)


def save_roi_qc_metrics(
    df_grid_roi: pd.DataFrame,
    intensity_stats: dict[str, Any],
    outdir: str | Path,
    roi_size: int,
    snr_summary: dict[str, Any] | None = None,
    distance_map: NDArray[Any] | None = None,
    distance_map2: NDArray[Any] | None = None,
    multistain_whole_sample: NDArray[Any] | None = None,
    multistain_distance_map: NDArray[Any] | None = None,
    multistain_distance_map2: NDArray[Any] | None = None,
    edge_distance_threshold: float = EDGE_DISTANCE_THRESHOLD_PX_DS,
    hole_distance_threshold: float = HOLE_DISTANCE_THRESHOLD_PX_DS,
    segmentation_software: str | None = None,
    xoa_version: str | None = None,
    *,
    image_shape: tuple[int, int],
    min_tissue_coverage_for_qc: float,
    lap_sigma: float,
) -> None:
    """Write :func:`~savier.imageqc.tile_metrics.roi_qc_metrics` to ``outdir/roi_qc_metrics.json``.

    The parameters are those of :func:`~savier.imageqc.tile_metrics.roi_qc_metrics`, plus
    *outdir*.
    """
    roi_metrics = roi_qc_metrics(
        df_grid_roi,
        intensity_stats,
        roi_size,
        snr_summary,
        distance_map,
        distance_map2,
        multistain_whole_sample,
        multistain_distance_map,
        multistain_distance_map2,
        edge_distance_threshold,
        hole_distance_threshold,
        segmentation_software,
        xoa_version,
        image_shape=image_shape,
        min_tissue_coverage_for_qc=min_tissue_coverage_for_qc,
        lap_sigma=lap_sigma,
    )
    metrics_file = Path(outdir) / ROI_METRICS_FILE
    write_json(metrics_file, roi_metrics, nan="token")
    logger.info(f"[OK] Saved tile QC metrics to {metrics_file}")


def save_cell_qc_metrics(new_df: pd.DataFrame, outdir: Path, *, roi_size: int) -> None:
    """Save the cell table to ``image_qc_cell_metrics.csv``, its summary to
    ``image_qc_cell_metrics.json`` and ``roi_size`` (tile edge in pixels) to ``roi_size.txt``."""
    columns = ["cell_id", *new_df.columns.drop("cell_id")]
    write_csv(new_df[columns], outdir / CELL_TABLE, index=False)

    qc_metrics = cell_qc_summary(new_df, roi_size=roi_size)
    write_json(outdir / CELL_TABLE_JSON, qc_metrics, nan="token")

    write_text(outdir / ROI_SIZE_FILE, f"{roi_size}\n")

    logger.info("\n=== IMAGE QC SUMMARY ===")
    logger.info(f"Total cells analyzed: {qc_metrics['total_cells']:,}")
    logger.info(f"Cells with transcripts: {qc_metrics['cells_with_transcripts']:,}")
    logger.info(f"Mean transcript count: {qc_metrics['mean_transcript_count']:.1f}")
    logger.info(f"Mean CCFS DAPI: {qc_metrics['mean_ccfs_dapi']:.6f}")
    logger.info(f"Cells high nuclear texture: {qc_metrics['cells_high_nuclear_texture']:,}")
    logger.info(f"Cells low nuclear texture: {qc_metrics['cells_low_nuclear_texture']:,}")
    logger.info(f"Cells near edge: {qc_metrics['cells_near_edge']:,}")
    logger.info(f"Cells near holes: {qc_metrics['cells_near_holes']:,}")
    logger.info(
        f"Cells with dense intensity regions: {qc_metrics['cells_with_dense_intensity_regions']:,}"
    )
    if (
        "total_dense_intensity_regions" in qc_metrics
        and qc_metrics["total_dense_intensity_regions"] > 0
    ):
        logger.info(
            "Total unique dense intensity regions detected: "
            f"{qc_metrics['total_dense_intensity_regions']}"
        )
        logger.info(
            f"  (Region IDs: {qc_metrics['unique_dense_intensity_regions'][:10]}"
            f"{'...' if len(qc_metrics['unique_dense_intensity_regions']) > 10 else ''})"
        )
    logger.info(f"Clusters present: {qc_metrics['clusters_present']}")
    logger.info(f"Segmentation methods: {qc_metrics['segmentation_methods']}")

    if "mean_dapi_rfs_roi" in qc_metrics:
        logger.info("\n=== TILE-BASED FOCUS SCORE SUMMARY ===")
        logger.info(f"Mean DAPI RFS (tile): {qc_metrics['mean_dapi_rfs_roi']:.6f}")
        logger.info(f"Mean DAPI RFS normalized (tile): {qc_metrics['mean_dapi_rfsnorm_roi']:.6f}")

        if "cells_blurred_gmm_2d_roi" in qc_metrics:
            logger.info("\n--- 2D GMM Classification (Preferred) ---")
            logger.info(
                f"Cells with high focus (2D GMM): {qc_metrics['cells_high_focus_gmm_2d_roi']:,}"
            )
            logger.info(f"Cells blurred (2D GMM): {qc_metrics['cells_blurred_gmm_2d_roi']:,}")
            if "mean_blur_prob_gmm_2d_roi" in qc_metrics:
                logger.info(
                    f"Mean blur probability (2D GMM): {qc_metrics['mean_blur_prob_gmm_2d_roi']:.4f}"
                )

        if "cells_blurred_roi" in qc_metrics:
            logger.info("\n--- Threshold-based Classification (Comparison) ---")
            logger.info(
                f"Cells with high focus (Threshold): {qc_metrics['cells_high_focus_roi']:,}"
            )
            logger.info(f"Cells blurred (Threshold): {qc_metrics['cells_blurred_roi']:,}")

        if (
            "ccfs_vs_rfs_correlation" in qc_metrics
            and qc_metrics["ccfs_vs_rfs_correlation"] is not None
        ):
            logger.info("\n=== METHOD COMPARISON ===")
            logger.info(
                f"Spearman Correlation (CCFS vs RFS): {qc_metrics['ccfs_vs_rfs_correlation']:.4f}"
            )

            if "classification_agreement_gmm_2d" in qc_metrics:
                logger.info("\n--- CCFS vs 2D GMM Agreement (Preferred) ---")
                logger.info(
                    "Classification agreement: "
                    f"{qc_metrics['classification_agreement_gmm_2d'] * 100:.2f}%"
                )
                logger.info(
                    f"  - Agreeing cells: {qc_metrics['classification_agreement_gmm_2d_count']:,}"
                )
                logger.info(
                    "  - Disagreeing cells: "
                    f"{qc_metrics['classification_disagreement_gmm_2d_count']:,}"
                )

            if "classification_agreement" in qc_metrics:
                logger.info("\n--- CCFS vs Threshold Agreement (Comparison) ---")
                logger.info(
                    f"Classification agreement: {qc_metrics['classification_agreement'] * 100:.2f}%"
                )
                logger.info(f"  - Agreeing cells: {qc_metrics['classification_agreement_count']:,}")
                logger.info(
                    f"  - Disagreeing cells: {qc_metrics['classification_disagreement_count']:,}"
                )


def save_blur_threshold_config(
    *,
    blur_prob_threshold: float,
    roi_focus_score_percentile: float,
    roi_intensity_threshold: float,
    blur_component_idx: int | None,
    blur_component_idx_2d: int | None,
    data: dict[str, Any],
    df_grid_roi: pd.DataFrame,
    gmm: GaussianMixture | None,
    gmm_2d: GaussianMixture | None,
    roi_threshold: float,
) -> None:
    """Write ``roi_blur_threshold.json`` and ``roi_count.txt``."""
    threshold_config = blur_threshold_config(
        TileBlur(
            blur_component_idx, blur_component_idx_2d, df_grid_roi, gmm, gmm_2d, roi_threshold
        ),
        blur_prob_threshold=blur_prob_threshold,
        focus_percentile=roi_focus_score_percentile,
        intensity_threshold=roi_intensity_threshold,
    )
    threshold_json = data["outdir"] / BLUR_THRESHOLD_FILE
    write_json(threshold_json, threshold_config, nan="token")
    logger.info(f"Saved tile blur threshold configuration to {threshold_json}")

    roi_count_file = data["outdir"] / ROI_COUNT_FILE
    write_text(roi_count_file, str(len(df_grid_roi)))


def save_image_qc_metrics(
    *,
    ccfs_low_texture_threshold: float,
    min_tissue_coverage: float,
    pick_critical: Callable[[str], float],
    data: dict[str, Any],
    new_df: pd.DataFrame,
) -> None:
    """Write ``image_qc_metrics.json``: the cell-level summary of the run."""
    logger.info("Saving image_qc_metrics.json...")
    qc_metrics = image_qc_metrics(
        new_df,
        ccfs_low_texture_threshold=ccfs_low_texture_threshold,
        min_tissue_coverage=min_tissue_coverage,
        pick_critical=pick_critical,
    )
    write_json(data["outdir"] / CELL_METRICS_FILE, qc_metrics, nan="token")


def save_cell_tables(*, data: dict[str, Any], new_df: pd.DataFrame) -> None:
    """Write ``image_qc_metrics.csv``, with ``cell_id`` first, and the dense intensity
    region table."""
    columns = ["cell_id", *new_df.columns.drop("cell_id")]
    write_csv(new_df[columns], data["outdir"] / CELL_METRICS_TABLE, index=False)
    write_csv(dense_region_summary(new_df), data["outdir"] / DENSE_REGIONS_TABLE, index=False)


def save_intensity_assessment(intensity_stats: dict[str, Any], outdir: Path) -> None:
    """Write ``intensity_assessment.json``: the stain intensity grades of the tiles."""
    write_json(outdir / INTENSITY_FILE, intensity_stats, nan="token")
