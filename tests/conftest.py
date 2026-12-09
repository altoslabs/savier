"""Shared fixtures for the savier test suite."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

SEED = 42


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a test marked ``gpu`` on a host with fewer CUDA devices than it needs.

    ``@pytest.mark.gpu`` needs one device; ``@pytest.mark.gpu(devices=2)`` needs two.
    """
    marker = item.get_closest_marker("gpu")
    if marker is None:
        return
    from savier.imageqc import backend

    needed = int(marker.kwargs.get("devices", 1))
    found = len(backend.detect_gpu_ids())
    if found < needed:
        pytest.skip(f"needs {needed} CUDA device(s), found {found}")


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded random generator."""
    return np.random.default_rng(SEED)


@pytest.fixture
def noise_tile(rng: np.random.Generator) -> NDArray[np.float32]:
    """A small featureless float32 tile."""
    return rng.random((64, 64), dtype=np.float32)


@pytest.fixture
def structured_tile() -> NDArray[np.float32]:
    """A tile with real spatial structure."""
    yy, xx = np.mgrid[0:64, 0:64]
    tile = np.zeros((64, 64), dtype=np.float32)
    tile += (xx / 63.0).astype(np.float32)  # smooth horizontal ramp
    tile[16:48, 16:48] += 2.0  # a hard-edged bright square
    tile[30:34, :] += 0.5  # a thin horizontal bar
    return tile


@pytest.fixture
def uint16_tile(rng: np.random.Generator) -> NDArray[np.uint16]:
    """A 16-bit tile shaped like real morphology data (bright blob on dim background)."""
    tile = rng.integers(80, 160, size=(64, 64), dtype=np.uint16)
    tile[20:44, 20:44] = rng.integers(3000, 6000, size=(24, 24), dtype=np.uint16)
    return tile


def _molecule_fov(fov_id: str, n: int, pct: float, dev_z: float, mol_z: float) -> dict[str, Any]:
    return {
        "fov_id": fov_id,
        "n_molecules": n,
        "mean_qv": 30.0,
        "pct_above_qv20": pct,
        "dev_z": dev_z,
        "status": "PASS",
        "molecule_dev_z": mol_z,
        "molecule_status": "PASS",
        "pct_unassigned": 50.0,
    }


@pytest.fixture
def molecule_metrics() -> dict[str, Any]:
    """A passing synthetic ``molecule_qc_metrics.json`` mapping with every key the report reads."""
    return {
        "total_molecules": 5_000_000,
        "selected_molecules": 5_000_000,
        "total_features": 600,
        "total_genes_count": 100,
        "filtered_genes_count": 10,
        "retained_genes_count": 90,
        "neg_control_quantile": 40,
        "min_molecules_per_cell": 20,
        "min_genes_per_cell": 15,
        "total_cells": 100_000,
        "pct_molecules_above_qv20": 90.0,
        "codeword_category_counts": {
            "predesigned_gene": 9_900,
            "unassigned_codeword": 50,
            "negative_control_probe": 50,
        },
        "transcript_assignment": {
            "pct_transcripts_unassigned_to_cell": 10.0,
            "unassigned_per_gene_cv": 0.25,
            "per_gene_min_count": 10,
        },
        "bundle_metrics": {
            "nuclear_transcripts_per_100um2": 100.0,
            "segmented_cell_stain_frac": 0.9,
            "stain_definition": "stains_v1",
        },
        "pct_cells_zero_transcripts": 1.0,
        "median_molecules_per_cell": 500,
        "median_genes_per_cell": 200,
        "fov_summary": [
            _molecule_fov("A1", 1000, 80.0, 0.0, 0.0),
            _molecule_fov("A2", 1000, 81.0, 0.5, 0.1),
            _molecule_fov("A3", 1000, 79.0, -0.5, -0.1),
        ],
        "fov_eligible_count": 3,
        "fov_outlier_count": 0,
        "fov_warn_count": 0,
        "fov_pct_fail": 0.0,
        "fov_pct_warn": 0.0,
        "fov_density_dropout_count": 0,
        "fov_density_pct_dropout": 0.0,
        "log2_gene_vs_control_median_ratio": 5.0,
        "median_molecules_per_gene_feature": 800.0,
        "median_molecules_per_control_feature": 12.0,
        "nucleus_to_cell_area_ratio": {"median": 0.3, "pct_cells_above_80pct": 1.0},
        "nucleus_molecule_fraction_summary": {"median": 0.3, "pct_cells_above_60pct": 10.0},
        "median_cell_size": 100.0,
        "cells_without_nucleus": {"pct_cells_no_nucleus": 1.0},
        "xoa_version": "xenium-3.0.0.15",
        "segmentation_software": "Xenium Onboard Analysis v3.0.0",
    }


@pytest.fixture
def image_outputs() -> dict[str, Any]:
    """Passing synthetic image QC outputs: ``roi``, ``intensity``, ``cells`` and ``snr``."""
    channel = {
        "mean": 500.0,
        "critical_threshold": 50.0,
        "pct_warn_threshold": 40.0,
        "pct_fail_threshold": None,
        "pct_tissue_roi_below_critical": 1.0,
        "quality_status": "pass",
    }
    intensity = {
        "_intensity_qc_scope": {"n_rois_used": 100},
        "dapi": dict(channel),
        "boundary": dict(channel, critical_threshold=100.0),
        "intrna": dict(channel, critical_threshold=20.0),
        "overall_quality": "pass",
    }
    snr = {
        "components": {
            "SNR_image_roi_quartile_db": {
                "status": "ok",
                "method": "roi_df_quartiles",
                "snr_db": 30.0,
                "verdict": "PASS",
            },
            "SNR_image_otsu": {
                "status": "ok",
                "method": "per_roi_otsu",
                "snr_db_median": 20.0,
                "verdict": "PASS",
            },
            "SNR_roi_tx": {
                "status": "ok",
                "method": "roi_tx_target_vs_neg",
                "median_roi_tx_snr_ratio": 200.0,
                "median_neg_pct": 0.01,
                "verdict": "PASS",
            },
            "SNR_roi_neg_spatial": {
                "status": "ok",
                "method_primary": "quadrant_spread",
                "quadrant_spread_index": 0.1,
                "moran_note": "skipped (Moran disabled; quadrant summary only)",
                "verdict": "PASS",
            },
        },
        "verdict": {"overall_snr_verdict": "PASS"},
    }
    roi = {
        "roi_size_pixels": 35,
        "xoa_version": "xenium-3.0.0.15",
        "segmentation_software": "Xenium Onboard Analysis v3.0.0",
        "total_rois": 1000,
        "rois_in_tissue": 500,
        "focus_score": {"tissue_median": 150.0, "median": 1.0},
        "tissue_coverage": {"mean": 0.5},
        "tissue_mask_qc": {
            "tissue_mask_generated": True,
            "status": "PASS",
            "rois_in_tissue": 500,
            "total_rois": 1000,
        },
        "stain_percentiles_whole_grid": {
            "dapi": {"p99": 3000.0},
            "boundary": {"p99": 2000.0},
            "intrna": {"p99": 900.0},
        },
        "blur_gmm_2d": {"pct_blurred_gmm": 20.0, "pct_blurred_gmm_tissue_filtered": 10.0},
        "morphology": {
            "edge_zone_frac": 0.1,
            "hole_area_frac": 0.1,
            "usable_tissue_frac": 0.9,
            "cluster_zone_bad_fraction": 0.05,
            "edge_distance_threshold_px_ds": -25.0,
            "hole_distance_threshold_px_ds": -25.0,
            "min_tissue_coverage_for_qc": 0.2,
        },
        "laplacian_sharpness": {
            "n_rois_used": 480,
            "n_boundary_excluded": 0,
            "lap_var_median_raw": 20.0,
            "focus_lap_spearman_corr": 0.8,
            "focus_lap_corr_status": None,
            "component_separation": 2.0,
        },
        "intensity_quality": intensity,
        "snr": snr,
    }
    cells = {
        "total_cells": 1000,
        "ccfs_low_texture_threshold": 0.02,
        "cells_low_nuclear_texture": 10,
        "pct_low_nuclear_texture": 1.0,
        "cells_with_artifacts": 100,
        "clusters_present": [1, 2],
        "pct_cells_below_intensity_DAPI": 1.0,
        "pct_cells_below_intensity_Boundary": 1.0,
        "pct_cells_below_intensity_IntRNA": 1.0,
        "cells_in_low_coverage_tiles": 5,
        "pct_cells_in_low_coverage_tiles": 0.5,
        "cells_blurred_gmm_2d_roi": 50,
        "cells_evaluated_for_blur": 1000,
        "pct_blurred_gmm_2d_roi": 5.0,
        "cluster_blur": {
            "1": {"n_cells": 600, "n_blurred": 30, "pct_blurred": 5.0, "median_ccfs_dapi": 0.25},
            "2": {"n_cells": 400, "n_blurred": 20, "pct_blurred": 5.0, "median_ccfs_dapi": 0.3},
        },
        "cluster_blur_method": "is_blurred_gmm_2d_roi",
        "cluster_ccfs": {
            "1": {"n_cells": 600, "pct_low_texture": 1.0},
            "2": {"n_cells": 400, "pct_low_texture": 1.0},
        },
    }
    return {"roi": roi, "intensity": intensity, "cells": cells, "snr": snr}
