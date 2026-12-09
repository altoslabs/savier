"""Synthetic tile and cell tables for the image QC metric tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from savier.imageqc.geometry import MASK_DOWNSAMPLE

TILE = 32
MIN_COV = 0.5


def tile_grid(ny: int = 6, nx: int = 8, seed: int = 0) -> pd.DataFrame:
    """A tile table of *ny* x *nx* tiles with every column roi_qc_metrics reads."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    x1, y1 = xx.ravel() * TILE, yy.ravel() * TILE
    n = x1.size
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x1 + TILE,
            "y1": y1,
            "y2": y1 + TILE,
            "focus_score": rng.random(n),
            "focus_score_norm": rng.normal(size=n),
            "dapi_focus_score": rng.random(n),
            "raw_intensity": rng.uniform(10, 500, n),
            "dapi_intensity": rng.uniform(10, 500, n),
            "boundary_intensity": rng.uniform(10, 500, n),
            "intrna_intensity": np.full(n, np.nan),
            "tissue_coverage": rng.choice([0.0, 0.3, 0.8, 1.0], n),
            "is_blurred_gmm": rng.random(n) < 0.3,
            "is_low_intensity": rng.random(n) < 0.2,
            "blur_prob_gmm": rng.random(n),
            "is_blurred_gmm_2d": rng.random(n) < 0.3,
            "blur_prob_gmm_2d": rng.random(n),
            "dapi_lap_var": rng.uniform(0, 50, n),
            "is_boundary_roi": rng.random(n) < 0.1,
        }
    )


def maps(ny: int = 6, nx: int = 8, seed: int = 0) -> dict[str, np.ndarray]:
    """Down-sampled distance maps and an all-stain mask for :func:`tile_grid`."""
    rng = np.random.default_rng(seed)
    shape = (ny * TILE // MASK_DOWNSAMPLE, nx * TILE // MASK_DOWNSAMPLE)
    return {
        "distance_map": rng.normal(0, 20, shape),
        "distance_map2": rng.normal(0, 20, shape),
        "multistain_whole_sample": rng.random(shape) < 0.7,
        "multistain_distance_map": rng.normal(0, 20, shape),
        "multistain_distance_map2": rng.normal(0, 20, shape),
    }


FLOORS = {"DAPI": 500.0, "boundary": 100.0, "intRNA": 300.0}


def cells(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A cell table with every column the two summaries read."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(n)],
            "transcript_counts": rng.integers(0, 50, n),
            "CCFS_DAPI": rng.random(n),
            "is_near_edge": rng.random(n) < 0.1,
            "is_near_hole": rng.random(n) < 0.1,
            "has_dense_intensity_regions": rng.random(n) < 0.1,
            "has_artifacts": rng.random(n) < 0.1,
            "Cluster_kmeans10": rng.integers(1, 4, n),
            "segmentation_method": "nucleus",
            "mean_intensity": rng.uniform(100, 1000, n),
            "DAPI_RFS_roi": rng.lognormal(2, 1, n),
            "DAPI_RFSnorm_roi": rng.normal(0, 1, n),
            "is_blurred_gmm_2d_roi": rng.random(n) < 0.3,
            "roi_tissue_coverage": rng.choice([0.0, 0.1, 0.6, 1.0], n),
        }
    )
    df["is_low_nuclear_texture"] = df["CCFS_DAPI"] < 0.25
    df["is_high_nuclear_texture"] = ~df["is_low_nuclear_texture"]
    # 0: the cell is in no dense intensity region.
    df["Dense-Intensity-Region-ID"] = np.where(
        df["has_dense_intensity_regions"], rng.integers(1, 4, n), 0
    )
    return df
