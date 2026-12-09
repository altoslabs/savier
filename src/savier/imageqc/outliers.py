"""Per-cluster outlier detection of the cell-level rates."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "CLUSTER_OUTLIER_FLOOR_PCT",
    "CLUSTER_OUTLIER_MAD_SCALE",
    "CLUSTER_OUTLIER_MAD_Z",
    "CLUSTER_OUTLIER_MIN_CELLS",
    "CLUSTER_OUTLIER_MIN_CLUSTERS",
    "detect_cluster_outliers",
]

# Per-cluster outlier detection (cluster_blur_outliers / cluster_ccfs_outliers).
# A cluster is flagged when its blur (or low-texture) rate is both a robust
# statistical outlier among the sample's clusters AND at or above an absolute floor.
CLUSTER_OUTLIER_MIN_CELLS = 50  # ignore tiny clusters

CLUSTER_OUTLIER_MIN_CLUSTERS = 5

CLUSTER_OUTLIER_FLOOR_PCT = 15.0  # absolute minimum % to ever flag

CLUSTER_OUTLIER_MAD_Z = 3.5  # modified (MAD-based) z-score cutoff

CLUSTER_OUTLIER_MAD_SCALE = 1.4826  # MAD to standard deviation of a normal distribution


def detect_cluster_outliers(
    cluster_stats: dict[int, dict[str, Any]], pct_key: str
) -> dict[int, dict[str, Any]]:
    """Flag clusters that stand apart from the rest of the sample.

    A cluster is flagged when its percentage (``pct_key``) is at least
    ``CLUSTER_OUTLIER_FLOOR_PCT`` AND it is a robust statistical outlier vs the
    other clusters, measured by a modified z-score ``(x - median) / (1.4826 *
    MAD) > CLUSTER_OUTLIER_MAD_Z``. When the MAD degenerates to 0, the floor
    alone decides. Needs at least ``CLUSTER_OUTLIER_MIN_CLUSTERS`` clusters
    with ``>= CLUSTER_OUTLIER_MIN_CELLS`` cells; below that, nothing is flagged.

    Parameters
    ----------
    cluster_stats : dict[int, dict]
        Per-cluster stats, e.g. ``{cluster_id: {"n_cells": int, pct_key: float}}``.
    pct_key : str
        Key holding the percentage to test ("pct_blurred" or "pct_low_texture").

    Returns
    -------
    dict[int, dict]
        Subset of ``cluster_stats`` for flagged clusters, full stats retained.
    """
    eligible = {
        cl: s for cl, s in cluster_stats.items() if s.get("n_cells", 0) >= CLUSTER_OUTLIER_MIN_CELLS
    }
    if len(eligible) < CLUSTER_OUTLIER_MIN_CLUSTERS:
        return {}
    vals = np.array([eligible[cl][pct_key] for cl in eligible], dtype=float)
    med = float(np.median(vals))
    mad = CLUSTER_OUTLIER_MAD_SCALE * float(np.median(np.abs(vals - med)))
    flagged: dict[int, dict[str, Any]] = {}
    for cl, s in eligible.items():
        x = s[pct_key]
        if x < CLUSTER_OUTLIER_FLOOR_PCT:
            continue
        if mad <= 0 or (x - med) / mad > CLUSTER_OUTLIER_MAD_Z:
            flagged[cl] = s
    return flagged
