"""Fixtures shared by the image QC tests."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def labelled_scene() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Deterministic label planes plus aligned value planes."""
    rng = np.random.RandomState(1234)
    height, width = 64, 48
    nuclear = np.zeros((height, width), dtype=np.int32)
    # Tall blobs that straddle row blocks; label values are non-consecutive.
    for idx, label in enumerate((3, 7, 8, 15, 42)):
        y0 = idx * 12
        nuclear[y0 : y0 + 14, idx * 9 : idx * 9 + 8] = label

    cell = np.zeros((height, width), dtype=np.int32)
    for idx, label in enumerate((5, 9, 11, 20, 41)):
        y0 = idx * 12
        cell[y0 : y0 + 16, idx * 9 : idx * 9 + 10] = label

    focus = rng.rand(height, width).astype(np.float32) * 100.0
    mean = rng.rand(height, width).astype(np.float32) * 5000.0
    boundary = rng.rand(height, width).astype(np.float32) * 900.0
    intrna = rng.rand(height, width).astype(np.float32) * 700.0
    return nuclear, cell, focus, mean, boundary, intrna
