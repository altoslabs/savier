"""Shared values and helpers of the molecule QC cell tests."""

from __future__ import annotations

from pathlib import Path

#: The keys of the nucleus RNA fraction summary, in key order.
NUCLEUS_RNA_KEYS = ["mean", "median", "stdev", "pct_cells_above_60pct", "pct_cells_below_5pct"]


def file_names(directory: Path) -> set[str]:
    """The names of the files in *directory*."""
    return {p.name for p in directory.iterdir()}
