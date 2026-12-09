"""Molecule QC ``evaluate``: its versions step, its recorded distributions, its output clearing.

``evaluate`` starts with :func:`clear_outputs`, which deletes the molecule QC outputs that
its output directory holds. The output names are in :mod:`savier.layout`
(``MOLECULEQC_OUTPUT_FILES``, ``MOLECULEQC_OUTPUT_DIRS``).
"""

from __future__ import annotations

from pathlib import Path

from savier.layout import MOLECULEQC_OUTPUT_DIRS, MOLECULEQC_OUTPUT_FILES, remove_outputs

__all__ = [
    "VERSIONED_DISTRIBUTIONS",
    "VERSIONS_STEP",
    "clear_outputs",
]

#: The key of the versions file that molecule QC ``evaluate`` writes.
VERSIONS_STEP = "savier moleculeqc evaluate"
#: The distributions, besides savier and Python, whose versions it records.
VERSIONED_DISTRIBUTIONS = (
    "matplotlib",
    "numpy",
    "pandas",
    "scipy",
    "seaborn",
    "scanpy",
    "anndata",
    "h5py",
    "pyarrow",
)


def clear_outputs(outdir: str | Path) -> list[Path]:
    """Delete the molecule QC outputs that *outdir* holds, and nothing else; return them."""
    return remove_outputs(outdir, MOLECULEQC_OUTPUT_FILES, MOLECULEQC_OUTPUT_DIRS)
