"""Image QC ``evaluate``: its versions step, its recorded distributions, its output clearing.

``evaluate`` starts with :func:`clear_outputs`, which deletes the image QC outputs that its
output directory holds. The output names are in :mod:`savier.layout`
(``IMAGEQC_OUTPUT_FILES``, ``IMAGEQC_OUTPUT_DIRS``).
"""

from __future__ import annotations

from pathlib import Path

from savier.layout import IMAGEQC_OUTPUT_DIRS, IMAGEQC_OUTPUT_FILES, remove_outputs

__all__ = [
    "GPU_MODULE",
    "MORAN_DISTRIBUTIONS",
    "VERSIONED_DISTRIBUTIONS",
    "VERSIONS_STEP",
    "clear_outputs",
]

#: The key of the versions file that image QC ``evaluate`` writes.
VERSIONS_STEP = "savier imageqc evaluate"
#: The distributions, besides savier and Python, whose versions it records.
VERSIONED_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-image",
    "scikit-learn",
    "SimpleITK",
    "tifffile",
    "imagecodecs",
    "zarr",
    "pyarrow",
    "h5py",
    "matplotlib",
    "seaborn",
    "click",
)
#: The module of the GPU path. A GPU run records the installed distributions that provide
#: it (cupy-cuda12x from the gpu extra, or another CuPy wheel).
GPU_MODULE = "cupy"
#: The distributions that Moran's I adds, recorded when the run uses it.
MORAN_DISTRIBUTIONS = ("esda", "libpysal")


def clear_outputs(outdir: str | Path) -> list[Path]:
    """Delete the image QC outputs that *outdir* holds, and nothing else; return them."""
    return remove_outputs(outdir, IMAGEQC_OUTPUT_FILES, IMAGEQC_OUTPUT_DIRS)
