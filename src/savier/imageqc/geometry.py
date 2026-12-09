"""Scales and cuts that the image analysis uses and that its report states.

The report reads them from here.
"""

from __future__ import annotations

__all__ = [
    "DAPI_LOW_INTENSITY_FLOOR",
    "EDGE_DISTANCE_THRESHOLD_PX_DS",
    "FOCUS_NORM_THRESHOLD",
    "HOLE_DISTANCE_THRESHOLD_PX_DS",
    "MAJORITY_TISSUE_COVERAGE",
    "MASK_DOWNSAMPLE",
    "SNR_NEG_FRACTION_VMAX",
    "SNR_RATIO_VMAX",
    "SNR_RATIO_VMIN",
    "UNIFORM_CV",
]

#: The tissue masks and distance maps are built at 1/MASK_DOWNSAMPLE of the
#: morphology resolution.
MASK_DOWNSAMPLE = 8

#: Signed distance, in mask pixels, inside which a tile counts as near the tissue
#: edge (edge zone) or near a hole (hole area).
EDGE_DISTANCE_THRESHOLD_PX_DS = -25.0
HOLE_DISTANCE_THRESHOLD_PX_DS = -25.0

#: A majority-tissue tile has more than this fraction of tissue. The tile figures and
#: the SNR heat map show only majority-tissue tiles, and the cell metrics count a cell
#: whose tile has less than this fraction as a cell in a low-coverage tile (a tile at
#: exactly this fraction is neither). The graded tile metrics use
#: another, lower gate: ``min_tissue_coverage_for_intensity_qc`` of the threshold file
#: (graded intensity, the blur GMM scope and usable tissue).
MAJORITY_TISSUE_COVERAGE = 0.5

#: The per-tile DAPI floor of the usable-tissue and low-quality-zone metrics only. The
#: is_low_intensity column uses roi_intensity_threshold for the 1D-GMM tissue scope.
DAPI_LOW_INTENSITY_FLOOR = 50.0

#: Normalised focus score at or below which a tile is low nuclear texture in the tile
#: figure tables; the focus heat map without a focus map marks it on its colour bar.
FOCUS_NORM_THRESHOLD = -1.0

#: Coefficient of variation below which the focus and Laplacian values of a slide count as
#: uniform; the focus-Laplacian correlation is then skipped.
UNIFORM_CV = 0.1

#: Fixed colour scales of the SNR heatmap: the negative-control fraction from 0 to
#: SNR_NEG_FRACTION_VMAX, and the real-to-negative ratio from SNR_RATIO_VMIN to
#: SNR_RATIO_VMAX on a log scale.
SNR_NEG_FRACTION_VMAX = 0.40
SNR_RATIO_VMIN = 1.0
SNR_RATIO_VMAX = 1000.0
