"""Image quality control for Xenium morphology images.

Grades the morphology image stack of a Xenium bundle: per-tile focus and
contrast maps, region-of-interest blur classification via a Gaussian mixture,
stain intensity assessment, signal-to-noise ratio, and -- when cell
segmentation is present -- per-cell texture metrics mapped back from the tile
grid.

The numerical kernels run on either a CUDA GPU or the CPU; see the ``device``
argument of :func:`savier.imageqc.evaluate.evaluate`.

The analysis is ``from savier.imageqc.evaluate import evaluate``; the report is
``from savier.imageqc.report import report``.
"""
