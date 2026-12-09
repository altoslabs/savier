"""savier -- quality-control analytics for 10x Genomics Xenium and Atera runs.

Two analyses live here, each usable as a library call or as a ``savier``
subcommand:

* **Image QC** (:func:`savier.imageqc.evaluate.evaluate`) grades the morphology images
  of a Xenium bundle: per-tile focus and contrast maps, region-of-interest blur
  classification, stain intensity assessment, signal-to-noise ratio, and
  optional per-cell texture metrics. A ``device`` selector runs its numerical
  kernels on either a CUDA GPU or the CPU.
* **Molecule QC** (:func:`savier.moleculeqc.evaluate.evaluate`) grades the decoded
  transcript table and cell-feature matrix: per-cell and per-gene count
  distributions, negative-control probe rates, and assignment statistics.

Typical library use::

    from pathlib import Path
    from savier.imageqc.evaluate import evaluate

    evaluate(
        xenium_bundle_dir=Path("/data/output-XETG00001"),
        outdir=Path("qc/imageqc"),
        sample_id="sample_a",
        device="auto",
    )

``evaluate`` returns ``None``; the results are the files it writes to ``outdir``.

The heavy dependencies of an analysis (scikit-image, scanpy) load only when its
``evaluate`` module is imported.
"""

#: Version of the distribution. ``pyproject.toml`` reads this attribute via
#: ``[tool.setuptools.dynamic]``.
__version__ = "0.1.0"

__all__ = ["__version__"]
