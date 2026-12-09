# SAVIER

Authors: Dongze He, Malwina Prater, Yu Nie, Hanneke Okkenhaug, Viktor Petukhov, Judy Martin, Winnie Zheng, Felix Krueger, Stefka Tyanova & Christel Krueger (Altos Labs).

**S**patial **A**nnotation, **V**alidation, **I**mage & **E**xpression **R**eview: quality-control analytics for 10x Genomics Xenium and Atera spatial transcriptomics runs.

`savier` grades a Xenium output bundle along two independent axes and writes metrics JSON, tables,
figures and one HTML report per analysis.

| Analysis    | Entry point            | CLI                 | What it grades                                                                                                             |
| ----------- | ---------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Image QC    | `savier.imageqc.evaluate.evaluate`     | `savier imageqc`    | Morphology-image focus and contrast maps, per-tile blur classification, stain intensity, signal-to-noise, per-cell texture |
| Molecule QC | `savier.moleculeqc.evaluate.evaluate`  | `savier moleculeqc` | Per-cell and per-gene count distributions, negative-control probe rates, cell-assignment statistics                        |

Image QC runs on a CUDA GPU or on the CPU.
CI tests the CPU path only; [CONTRIBUTING.md](https://github.com/altoslabs/savier/blob/main/CONTRIBUTING.md) tells how to run the GPU tests.

## Installation

Install the extras for the analyses you run:

```bash
pip install 'savier[imageqc]'      # image QC
pip install 'savier[moleculeqc]'   # molecule QC
pip install 'savier[all]'          # both
pip install 'savier[all,gpu]'      # both, with CuPy for CUDA 12
```

| Extra               | Pulls in                                                                              |
| ------------------- | ------------------------------------------------------------------------------------- |
| `imageqc`           | scipy, scikit-image, scikit-learn, threadpoolctl, tifffile, imagecodecs, zarr, h5py, matplotlib, seaborn, SimpleITK |
| `spatial-stats`     | esda, libpysal (Moran's I for the negative-probe SNR metric)                          |
| `moleculeqc`        | scipy, scanpy, anndata, h5py, matplotlib, seaborn                                     |
| `gpu`               | cupy-cuda12x                                                                          |
| `dev`               | pytest, pytest-xdist, ruff, mypy, the pandas, scipy, PyYAML and seaborn stubs, build |

The core install pulls in numpy, pandas, pyarrow, pyyaml, click, jinja2 and markupsafe.
An analysis imports its extras only when its `evaluate` module is imported.
savier runs on Linux and macOS: the image QC figure step forks its worker processes, and Windows has no fork.
Image QC reads `cells.zarr.zip` with zarr 2 (2.18.7 or later) or with zarr 3.

## Input

Each analysis reads these files of a Xenium output bundle:

| File | Image QC | Molecule QC |
| --- | --- | --- |
| `morphology_focus/` | Required: the morphology images | Required |
| `experiment.xenium` | Pixel size and analysis version | Analysis version |
| `transcripts.parquet` | Transcript SNR; skipped without it | Required |
| `cell_feature_matrix.h5` | Slide SNR; skipped without it | Required |
| `cells.parquet`, `cells.zarr.zip` | Per-cell metrics; skipped without them | `cells.parquet` is required |
| `analysis/clustering/gene_expression_kmeans_10_clusters/clusters.csv` or `analysis.tar.gz` | Per-cell metrics; skipped without it | Not read |
| `metrics_summary.csv` | Not read | The 10x metrics; null without it |

A molecule QC run without a required file raises `BundleError`.

## Quick start

### As a library

```python
from pathlib import Path

from savier.imageqc.evaluate import evaluate as evaluate_images
from savier.moleculeqc.evaluate import evaluate as evaluate_molecules

evaluate_images(
    xenium_bundle_dir=Path("/data/output-XETG00001__0001234__sample_a"),
    outdir=Path("qc/imageqc"),
    sample_id="sample_a",
    device="auto",          # "cpu" | "gpu" | "auto"
    roi_size=35,
)

evaluate_molecules(
    xenium_bundle_dir="/data/output-XETG00001__0001234__sample_a",
    outdir="qc/moleculeqc",
)
```

Both functions return `None`; the results are the files they write to `outdir`.

### As a CLI

One `savier` command holds both analyses.
`python -m savier` runs the same command.

```text
savier imageqc evaluate     image QC of one bundle
savier imageqc report       write image_qc_report.html from the image QC outputs
savier imageqc run          evaluate, then report
savier moleculeqc evaluate  molecule QC of one bundle
savier moleculeqc report    write molecule_qc_report.html from the molecule QC outputs
savier moleculeqc run       evaluate, then report
savier run                  both, with reports, in OUTDIR/imageqc and OUTDIR/moleculeqc
```

`savier imageqc` and `savier moleculeqc` without a subcommand run their `run` subcommand.
Give each analysis its own `--outdir`: `evaluate` stops with an error when the directory holds the other analysis's outputs, and deletes nothing.
`evaluate` grades its metrics against the threshold file (`--thresholds`, default: the packaged
file) and records the verdicts, with the sha256 of that file and its path (for the packaged file, its
package resource), in a `grading` block of its
metrics JSON. A report reads the files that `evaluate` wrote to `--outdir`; the image QC report
also reads the pixel size from the bundle's `experiment.xenium`.
By default `evaluate` writes only the files that its report reads: the metrics and grading JSON,
`versions.yml`, the PNG figures that the report embeds, and `<analysis>_qc_manifest.json`, the
list of the files of the run.
The report embeds the figures that the manifest lists, and the report alone writes the HTML.
`--full-outputs` writes every output file: the tile and cell tables, the PDF figures, the
figures that the report does not embed, the figure source tables, and, for a report, MultiQC
custom-content files (`savier_<analysis>_*_mqc.tsv` / `.yaml`: general statistics, category
verdicts, graded values) that `multiqc` picks up without configuration.
The column `is_low_nuclear_texture` has one rule in the tile tables and another in the cell tables:
a tile is low-texture at `focus_score_norm <= -1.0`, a cell at `CCFS_DAPI <= focus.ccfs_low_texture_threshold`.
The SNR component `SNR_slide_plummer` (graded by `snr.slide_plummer`) holds the pooled-mean log ratio
`log10(mean_real + 0.1) - log10(mean_neg + 0.1)` of the cell-feature matrix, not the SNR of Plummer et al.
`savier <command> --help` lists the options.
`savier run` takes the options of `savier imageqc evaluate`; molecule QC runs with its defaults,
except `--full-outputs`, which applies to both analyses and their reports, and `--non-gene-prefix`.
A negative-control probe has one definition in both analyses: a feature whose name starts with
`NegControlProbe_`, `NegControlCodeword_`, `Blank-`, `Blank_` or `antisense_`, in any case.
`--non-gene-prefix` replaces these prefixes; repeat it to give more than one.

```bash
savier imageqc evaluate \
    --xenium-bundle-dir /data/output-XETG00001__0001234__sample_a \
    --outdir qc/imageqc \
    --sample-id sample_a \
    --device auto

savier moleculeqc evaluate \
    --xenium-bundle-dir /data/output-XETG00001__0001234__sample_a \
    --outdir qc/moleculeqc

savier moleculeqc report \
    --outdir qc/moleculeqc \
    --xenium-bundle-dir /data/output-XETG00001__0001234__sample_a \
    --sample-id sample_a

savier run \
    --xenium-bundle-dir /data/output-XETG00001__0001234__sample_a \
    --outdir qc \
    --sample-id sample_a \
    --device cpu
```

## CPU and GPU modes

The `device` argument of the image QC `evaluate` (`--device` on the CLI) selects where the image QC
kernels run. The GPU path uses `cupyx.scipy.ndimage`; the CPU path uses `scipy.ndimage` and NumPy.

| `device` | Behaviour                                                       |
| -------- | --------------------------------------------------------------- |
| `cpu`    | Uses the CPU even where a GPU is visible                        |
| `gpu`    | Requires a usable CUDA device; raises `RuntimeError` if none is found |
| `auto`   | Uses the GPU when one is present, otherwise the CPU             |

In automated runs, pass `cpu` or `gpu`.

CuPy compiles some kernels at run time, and it finds the CUDA headers through the `CUDA_PATH` environment variable.
savier does not set any environment variable.
If CuPy cannot find the headers, set `CUDA_PATH` before the run.
With the `nvidia-cuda-runtime-cu12` wheel, the headers are in its `nvidia/cuda_runtime` directory in `site-packages`.

Thread pools are sized to the CPUs in the process's affinity mask (`taskset`), capped by the cgroup CPU quota.

## Thresholds

Image QC reads its thresholds from the `imageqc` section of a YAML file.
Molecule QC reads the `moleculeqc` section of its own file.
Without a path, each uses its packaged file: `imageqc_thresholds.yaml` or `moleculeqc_thresholds.yaml`.
To use your own file, pass `--thresholds PATH` to `savier imageqc evaluate` or `savier moleculeqc evaluate`, or `thresholds=` to the `evaluate` function of `savier.imageqc.evaluate` or `savier.moleculeqc.evaluate`.
`savier run` passes its `--thresholds` to image QC only.
The file replaces the packaged one and must have the same keys.
Under `channels`, it can add or leave out `intensity_critical_v<N>` keys.
A missing file, a file that is not UTF-8, invalid YAML, a file without the section, or a missing or unknown key raises `ThresholdConfigError`.

```python
from pathlib import Path

from savier.thresholds import read_imageqc_thresholds

defaults = read_imageqc_thresholds().config                         # packaged file
tuned = read_imageqc_thresholds(Path("my_thresholds.yaml")).config  # your file
```

## What savier does not include

- **10x Genomics:** savier reads the output bundle of a Xenium run (its file format only).
  The package contains no 10x Genomics software and no 10x Genomics data; the tests use synthetic data.
- **NVIDIA CUDA:** the `gpu` extra installs CuPy.
  CuPy needs the NVIDIA CUDA runtime, which savier does not ship or install: it comes from your NVIDIA driver and CUDA install, or from NVIDIA's own Python wheels (for example `nvidia-cuda-runtime-cu12`), under NVIDIA's licence.

## Contributing

See [CONTRIBUTING.md](https://github.com/altoslabs/savier/blob/main/CONTRIBUTING.md). To report a security vulnerability, see [SECURITY.md](https://github.com/altoslabs/savier/blob/main/SECURITY.md).
Everyone who takes part follows the [Code of Conduct](https://github.com/altoslabs/savier/blob/main/CODE_OF_CONDUCT.md).

## Citation

If you use SAVIER, cite it with the metadata in [CITATION.cff](https://github.com/altoslabs/savier/blob/main/CITATION.cff).

## License

MIT. See [LICENSE](https://github.com/altoslabs/savier/blob/main/LICENSE).
