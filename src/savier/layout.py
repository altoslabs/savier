"""Names shared by the analyses' output directories, and removal of an analysis's outputs."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from savier.exceptions import OutputDirectoryError, SavierError
from savier.jsonfile import write_json

__all__ = [
    "BLUR_THRESHOLD_FILE",
    "CELL_FIGURES_DIR",
    "CELL_METRICS_FILE",
    "CELL_METRICS_TABLE",
    "CELL_TABLE",
    "CELL_TABLE_JSON",
    "DENSE_REGIONS_TABLE",
    "FIGURES_DIR",
    "FIGURES_SOURCE_DIR",
    "GENES_PER_CELL_TABLE",
    "GRID_ROI_TABLE",
    "IMAGEQC_MANIFEST_FILE",
    "IMAGEQC_OUTPUT_DIRS",
    "IMAGEQC_OUTPUT_FILES",
    "INTENSITY_FILE",
    "MANIFEST_SCHEMA_VERSION",
    "MOLECULEQC_MANIFEST_FILE",
    "MOLECULEQC_METRICS_FILE",
    "MOLECULEQC_OUTPUT_DIRS",
    "MOLECULEQC_OUTPUT_FILES",
    "MOLECULES_PER_CELL_TABLE",
    "RETAINED_GENES_TABLE",
    "ROI_COUNT_FILE",
    "ROI_METRICS_FILE",
    "ROI_SIZE_FILE",
    "SNR_FILE",
    "SNR_ROI_TX_TABLE",
    "SPATIAL_QUALITY_TABLE",
    "STATUS_FILE",
    "VERSIONS_FILE",
    "Manifest",
    "check_no_other_outputs",
    "read_manifest",
    "remove_outputs",
    "write_manifest",
]

#: The software versions that ``evaluate`` records at the start of a run, in every output
#: directory (``savier.report.versions.write_versions``).
VERSIONS_FILE = "versions.yml"
#: The figures directory of each analysis.
FIGURES_DIR = "figures"

# The outputs of each analysis's ``evaluate``. Each ``evaluate`` reads the names of the
# other analysis from here (:func:`check_no_other_outputs`).

ROI_METRICS_FILE = "roi_qc_metrics.json"
STATUS_FILE = "image_qc_status.json"
INTENSITY_FILE = "intensity_assessment.json"
SNR_FILE = "snr_metrics.json"
SNR_ROI_TX_TABLE = "SNR_roi_tx.parquet"
BLUR_THRESHOLD_FILE = "roi_blur_threshold.json"
GRID_ROI_TABLE = "grid_roi_focus_scores.csv"
ROI_COUNT_FILE = "roi_count.txt"
ROI_SIZE_FILE = "roi_size.txt"
#: The list of the files of a finished image QC run, written last (:func:`write_manifest`).
IMAGEQC_MANIFEST_FILE = "image_qc_manifest.json"
#: The cell-level metrics, written only when the bundle has cell segmentation.
CELL_METRICS_FILE = "image_qc_metrics.json"
CELL_METRICS_TABLE = "image_qc_metrics.csv"
CELL_TABLE = "image_qc_cell_metrics.csv"
CELL_TABLE_JSON = "image_qc_cell_metrics.json"
DENSE_REGIONS_TABLE = "dense_intensity_regions_summary.csv"
CELL_FIGURES_DIR = "figures_cell_centred"

#: The files that image QC ``evaluate`` writes.
IMAGEQC_OUTPUT_FILES = (
    ROI_METRICS_FILE,
    STATUS_FILE,
    INTENSITY_FILE,
    SNR_FILE,
    SNR_ROI_TX_TABLE,
    BLUR_THRESHOLD_FILE,
    GRID_ROI_TABLE,
    ROI_COUNT_FILE,
    ROI_SIZE_FILE,
    CELL_METRICS_FILE,
    CELL_METRICS_TABLE,
    CELL_TABLE,
    CELL_TABLE_JSON,
    DENSE_REGIONS_TABLE,
    VERSIONS_FILE,
    IMAGEQC_MANIFEST_FILE,
)
#: The directories that image QC ``evaluate`` writes into; they are deleted whole.
IMAGEQC_OUTPUT_DIRS = (FIGURES_DIR, CELL_FIGURES_DIR)

MOLECULEQC_METRICS_FILE = "molecule_qc_metrics.json"
RETAINED_GENES_TABLE = "retained_genes.csv"
MOLECULES_PER_CELL_TABLE = "num_molecules_per_cell.csv"
GENES_PER_CELL_TABLE = "num_genes_per_cell.csv"
SPATIAL_QUALITY_TABLE = "df_spatial_quality.csv"
FIGURES_SOURCE_DIR = "figures_source"
#: The list of the files of a finished molecule QC run, written last (:func:`write_manifest`).
MOLECULEQC_MANIFEST_FILE = "molecule_qc_manifest.json"

#: The files that molecule QC ``evaluate`` writes.
MOLECULEQC_OUTPUT_FILES = (
    MOLECULEQC_METRICS_FILE,
    RETAINED_GENES_TABLE,
    MOLECULES_PER_CELL_TABLE,
    GENES_PER_CELL_TABLE,
    SPATIAL_QUALITY_TABLE,
    VERSIONS_FILE,
    MOLECULEQC_MANIFEST_FILE,
)
#: The directories that molecule QC ``evaluate`` writes into; they are deleted whole.
MOLECULEQC_OUTPUT_DIRS = (FIGURES_DIR, FIGURES_SOURCE_DIR)


def remove_outputs(outdir: str | Path, files: Iterable[str], dirs: Iterable[str]) -> list[Path]:
    """Delete each of *files* and each of *dirs* that *outdir* holds; return what was deleted.

    Nothing else in *outdir* is touched. A missing *outdir* holds nothing.
    """
    outdir = Path(outdir)
    removed = []
    for name in files:
        path = outdir / name
        if path.is_file():
            path.unlink()
            removed.append(path)
    for name in dirs:
        path = outdir / name
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(path)
    return removed


def check_no_other_outputs(
    outdir: str | Path,
    own: tuple[Iterable[str], Iterable[str]],
    other: tuple[Iterable[str], Iterable[str]],
    other_name: str,
) -> None:
    """Raise when *outdir* holds an output that only the *other* analysis writes.

    *own* and *other* are each analysis's output files and directories, such as
    ``(IMAGEQC_OUTPUT_FILES, IMAGEQC_OUTPUT_DIRS)``. The names that
    both write (``versions.yml``, ``figures/``) do not count. ``evaluate`` calls it before
    it clears its own outputs.

    Raises:
        OutputDirectoryError: If *outdir* holds such a file or directory; the message
            names them.
    """
    outdir = Path(outdir)
    own_names = set(own[0]) | set(own[1])
    files = [n for n in other[0] if n not in own_names and (outdir / n).is_file()]
    dirs = [n for n in other[1] if n not in own_names and (outdir / n).is_dir()]
    if files or dirs:
        raise OutputDirectoryError(
            f"{outdir} holds {other_name} outputs ({', '.join(sorted(files + dirs))}); "
            "give each analysis its own output directory"
        )


#: The version of the manifest layout that :func:`write_manifest` writes.
MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Manifest:
    """The files that one ``evaluate`` run wrote, as its manifest records them."""

    #: Paths relative to the output directory, with ``/`` separators.
    files: frozenset[str]


def write_manifest(
    outdir: str | Path, name: str, files: Iterable[str], dirs: Iterable[str], *, full_outputs: bool
) -> Path:
    """Record in *outdir*/*name* the output files that *outdir* holds; return its path.

    ``evaluate`` calls it last. Its ``clear_outputs`` empties *files* and *dirs* at the
    start of the run, so every file found there is one this run wrote: each of *files*
    that exists, except *name* itself, and every file under each of *dirs*.
    """
    outdir = Path(outdir)
    found = [n for n in files if n != name and (outdir / n).is_file()]
    for directory in dirs:
        root = outdir / directory
        if root.is_dir():
            found += [p.relative_to(outdir).as_posix() for p in root.rglob("*") if p.is_file()]
    path = outdir / name
    record = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "full_outputs": full_outputs,
        "files": sorted(found),
    }
    write_json(path, record, nan="null", newline=True)
    return path


def read_manifest(outdir: str | Path, name: str) -> Manifest | None:
    """The manifest *outdir*/*name*; None when the file is absent.

    Raises:
        SavierError: If the manifest has another schema version.
    """
    path = Path(outdir) / name
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise SavierError(
            f"{path}: manifest schema version {record.get('schema_version')!r}; "
            f"this savier reads version {MANIFEST_SCHEMA_VERSION}"
        )
    return Manifest(files=frozenset(record["files"]))
