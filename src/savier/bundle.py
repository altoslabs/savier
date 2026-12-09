"""Reading metadata and provenance out of a Xenium output bundle.

A ``read_xenium_*`` function returns ``None`` (:func:`read_bundle_metrics`, ``None`` values)
when the bundle is missing the file or the key; :func:`resolve_segmentation_software`
returns a label. A ``require_*`` function raises
:class:`~savier.exceptions.BundleError` instead, and so does :func:`read_parquet_columns`
for a missing column. A file that is present but malformed
raises :class:`~savier.exceptions.BundleError`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import pyarrow.parquet as pq

from savier.exceptions import BundleError

__all__ = [
    "CellPaths",
    "bundle_dir",
    "cell_paths",
    "parse_xenium_version",
    "read_parquet_columns",
    "read_xenium_analysis_sw_version",
    "read_xenium_major_version",
    "read_xenium_pixel_size_um",
    "require_parquet_columns",
    "require_xenium_pixel_size_um",
    "resolve_segmentation_software",
]

#: The metadata file every Xenium bundle carries at its root.
_EXPERIMENT_FILE = "experiment.xenium"


class CellPaths(NamedTuple):
    """The cell files of a bundle; they need not exist."""

    #: The cell table.
    parquet: Path
    #: The cell and nucleus segmentation masks.
    masks: Path


def cell_paths(bundle: str | Path) -> CellPaths:
    """The cell table and the segmentation mask archive of *bundle*."""
    bundle = Path(bundle)
    return CellPaths(bundle / "cells.parquet", bundle / "cells.zarr.zip")


def bundle_dir(path: str | Path) -> Path:
    """Return *path* as a :class:`~pathlib.Path`.

    Raises:
        BundleError: *path* is not a directory.
    """
    path = Path(path)
    if not path.is_dir():
        raise BundleError(f"Xenium bundle directory not found: {path}")
    return path


def _load_experiment_json(bundle_dir: Path | str) -> dict[str, Any] | None:
    """Parse ``experiment.xenium`` from a bundle, or return ``None`` when it is absent.

    Raises:
        BundleError: the file is not UTF-8 JSON, or its top-level value is not a
            mapping.
    """
    experiment = Path(bundle_dir) / _EXPERIMENT_FILE
    if not experiment.is_file():
        return None
    try:
        metadata = json.loads(experiment.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"{experiment} is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise BundleError(f"{experiment} does not hold a JSON object")
    return metadata


def read_xenium_analysis_sw_version(bundle_dir: Path | str) -> str | None:
    """Read ``analysis_sw_version`` from ``experiment.xenium``.

    Args:
        bundle_dir: Root of a Xenium output bundle.

    Returns:
        The raw version string, e.g. ``"xenium-4.0.1.0"``, or ``None`` when the
        file or the key is absent, or the value is null.

    Raises:
        BundleError: ``experiment.xenium`` is malformed, or the value is not a
            non-empty string.
    """
    metadata = _load_experiment_json(bundle_dir)
    if metadata is None:
        return None
    version = metadata.get("analysis_sw_version")
    if version is None:
        return None
    if not isinstance(version, str) or not version:
        raise BundleError(
            f"{Path(bundle_dir) / _EXPERIMENT_FILE}: analysis_sw_version {version!r} "
            "is not a non-empty string"
        )
    return version


def read_xenium_pixel_size_um(bundle_dir: Path | str) -> float | None:
    """Read the physical pixel size in micrometres from ``experiment.xenium``.

    Accepts either the ``pixel_size`` or ``pixel_size_um`` spelling.

    Args:
        bundle_dir: Root of a Xenium output bundle.

    Returns:
        The pixel size, or ``None`` when the file or both keys are absent, or the
        value is null.

    Raises:
        BundleError: ``experiment.xenium`` is malformed, or the pixel size is not
            a positive finite number.
    """
    metadata = _load_experiment_json(bundle_dir)
    if metadata is None:
        return None
    key = "pixel_size" if "pixel_size" in metadata else "pixel_size_um"
    value = metadata.get(key)
    if value is None:
        return None
    where = f"{Path(bundle_dir) / _EXPERIMENT_FILE}: {key}"
    if isinstance(value, bool):
        raise BundleError(f"{where} {value!r} is not a number")
    try:
        pixel_size = float(value)
    except (ValueError, TypeError) as exc:
        raise BundleError(f"{where} {value!r} is not a number") from exc
    if pixel_size <= 0 or not math.isfinite(pixel_size):
        raise BundleError(f"{where} {value!r} is not positive and finite")
    return pixel_size


def require_xenium_pixel_size_um(bundle_dir: Path | str) -> float:
    """The pixel size in micrometres from ``experiment.xenium``; it must be present.

    Args:
        bundle_dir: Root of a Xenium output bundle.

    Returns:
        The value of :func:`read_xenium_pixel_size_um`.

    Raises:
        BundleError: If the file or both pixel size keys are absent or null, or
            the file is malformed.
    """
    pixel_size = read_xenium_pixel_size_um(bundle_dir)
    if pixel_size is None:
        raise BundleError(
            f"{Path(bundle_dir) / _EXPERIMENT_FILE} has no pixel_size or pixel_size_um"
        )
    return pixel_size


def parse_xenium_version(analysis_sw_version: str | None, *, max_components: int = 3) -> str | None:
    """Reduce a raw analysis-software string to ``major.minor.patch``.

    ``"xenium-4.0.1.0"`` becomes ``"4.0.1"``; with ``max_components=4`` it stays
    ``"4.0.1.0"``.

    Args:
        analysis_sw_version: Raw string as recorded in the bundle.
        max_components: Number of numeric components to keep.

    Returns:
        The dotted numeric prefix, at most *max_components* components, or
        ``None`` if no leading numeric component can be parsed.
    """
    if not analysis_sw_version:
        return None
    # Drop a leading "xenium-" style prefix, then take numeric components until
    # the first non-numeric one (a build suffix such as "4.0.1.0-rc1").
    tail = analysis_sw_version.split("-", 1)[-1]
    numbers: list[str] = []
    for part in tail.split("."):
        if not part.isdigit():
            break
        numbers.append(part)
    if not numbers:
        return None
    return ".".join(numbers[:max_components])


def read_xenium_major_version(bundle_dir: Path | str) -> int | None:
    """Major Xenium Onboard Analysis version for a bundle.

    ``"xenium-4.0.1.0"`` yields ``4``.

    Args:
        bundle_dir: Root of a Xenium output bundle.

    Returns:
        The major version, or ``None`` when the file, the key or a numeric version is
        absent.

    Raises:
        BundleError: ``experiment.xenium`` is present but malformed.
    """
    parsed = parse_xenium_version(read_xenium_analysis_sw_version(bundle_dir))
    if not parsed:
        return None
    major = parsed.split(".", 1)[0]
    return int(major) if major.isdigit() else None


def resolve_segmentation_software(bundle_dir: Path | str) -> str:
    """Human-readable label for the software that produced the bundle under QC.

    ``xeniumranger`` records itself in ``experiment.xenium`` under
    ``xenium_ranger`` and leaves ``analysis_sw_version`` at the onboard value, so
    that block decides the label:

    * With a ``xenium_ranger`` block: the Ranger version and the subcommand from
      its ``command_line``, e.g. ``"Xenium Ranger v4.0.1.1 (resegment)"``.
      Without a parseable ``version`` the version is omitted; without a
      ``command_line`` the parentheses are omitted.
    * Otherwise: the onboard analysis version, e.g.
      ``"Xenium Onboard Analysis v4.0.1"``.

    Args:
        bundle_dir: Root of the bundle being described.

    Returns:
        A label suitable for a report header.
    """
    metadata = _load_experiment_json(bundle_dir) or {}

    ranger = metadata.get("xenium_ranger")
    if isinstance(ranger, dict):
        version = ranger.get("version")
        parsed = (
            parse_xenium_version(version, max_components=4) if isinstance(version, str) else None
        )
        label = f"Xenium Ranger v{parsed}" if parsed else "Xenium Ranger"
        command_line = ranger.get("command_line")
        tokens = command_line.split() if isinstance(command_line, str) else []
        return f"{label} ({tokens[1]})" if len(tokens) >= 2 else label

    onboard = metadata.get("analysis_sw_version")
    parsed = parse_xenium_version(onboard if isinstance(onboard, str) else None)
    return (
        f"Xenium Onboard Analysis v{parsed}"
        if parsed
        else "Xenium Onboard Analysis (version unknown)"
    )


#: The float columns of ``metrics_summary.csv`` that :func:`read_bundle_metrics` reads.
_METRIC_FLOAT_COLUMNS = (
    "nuclear_transcripts_per_100um2",
    "fraction_empty_cells",
    "segmented_cell_stain_frac",
)


def _cell_text(value: Any) -> str | None:
    """A CSV cell as stripped text, or None when it is blank or NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return text if text and text.lower() != "nan" else None


def read_bundle_metrics(bundle_dir: Path | str) -> dict[str, Any]:
    """Read the 10x-defined QC metrics from the bundle's ``metrics_summary.csv``.

    The file has one data row. The three float metrics and ``stain_definition``
    are None when the file is missing, or the column is absent or blank.

    Args:
        bundle_dir: Root of a Xenium output bundle.

    Returns:
        A dict with ``nuclear_transcripts_per_100um2``, ``fraction_empty_cells``,
        ``segmented_cell_stain_frac`` (float or None), ``stain_definition`` (str or
        None) and ``source`` (``"metrics_summary.csv"``, or None without the file).

    Raises:
        BundleError: The file is not a UTF-8 CSV, has no data row, or a float
            column holds text that is not a finite number.
    """
    out: dict[str, Any] = dict.fromkeys(
        (*_METRIC_FLOAT_COLUMNS, "stain_definition", "source"), None
    )
    csv_path = Path(bundle_dir) / "metrics_summary.csv"
    if not csv_path.is_file():
        return out
    try:
        frame = pd.read_csv(csv_path, nrows=1)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise BundleError(f"{csv_path} is not a CSV file: {exc}") from exc
    if frame.empty:
        raise BundleError(f"{csv_path} has no data row")
    row = frame.iloc[0].to_dict()
    for column in _METRIC_FLOAT_COLUMNS:
        text = _cell_text(row.get(column))
        if text is None:
            continue
        try:
            value = float(text)
        except ValueError as exc:
            raise BundleError(f"{csv_path}: {column} {text!r} is not a number") from exc
        if not math.isfinite(value):
            raise BundleError(f"{csv_path}: {column} {text!r} is not finite")
        out[column] = value
    out["stain_definition"] = _cell_text(row.get("stain_definition"))
    out["source"] = "metrics_summary.csv"
    return out


def require_parquet_columns(path: str | Path, columns: Sequence[str]) -> None:
    """Check that the Parquet file at *path* has every name in *columns*; read the schema only.

    Raises:
        BundleError: If a column is missing; the message names *path* and the missing names.
    """
    names = set(pq.read_schema(path).names)
    missing = [column for column in columns if column not in names]
    if missing:
        raise BundleError(f"{path} has no column(s) {missing}")


def read_parquet_columns(path: str | Path, columns: Sequence[str], **kwargs: Any) -> pd.DataFrame:
    """Read *columns* of the Parquet file at *path* with :func:`pandas.read_parquet`.

    *kwargs* go to :func:`pandas.read_parquet`.

    Raises:
        BundleError: If a column is missing (see :func:`require_parquet_columns`).
    """
    require_parquet_columns(path, columns)
    return pd.read_parquet(path, columns=list(columns), **kwargs)
