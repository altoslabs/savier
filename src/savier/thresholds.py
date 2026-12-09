"""Loading and resolving the QC threshold configuration.

Each analysis reads its cut-offs from one YAML file. The default files ship
**inside** the wheel as package data and are read through
:mod:`importlib.resources`.

Pass ``path=None`` to load the packaged file, or a path to load that file
instead. A run reads its file once (:func:`read_imageqc_thresholds`,
:func:`read_moleculeqc_thresholds`): the settings and the sha256 of the record come
from the same bytes. The file must exist, be UTF-8, parse as a YAML mapping and contain the
analysis section. Its leaf paths must equal those of the packaged file, except
for the optional leaves of that analysis. In each ordered pair of cut-offs, the
low leaf must not be greater than the high leaf. The image QC file must name a
known SpatialQM metric. Otherwise :class:`~savier.exceptions.ThresholdConfigError` is
raised.

Channel lookup is case-insensitive.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator, Mapping
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from savier.exceptions import ThresholdConfigError

__all__ = [
    "IMAGEQC_THRESHOLDS_RESOURCE",
    "MOLECULEQC_THRESHOLDS_RESOURCE",
    "SPATIALQM_METRICS",
    "Thresholds",
    "channel_config",
    "grading_record",
    "read_imageqc_thresholds",
    "read_moleculeqc_thresholds",
    "spatialqm_metric",
]

#: Names of the threshold files shipped as package data.
IMAGEQC_THRESHOLDS_RESOURCE = "imageqc_thresholds.yaml"
MOLECULEQC_THRESHOLDS_RESOURCE = "moleculeqc_thresholds.yaml"

#: The SpatialQM values that ``snr.slide_spatialqm.metric`` can name.
SPATIALQM_METRICS = ("pct_genes_above_neg", "snr_mean")


def spatialqm_metric(cuts: dict[str, Any]) -> str:
    """The SpatialQM value that ``slide_spatialqm`` grades, from its ``metric`` key.

    Raises:
        ValueError: If ``metric`` is not one of :data:`SPATIALQM_METRICS`.
    """
    metric = cuts["metric"]
    if metric not in SPATIALQM_METRICS:
        raise ValueError(
            f"snr.slide_spatialqm.metric is {metric!r}; it must be one of {SPATIALQM_METRICS}"
        )
    return str(metric)


#: Top-level key each file nests its settings under.
_IMAGEQC_SECTION = "imageqc"
_MOLECULEQC_SECTION = "moleculeqc"

#: Leaf paths, as one regex per key, that a file can add or leave out. The
#: channel is matched in lower case. ``savier.imageqc.intensity`` reads
#: ``intensity_critical_v{major}`` when the file has it.
_IMAGEQC_OPTIONAL = (("channels", "dapi|boundary|intrna", "intensity_critical_v[0-9]+"),)
_MOLECULEQC_OPTIONAL: tuple[tuple[str, ...], ...] = ()

#: Parent of the case-insensitive channel keys.
_CHANNELS = "channels"

#: Ordered pairs of cut-offs as ``(low, high)`` leaf paths, channel in lower case. A
#: rule grades with ``at_least(value, pass_min, warn_min)`` or
#: ``at_most(value, pass_max, warn_max)``; the loader raises when *low* is greater than
#: *high*. A pair
#: with a null side is not checked: that rule has no WARN band. Keys that no rule
#: reads are not listed.
_IMAGEQC_ORDERED = (
    ("channels/dapi/focus_warn", "channels/dapi/focus_fail"),
    ("channels/dapi/lap_focus_corr_fail", "channels/dapi/lap_focus_corr_warn"),
    ("focus/low_texture_cell_warn", "focus/low_texture_cell_fail"),
    (
        "focus/gmm_2d_laplacian_component_separation_fail",
        "focus/gmm_2d_laplacian_component_separation_warn",
    ),
    ("snr/image_snr_db/fail", "snr/image_snr_db/warn"),
    ("snr/roi_tx/ratio_fail", "snr/roi_tx/ratio_warn"),
    ("snr/roi_tx/neg_pct_warn", "snr/roi_tx/neg_pct_fail"),
    ("snr/neg_spatial/quadrant_spread_warn", "snr/neg_spatial/quadrant_spread_fail"),
    ("snr/neg_spatial/moran_warn", "snr/neg_spatial/moran_fail"),
    ("snr/slide_plummer/fail_below", "snr/slide_plummer/pass_min"),
    ("snr/slide_spatialqm/fail", "snr/slide_spatialqm/warn"),
)
_MOLECULEQC_ORDERED = (
    (
        "codeword_categories/decoded_gene_combined/warn_min",
        "codeword_categories/decoded_gene_combined/pass_min",
    ),
    (
        "codeword_categories/unassigned_codeword/pass_max",
        "codeword_categories/unassigned_codeword/warn_max",
    ),
    (
        "codeword_categories/negative_control_probe/pass_max",
        "codeword_categories/negative_control_probe/warn_max",
    ),
    ("noise_filter/pct_filtered_pass_max", "noise_filter/pct_filtered_warn_max"),
    ("yield/total_molecules_warn_min", "yield/total_molecules_pass_min"),
    ("qv/pct_above_qv20_warn_min", "qv/pct_above_qv20_pass_min"),
    (
        "transcript_assignment/pct_unassigned_pass_max",
        "transcript_assignment/pct_unassigned_warn_max",
    ),
    ("fov_consistency/z_warn", "fov_consistency/z_fail"),
    ("fov_consistency/sample_pct_fail_warn", "fov_consistency/sample_pct_fail_fail"),
    ("fov_density/z_warn", "fov_density/z_fail"),
    ("fov_density/sample_pct_dropout_pass_max", "fov_density/sample_pct_dropout_warn_max"),
    ("cell_size/median_pass_min", "cell_size/median_pass_max"),
    ("nucleus_molecule_fraction/median_pass_min", "nucleus_molecule_fraction/median_pass_max"),
    (
        "segmentation/nucleus_to_cell_median_pass_min",
        "segmentation/nucleus_to_cell_median_pass_max",
    ),
    (
        "nucleus_coverage/pct_cells_no_nucleus_pass_max",
        "nucleus_coverage/pct_cells_no_nucleus_warn_max",
    ),
    ("nuclear_density/per_100um2_warn_min", "nuclear_density/per_100um2_pass_min"),
    ("empty_cells/pct_pass_max", "empty_cells/pct_warn_max"),
    ("segmentation_stain/stain_frac_warn_min", "segmentation_stain/stain_frac_pass_min"),
)


def _read_section(source: Traversable | Path, section: str) -> tuple[dict[str, Any], bytes]:
    """Read one top-level section from a threshold YAML, and the bytes it was parsed from.

    Raises:
        ThresholdConfigError: If the file is missing, unreadable or not UTF-8,
            is not valid YAML, is not a mapping, or has no non-empty *section*.
    """
    try:
        data = source.read_bytes()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ThresholdConfigError(f"cannot read thresholds YAML {source}: {exc}") from exc
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ThresholdConfigError(f"thresholds YAML {source} is not valid YAML: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ThresholdConfigError(f"thresholds YAML {source} is not a mapping")
    content = parsed.get(section)
    if not isinstance(content, dict) or not content:
        raise ThresholdConfigError(f"thresholds YAML {source} has no {section!r} section")
    return content, data


def _leaf_paths(tree: dict[str, Any], prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """Yield the key path of each value that is not a mapping."""
    for key, value in tree.items():
        path = (*prefix, str(key))
        if isinstance(value, dict):
            yield from _leaf_paths(value, path)
        else:
            yield path


def _is_optional(key: tuple[str, ...], optional: tuple[tuple[str, ...], ...]) -> bool:
    """Return whether each key of *key* matches the regex at its place in an *optional* path."""
    return any(
        len(key) == len(pattern) and all(map(re.fullmatch, pattern, key)) for pattern in optional
    )


def _required_leaves(
    tree: dict[str, Any], optional: tuple[tuple[str, ...], ...], source: Path | Traversable
) -> dict[tuple[str, ...], str]:
    """Map each non-optional leaf path, channel in lower case, to its ``/``-joined path in *tree*.

    Raises:
        ThresholdConfigError: If two channel keys differ only in case.
    """
    folded: dict[tuple[str, ...], str] = {}
    for path in _leaf_paths(tree):
        key = (
            (path[0], path[1].lower(), *path[2:])
            if path[0] == _CHANNELS and len(path) > 1
            else path
        )
        if key in folded:
            raise ThresholdConfigError(
                f"thresholds YAML {source}: {'/'.join(path)} repeats {folded[key]} in another case"
            )
        folded[key] = "/".join(path)
    return {key: path for key, path in folded.items() if not _is_optional(key, optional)}


def _check_order(
    tree: dict[str, Any], ordered: tuple[tuple[str, str], ...], source: Path | Traversable
) -> None:
    """Check that the low leaf of each ordered pair is not greater than its high leaf.

    Raises:
        ThresholdConfigError: If a pair is inverted; the message names both leaves.
    """
    leaves = _required_leaves(tree, (), source)
    for low, high in ordered:
        low_path, high_path = leaves[tuple(low.split("/"))], leaves[tuple(high.split("/"))]
        low_value, high_value = _value_at(tree, low_path), _value_at(tree, high_path)
        if low_value is not None and high_value is not None and low_value > high_value:
            raise ThresholdConfigError(
                f"thresholds YAML {source}: {low_path} ({low_value}) > {high_path} "
                f"({high_value}); {low_path} must not be greater than {high_path}"
            )


def _value_at(tree: dict[str, Any], path: str) -> Any:
    """The leaf value at the ``/``-joined *path* of *tree*."""
    node: Any = tree
    for key in path.split("/"):
        node = node[key]
    return node


def _load(
    path: Path | str | None,
    resource: str,
    section: str,
    optional: tuple[tuple[str, ...], ...],
    ordered: tuple[tuple[str, str], ...],
) -> Thresholds:
    """Load the packaged *resource*, or *path* checked against its leaf paths.

    Raises:
        ThresholdConfigError: See :func:`_read_section`; also if *path* has
            leaf paths that the packaged file lacks, or lacks some of its leaf
            paths, optional leaves excepted; also if a pair of *ordered* is
            inverted (:func:`_check_order`).
    """
    packaged_source = files("savier") / "data" / resource
    packaged, packaged_data = _read_section(packaged_source, section)
    _check_order(packaged, ordered, packaged_source)
    if path is None:
        return Thresholds(packaged, _record(packaged_data, None, resource))
    source = Path(path)
    custom, data = _read_section(source, section)
    expected = _required_leaves(packaged, optional, packaged_source)
    found = _required_leaves(custom, optional, source)
    missing = [leaf for key, leaf in expected.items() if key not in found]
    unknown = [leaf for key, leaf in found.items() if key not in expected]
    if missing or unknown:
        problems = [
            f"{label}: {', '.join(leaves)}"
            for label, leaves in (("missing leaves", missing), ("unknown leaves", unknown))
            if leaves
        ]
        raise ThresholdConfigError(
            f"thresholds YAML {source} does not match the packaged {resource}; "
            + "; ".join(problems)
        )
    _check_order(custom, ordered, source)
    return Thresholds(custom, _record(data, path, resource))


class Thresholds(NamedTuple):
    """One read of a threshold file: its settings and the record of the bytes they came from.

    Attributes:
        config: The analysis section of the file.
        record: ``{"source": "packaged", "resource": "savier/data/<name>", "sha256": ...}``
            for the packaged file, or ``{"source": "file", "path": <path as given>,
            "sha256": ...}``; the digest is taken over the bytes that *config* was parsed
            from.
    """

    config: dict[str, Any]
    record: dict[str, str]


def _record(data: bytes, path: Path | str | None, resource: str) -> dict[str, str]:
    """The :attr:`Thresholds.record` of the bytes *data* read for *path*."""
    digest = hashlib.sha256(data).hexdigest()
    if path is None:
        return {"source": "packaged", "resource": f"savier/data/{resource}", "sha256": digest}
    return {"source": "file", "path": os.fspath(path), "sha256": digest}


def read_imageqc_thresholds(path: Path | str | None = None) -> Thresholds:
    """Read the ``imageqc`` threshold section and the record of the file, in one read.

    Args:
        path: Threshold file. ``None`` reads the packaged file.

    Raises:
        ThresholdConfigError: See :func:`_load`; also if ``snr.slide_spatialqm.metric``
            is not one of :data:`SPATIALQM_METRICS`.
    """
    loaded = _load(
        path, IMAGEQC_THRESHOLDS_RESOURCE, _IMAGEQC_SECTION, _IMAGEQC_OPTIONAL, _IMAGEQC_ORDERED
    )
    try:
        spatialqm_metric(loaded.config["snr"]["slide_spatialqm"])
    except ValueError as exc:
        source = IMAGEQC_THRESHOLDS_RESOURCE if path is None else path
        raise ThresholdConfigError(f"thresholds YAML {source}: {exc}") from exc
    return loaded


def read_moleculeqc_thresholds(path: Path | str | None = None) -> Thresholds:
    """Read the ``moleculeqc`` threshold section and the record of the file, in one read.

    Args:
        path: Threshold file. ``None`` reads the packaged file.

    Raises:
        ThresholdConfigError: See :func:`_load`.
    """
    return _load(
        path,
        MOLECULEQC_THRESHOLDS_RESOURCE,
        _MOLECULEQC_SECTION,
        _MOLECULEQC_OPTIONAL,
        _MOLECULEQC_ORDERED,
    )


def channel_config(channels_cfg: dict[str, Any], channel: str) -> dict[str, Any]:
    """Resolve one channel's sub-section of a thresholds mapping, case-insensitively.

    Args:
        channels_cfg: The ``channels:`` mapping.
        channel: Channel name in any casing, e.g. ``"DAPI"`` or ``"intrna"``.

    Returns:
        The channel's mapping.

    Raises:
        KeyError: If *channels_cfg* has no entry for *channel*.
        ThresholdConfigError: If the entry is not a mapping.
    """
    lowered = {str(key).lower(): value for key, value in channels_cfg.items()}
    if channel.lower() not in lowered:
        raise KeyError(
            f"channel {channel!r} is missing from the channel section of the "
            f"thresholds YAML (present: {sorted(channels_cfg)})"
        )
    entry = lowered[channel.lower()]
    if not isinstance(entry, dict):
        raise ThresholdConfigError(
            f"channel {channel!r} of the thresholds YAML is {entry!r}, not a mapping"
        )
    return entry


def grading_record(graded: Mapping[str, Any], thresholds: Thresholds) -> dict[str, Any]:
    """The ``grading`` block of a metrics file: the schema version, the record of the
    threshold file that *graded* was computed with, and the *graded* result.

    Args:
        graded: The ``grade`` result of either analysis; it holds ``schema_version``.
        thresholds: The one read of the threshold file that the run graded with.
    """
    return {
        "schema_version": graded["schema_version"],
        "thresholds": dict(thresholds.record),
        **graded,
    }
