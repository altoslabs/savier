"""The software versions that ``evaluate`` records and that the reports show.

``evaluate`` writes :data:`~savier.layout.VERSIONS_FILE` into its output directory at the
start of the run (:func:`write_versions`); a report shows these analysis-time versions
(:func:`read_versions`).
"""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from pathlib import Path
from typing import TypeAlias

import yaml

import savier
from savier.exceptions import SavierError
from savier.layout import VERSIONS_FILE
from savier.writing import write_text

__all__ = [
    "NON_GENE_PREFIXES",
    "VersionValue",
    "distributions_of",
    "environment_versions",
    "read_versions",
    "versions_line",
    "write_versions",
]

#: A value of the versions file: a version string, or a run setting (a string, an integer
#: or a list of strings).
VersionValue: TypeAlias = str | int | list[str]
#: The run setting that records the negative-control name prefixes of the run. It is not
#: part of :func:`versions_line`; the molecule QC report names the prefixes in its text.
NON_GENE_PREFIXES = "non_gene_prefixes"


def environment_versions(distributions: Sequence[str]) -> dict[str, str]:
    """The versions of savier, Python and *distributions* in this environment, in that order.

    A distribution that is not installed has the version ``"not installed"``.
    """
    out = {"savier": savier.__version__, "python": platform.python_version()}
    for name in distributions:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def distributions_of(module: str) -> tuple[str, ...]:
    """The installed distributions that provide the top-level *module*, sorted.

    For ``cupy``, the ``gpu`` extra gives ``("cupy-cuda12x",)``; another CuPy wheel gives
    its own name. A module that no distribution provides gives ``()``.
    """
    return tuple(sorted(packages_distributions().get(module, ())))


def write_versions(
    outdir: str | Path,
    step: str,
    distributions: Sequence[str],
    run: Mapping[str, VersionValue] | None = None,
) -> Path:
    """Write ``{step: environment_versions(distributions) | run}`` to *outdir*/versions.yml.

    *run* holds what the run chose that shapes its results, such as the device, the
    number of GPUs (an integer) and the negative-control prefixes (a list). Returns the
    path of the file.
    """
    path = Path(outdir) / VERSIONS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {step: environment_versions(distributions) | dict(run or {})}
    write_text(path, yaml.safe_dump(data, sort_keys=False))
    return path


def _is_value(value: object) -> bool:
    if isinstance(value, list):
        return all(isinstance(item, str) for item in value)
    return isinstance(value, str) or type(value) is int


def read_versions(outdir: str | Path, step: str) -> dict[str, VersionValue]:
    """The versions that the *step* run of ``evaluate`` recorded in *outdir*.

    Raises:
        SavierError: If *outdir* has no versions file, or the file is not one *step* block
            of ``name: value`` entries whose values are strings, integers or lists of
            strings.
    """
    path = Path(outdir) / VERSIONS_FILE
    if not path.is_file():
        raise SavierError(
            f"{path} is missing: evaluate records the software versions there. "
            "Run evaluate again with this savier version."
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = data.get(step) if isinstance(data, dict) and list(data) == [step] else None
    if not isinstance(block, dict) or not all(
        isinstance(k, str) and _is_value(v) for k, v in block.items()
    ):
        raise SavierError(
            f"{path}: expected one {step!r} block of name: value entries (strings, integers "
            "or lists of strings)."
        )
    return dict(block)


def versions_line(versions: Mapping[str, VersionValue]) -> str:
    """``"savier=X; python=Y; name=Z; ..."`` for the *versions* mapping, in its order.

    :data:`NON_GENE_PREFIXES` is left out.
    """
    return "; ".join(
        f"{name}={value}" for name, value in versions.items() if name != NON_GENE_PREFIXES
    )
