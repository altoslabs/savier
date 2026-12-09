"""Tests for the package's public API contract."""

from __future__ import annotations

import subprocess
import sys

import pytest

import savier


def test_version_is_a_non_placeholder_string() -> None:
    assert isinstance(savier.__version__, str)
    assert savier.__version__ not in {"", "0.0.0", "0.0.0.dev0"}


def test_installed_metadata_matches_the_module_attribute() -> None:
    from importlib.metadata import version

    assert version("savier") == savier.__version__


def test_the_package_exports_only_its_version() -> None:
    assert savier.__all__ == ["__version__"]


def test_importing_the_package_does_not_import_the_heavy_stacks() -> None:
    code = (
        "import sys, savier;"
        "heavy = [m for m in ('scanpy','skimage','sklearn','seaborn','tifffile','zarr')"
        " if m in sys.modules];"
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"eagerly imported: {out.stdout.strip()}"


@pytest.mark.parametrize("package", ["imageqc", "moleculeqc"])
def test_evaluate_is_a_function_of_the_evaluate_module(package: str) -> None:
    code = (
        f"import inspect, savier.{package} as p;"
        "print(hasattr(p, 'evaluate'));"
        f"from savier.{package}.evaluate import evaluate;"
        "print(inspect.isfunction(evaluate), evaluate.__module__)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "True", f"savier.{package}.evaluate"]


def test_exceptions_share_one_base() -> None:
    from savier.exceptions import (
        BundleError,
        InsufficientDataError,
        SavierError,
        ThresholdConfigError,
    )

    for exc in (BundleError, InsufficientDataError, ThresholdConfigError):
        assert issubclass(exc, SavierError)


@pytest.mark.parametrize(
    ("module", "absent"),
    [
        ("savier.imageqc", ("skimage", "cupy", "scanpy")),
        ("savier.imageqc.report", ("skimage", "cupy", "scanpy")),
        ("savier.moleculeqc", ("scanpy", "skimage")),
    ],
)
def test_analysis_packages_load_their_analysis_on_first_use(module: str, absent: tuple) -> None:
    code = f"import sys, {module}; print(','.join(m for m in {absent!r} if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"{module} imported {out.stdout.strip()}"


@pytest.mark.parametrize("package", ["imageqc", "moleculeqc"])
def test_evaluate_leaves_the_logging_configuration_to_the_caller(package: str) -> None:
    code = (
        "import logging, tempfile, pathlib\n"
        f"from savier.{package}.evaluate import evaluate\n"
        "d = pathlib.Path(tempfile.mkdtemp())\n"
        "try:\n"
        "    evaluate(d / 'absent', d / 'out')\n"
        "except Exception:\n"
        "    pass\n"
        "print(len(logging.getLogger().handlers))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0"


#: The modules that the two analyses share; none of them may import an analysis.
CORE_MODULES = [
    "savier.bundle",
    "savier.cpus",
    "savier.exceptions",
    "savier.figures",
    "savier.jsonfile",
    "savier.layout",
    "savier.logs",
    "savier.memory",
    "savier.multiqc",
    "savier.stats",
    "savier.thresholds",
    "savier.verdicts",
    "savier.writing",
    "savier.report",
    "savier.report.blocks",
    "savier.report.figures",
    "savier.report.page",
    "savier.report.render",
    "savier.report.sections",
    "savier.report.status",
    "savier.report.versions",
]


@pytest.mark.parametrize("module", CORE_MODULES)
def test_a_core_module_imports_no_analysis(module: str) -> None:
    code = (
        f"import sys, {module}\n"
        "print(','.join(sorted(m for m in sys.modules"
        " if m.startswith(('savier.imageqc', 'savier.moleculeqc')))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"{module} imports {out.stdout.strip()}"
