"""Two runs into fresh directories write the same bytes; no report names its output or bundle path.

Each run is its own ``python -m savier`` process with its own hash seed. Both runs set
``SOURCE_DATE_EPOCH``, the time that a report states.
"""

from __future__ import annotations

import difflib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from savier.imageqc.report import REPORT_FILE as IMAGE_REPORT
from savier.moleculeqc.report import REPORT_FILE as MOLECULE_REPORT
from tests.imageqc.bundle import write_bundle as write_image_bundle
from tests.moleculeqc.bundle import write_bundle as write_molecule_bundle

SAMPLE = "synthetic"
SOURCE_DATE_EPOCH = "1767225600"  # 2026-01-01T00:00:00Z


def _savier(args: list[str], hash_seed: str) -> None:
    env = {**os.environ, "SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH, "PYTHONHASHSEED": hash_seed}
    subprocess.run([sys.executable, "-m", "savier", *args], env=env, check=True)


def _run(image_bundle: Path, molecule_bundle: Path, outdir: Path, hash_seed: str) -> Path:
    for analysis, bundle, options in (
        ("imageqc", image_bundle, ["--device", "cpu"]),
        ("moleculeqc", molecule_bundle, []),
    ):
        args = ["--xenium-bundle-dir", str(bundle), "--outdir", str(outdir / analysis)]
        _savier([analysis, "run", *args, "--sample-id", SAMPLE, *options], hash_seed)
    return outdir


@pytest.fixture(scope="module")
def bundles(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return {
        "imageqc": write_image_bundle(tmp_path_factory.mktemp("image-bundle") / "bundle"),
        "moleculeqc": write_molecule_bundle(tmp_path_factory.mktemp("molecule-bundle")),
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory, bundles: dict[str, Path]) -> tuple[Path, Path]:
    image_bundle, molecule_bundle = bundles["imageqc"], bundles["moleculeqc"]
    first, second = (
        _run(image_bundle, molecule_bundle, tmp_path_factory.mktemp(name), seed)
        for name, seed in (("a", "1"), ("b", "2"))
    )
    return first, second


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _first_difference(first: bytes, second: bytes) -> str:
    try:
        first_lines, second_lines = (data.decode("utf-8").splitlines() for data in (first, second))
    except UnicodeDecodeError:
        return "binary"
    diff = difflib.unified_diff(first_lines, second_lines, lineterm="", n=0)
    return " | ".join(line for line in diff if line[:1] in "+-" and line[:3] not in ("+++", "---"))[
        :300
    ]


def test_two_runs_write_the_same_bytes(runs: tuple[Path, Path]) -> None:
    first, second = (_files(root) for root in runs)
    assert sorted(first) == sorted(second)
    different = {
        name: _first_difference(first[name], second[name])
        for name in sorted(first)
        if first[name] != second[name]
    }
    assert different == {}, f"files that differ between two runs: {different}"


@pytest.mark.parametrize(
    ("analysis", "html"), [("imageqc", IMAGE_REPORT), ("moleculeqc", MOLECULE_REPORT)]
)
def test_the_report_does_not_name_the_output_directory(
    runs: tuple[Path, Path], analysis: str, html: str
) -> None:
    outdir = runs[0] / analysis
    text = (outdir / html).read_text(encoding="utf-8")
    assert str(outdir) not in text
    assert str(outdir.resolve()) not in text


@pytest.mark.parametrize(
    ("analysis", "html"), [("imageqc", IMAGE_REPORT), ("moleculeqc", MOLECULE_REPORT)]
)
def test_the_report_does_not_name_the_bundle_path(
    runs: tuple[Path, Path], bundles: dict[str, Path], analysis: str, html: str
) -> None:
    text = (runs[0] / analysis / html).read_text(encoding="utf-8")
    bundle = bundles[analysis]
    assert (str(bundle) in text, str(bundle.resolve()) in text) == (False, False)


def test_every_output_file_has_the_mode_of_a_plain_open(
    runs: tuple[Path, Path], tmp_path: Path
) -> None:
    plain = tmp_path / "plain"
    plain.write_text("x")
    expected = stat.S_IMODE(plain.stat().st_mode)
    modes = {
        str(path.relative_to(runs[0])): stat.S_IMODE(path.stat().st_mode)
        for path in runs[0].rglob("*")
        if path.is_file()
    }
    assert {name: oct(mode) for name, mode in modes.items() if mode != expected} == {}
