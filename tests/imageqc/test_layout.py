"""Tests of savier.imageqc.layout: a run leaves no output of an earlier run behind."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import savier
from savier.imageqc.evaluate import evaluate
from savier.imageqc.grading import load_outputs
from savier.imageqc.layout import (
    VERSIONS_STEP,
    clear_outputs,
)
from savier.imageqc.report import REPORT_FILE, report
from savier.layout import (
    CELL_METRICS_FILE,
    FIGURES_DIR,
    IMAGEQC_OUTPUT_DIRS,
    IMAGEQC_OUTPUT_FILES,
    SNR_FILE,
)
from savier.report.versions import read_versions
from savier.verdicts import NOT_AVAILABLE, NOT_COMPUTED
from tests.imageqc.bundle import write_bundle

STALE = "stale output of an earlier run"


def _plant_stale_outputs(outdir: Path) -> None:
    outdir.mkdir(parents=True)
    for name in IMAGEQC_OUTPUT_FILES:
        (outdir / name).write_text(STALE)
    for name in IMAGEQC_OUTPUT_DIRS:
        (outdir / name).mkdir()
        (outdir / name / "stale_figure.png").write_text(STALE)
    (outdir / "notes.txt").write_text("the user's")


def test_clear_outputs_removes_the_image_outputs_and_nothing_else(tmp_path: Path) -> None:
    _plant_stale_outputs(tmp_path / "out")
    removed = clear_outputs(tmp_path / "out")
    assert sorted(p.name for p in removed) == sorted([*IMAGEQC_OUTPUT_FILES, *IMAGEQC_OUTPUT_DIRS])
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["notes.txt"]


@pytest.fixture(scope="module")
def rerun(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run without SNR, on a bundle without cells, into a directory of an earlier run."""
    bundle = write_bundle(tmp_path_factory.mktemp("bundle") / "bundle")
    (bundle / "cells.parquet").unlink()
    outdir = tmp_path_factory.mktemp("out") / "imageqc"
    _plant_stale_outputs(outdir)
    evaluate(bundle, outdir, device="cpu", sample_id="synthetic", no_snr=True)
    report(outdir, bundle, "synthetic")
    return outdir


def test_no_stale_file_survives_the_run(rerun: Path) -> None:
    stale = [p for p in rerun.rglob("*") if p.is_file() and p.read_bytes() == STALE.encode()]
    assert stale == []
    assert not (rerun / FIGURES_DIR / "stale_figure.png").exists()


def test_the_run_writes_neither_snr_nor_cell_metrics(rerun: Path) -> None:
    assert not (rerun / SNR_FILE).exists()
    assert not (rerun / CELL_METRICS_FILE).exists()


def test_the_run_keeps_a_file_it_does_not_own(rerun: Path) -> None:
    assert (rerun / "notes.txt").read_text() == "the user's"


def test_grading_shows_snr_and_cells_as_not_run(rerun: Path) -> None:
    grading = load_outputs(rerun).grading
    assert grading is not None
    categories = grading["categories"]
    assert categories["signal_to_noise"]["verdict"] == NOT_COMPUTED
    assert categories["cell_quality"]["verdict"] == NOT_AVAILABLE


def test_the_report_shows_no_stale_content(rerun: Path) -> None:
    html = (rerun / REPORT_FILE).read_text(encoding="utf-8")
    assert STALE not in html
    assert "No SNR block in roi_qc_metrics.json" in html


def test_the_status_file_is_this_runs(rerun: Path) -> None:
    status = json.loads((rerun / "image_qc_status.json").read_text())
    assert status == {"status": "ok", "sample_id": "synthetic"}


def test_the_run_records_its_software_versions(rerun: Path) -> None:
    # The versions at analysis time; the report shows these, not the render's.
    versions = read_versions(rerun, VERSIONS_STEP)
    assert (versions["savier"], "numpy" in versions) == (savier.__version__, True)
    html = (rerun / REPORT_FILE).read_text(encoding="utf-8")
    assert f"savier={savier.__version__}; python=" in html
