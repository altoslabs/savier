"""Image QC end to end, on the CPU, on a small synthetic bundle (real SimpleITK filters)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from savier.feature_names import NEG_CONTROL_PREFIXES
from savier.imageqc.evaluate import evaluate
from savier.imageqc.report import report
from tests.imageqc.bundle import write_bundle
from tests.imageqc.report_figures import FIGURES

VERDICTS = {"PASS", "WARN", "FAIL", "N/A", "NOT_COMPUTED"}

OUTPUTS = {
    "SNR_roi_tx.parquet",
    "dense_intensity_regions_summary.csv",
    "figures",
    "figures_cell_centred",
    "grid_roi_focus_scores.csv",
    "image_qc_cell_metrics.csv",
    "image_qc_cell_metrics.json",
    "image_qc_metrics.csv",
    "image_qc_manifest.json",
    "image_qc_metrics.json",
    "image_qc_report.html",
    "image_qc_status.json",
    "intensity_assessment.json",
    "roi_blur_threshold.json",
    "roi_count.txt",
    "roi_qc_metrics.json",
    "roi_size.txt",
    "savier_imageqc_general_stats_mqc.tsv",
    "savier_imageqc_metrics_mqc.tsv",
    "savier_imageqc_verdicts_mqc.yaml",
    "snr_metrics.json",
    "versions.yml",
}


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    bundle = write_bundle(tmp_path_factory.mktemp("bundle") / "bundle")
    outdir = tmp_path_factory.mktemp("out") / "imageqc"
    evaluate(bundle, outdir, device="cpu", sample_id="synthetic", full_outputs=True)
    report(outdir, bundle, "synthetic", full_outputs=True)
    return bundle, outdir


#: The top level of a default run: what the report reads, and the report.
DEFAULT_OUTPUTS = {
    "figures",
    "image_qc_manifest.json",
    "image_qc_metrics.json",
    "image_qc_report.html",
    "image_qc_status.json",
    "roi_qc_metrics.json",
    "versions.yml",
}


@pytest.fixture(scope="module")
def default_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    bundle = write_bundle(tmp_path_factory.mktemp("bundle") / "bundle")
    outdir = tmp_path_factory.mktemp("default") / "imageqc"
    evaluate(bundle, outdir, device="cpu", sample_id="synthetic")
    report(outdir, bundle, "synthetic")
    return bundle, outdir


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_a_default_run_writes_only_what_the_report_reads(
    default_run: tuple[Path, Path],
) -> None:
    _bundle, outdir = default_run
    figures = {p.relative_to(outdir).as_posix() for p in (outdir / "figures").rglob("*")}
    expected = {f"figures/{name}.png" for name in FIGURES}
    assert ({p.name for p in outdir.iterdir()}, figures) == (DEFAULT_OUTPUTS, expected)


def test_a_default_run_writes_the_same_bytes_as_a_full_run(
    run: tuple[Path, Path], default_run: tuple[Path, Path]
) -> None:
    (_b, full), (_d, default) = run, default_run
    # The manifests differ, the report HTML by its file list, and
    # roi_qc_metrics.json names SNR_roi_tx.parquet only when the run writes it.
    own = {"image_qc_manifest.json", "image_qc_report.html", "roi_qc_metrics.json"}
    differ = [
        name
        for name in sorted(_files(default) - own)
        if (full / name).read_bytes() != (default / name).read_bytes()
    ]
    assert differ == []


def test_the_default_tile_metrics_lack_only_the_parquet_name(
    run: tuple[Path, Path], default_run: tuple[Path, Path]
) -> None:
    (_b, full), (_d, default) = run, default_run
    full_roi, default_roi = (
        _json(full, "roi_qc_metrics.json"),
        _json(default, "roi_qc_metrics.json"),
    )
    del full_roi["snr"]["components"]["SNR_roi_tx"]["per_roi_table_file"]
    assert full_roi == default_roi


def test_the_manifest_lists_every_file_that_evaluate_wrote(
    run: tuple[Path, Path], default_run: tuple[Path, Path]
) -> None:
    report_files = {"image_qc_report.html"} | {
        f"savier_imageqc_{part}"
        for part in ("general_stats_mqc.tsv", "metrics_mqc.tsv", "verdicts_mqc.yaml")
    }
    for _bundle, outdir in (run, default_run):
        record = _json(outdir, "image_qc_manifest.json")
        evaluate_files = _files(outdir) - report_files - {"image_qc_manifest.json"}
        assert record["files"] == sorted(evaluate_files)


def _json(outdir: Path, name: str) -> dict:
    return json.loads((outdir / name).read_text())


def test_the_run_writes_every_output(run: tuple[Path, Path]) -> None:
    _bundle, outdir = run
    assert {p.name for p in outdir.iterdir()} == OUTPUTS


def test_the_cell_figures_in_both_trees_are_the_same_files(run: tuple[Path, Path]) -> None:
    _bundle, outdir = run
    cell_centred = sorted((outdir / "figures_cell_centred").glob("*.png"))
    assert len(cell_centred) == 9
    for png in cell_centred:
        assert (outdir / "figures" / png.name).read_bytes() == png.read_bytes()


def test_every_category_has_a_verdict(run: tuple[Path, Path]) -> None:
    _bundle, outdir = run
    categories = _json(outdir, "roi_qc_metrics.json")["grading"]["categories"]
    assert categories
    assert {c["verdict"] for c in categories.values()} <= VERDICTS


def test_transcript_snr_runs_and_slide_snr_is_skipped_without_a_matrix(
    run: tuple[Path, Path],
) -> None:
    _bundle, outdir = run
    components = _json(outdir, "snr_metrics.json")["components"]
    assert components["SNR_roi_tx"]["status"] == "ok"
    assert components["SNR_slide_plummer"]["status"] == "skipped"


def test_the_cells_carry_both_texture_classes(run: tuple[Path, Path]) -> None:
    bundle, outdir = run
    cells = pd.read_csv(outdir / "image_qc_metrics.csv")
    assert 0 < len(cells) <= len(pd.read_parquet(bundle / "cells.parquet"))
    assert set(cells["is_low_nuclear_texture"]) == {True, False}


def test_the_status_file_names_the_sample(run: tuple[Path, Path]) -> None:
    _bundle, outdir = run
    assert _json(outdir, "image_qc_status.json") == {"status": "ok", "sample_id": "synthetic"}


def test_versions_yml_records_the_result_libraries_and_the_device(
    run: tuple[Path, Path],
) -> None:
    import yaml

    _bundle, outdir = run
    recorded = yaml.safe_load((outdir / "versions.yml").read_text())["savier imageqc evaluate"]
    libraries = {"numpy", "scipy", "scikit-image", "scikit-learn", "SimpleITK", "tifffile"}
    assert libraries <= set(recorded)
    assert (recorded["device"], recorded["gpus"]) == ("cpu", 0)
    assert recorded["non_gene_prefixes"] == list(NEG_CONTROL_PREFIXES)
    assert "cupy-cuda12x" not in recorded
