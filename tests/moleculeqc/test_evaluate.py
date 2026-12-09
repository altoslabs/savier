"""Tests of savier.moleculeqc.evaluate."""

from __future__ import annotations

import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

import savier
from savier.cli import main
from savier.exceptions import BundleError
from savier.layout import (
    FIGURES_DIR,
    MOLECULEQC_OUTPUT_DIRS,
    MOLECULEQC_OUTPUT_FILES,
)
from savier.moleculeqc.evaluate import evaluate
from savier.moleculeqc.figures import FIGURE_DPI
from savier.moleculeqc.grading import grade
from savier.moleculeqc.layout import (
    VERSIONS_STEP,
)
from savier.moleculeqc.report import REPORT_FILE, report
from savier.report.versions import read_versions
from savier.thresholds import (
    read_moleculeqc_thresholds,
)
from tests.moleculeqc.bundle import FOVS, write_bundle, write_tables
from tests.moleculeqc.metric_keys import EXPECTED_TOP_LEVEL_KEYS

#: The figures of the synthetic bundle; every one of the report's figures is drawn.
FIGURE_NAMES = (
    "cell_size_distribution",
    "cell_size_distribution_log",
    "nucleus_molecule_fraction_per_cell_distribution",
    "nucleus_to_cell_size_fraction_per_cell_distribution",
    "num_genes_per_cell",
    "num_molecules_per_cell",
    "num_molecules_per_feature",
    "quality_by_fov",
    "quality_distributions_comprehensive",
    "unassigned_per_gene",
)

#: The files of a default run: what the report reads.
DEFAULT_FILES = {
    "versions.yml",
    "molecule_qc_metrics.json",
    "molecule_qc_manifest.json",
    *(f"figures/{name}.png" for name in FIGURE_NAMES),
}

EXPECTED_FILES = {
    "df_spatial_quality.csv",
    "versions.yml",
    "molecule_qc_metrics.json",
    "molecule_qc_manifest.json",
    "num_genes_per_cell.csv",
    "num_molecules_per_cell.csv",
    "retained_genes.csv",
    *(
        f"figures/{name}.{ext}"
        for name in (
            "cell_size_distribution",
            "cell_size_distribution_log",
            "nucleus_molecule_fraction_per_cell_distribution",
            "nucleus_to_cell_size_fraction_per_cell_distribution",
            "num_genes_per_cell",
            "num_molecules_per_cell",
            "num_molecules_per_feature",
            "quality_by_fov",
            "quality_distributions_comprehensive",
            "unassigned_per_gene",
        )
        for ext in ("pdf", "png")
    ),
    *(
        f"figures_source/{name}.csv"
        for name in (
            "cell_size_distribution",
            "nucleus_molecule_fraction_per_cell_distribution",
            "nucleus_to_cell_size_fraction_per_cell_distribution",
            "num_genes_per_cell",
            "num_molecules_per_cell",
            "num_molecules_per_feature",
            "quality_by_fov",
            "quality_distributions_comprehensive",
            "unassigned_per_gene",
        )
    ),
}


EXPECTED_FOV_KEYS = [
    "fov_id",
    "n_molecules",
    "mean_qv",
    "pct_above_qv20",
    "dev_z",
    "status",
    "molecule_dev_z",
    "molecule_status",
    "pct_unassigned",
]


_QV_COLUMNS = ["qv", "codeword_category", "fov_name", "feature_name"]


EXPECTED_CSV_COLUMNS = {
    "df_spatial_quality.csv": _QV_COLUMNS,
    "num_genes_per_cell.csv": ["num_of_genes"],
    "num_molecules_per_cell.csv": ["num_of_molecules"],
    "retained_genes.csv": ["feature_name", "n_molecules", "is_gene"],
    "figures_source/cell_size_distribution.csv": [
        "cell_id",
        "cell_size",
        "mean_cell_size",
        "median_cell_size",
    ],
    "figures_source/nucleus_molecule_fraction_per_cell_distribution.csv": [
        "cell_id",
        "nucleus_fraction",
    ],
    "figures_source/nucleus_to_cell_size_fraction_per_cell_distribution.csv": [
        "nucleus_area",
        "cell_area",
        "nucleus_size_fraction",
    ],
    "figures_source/num_genes_per_cell.csv": ["n_genes_per_cell", "n_genes_threshold"],
    "figures_source/num_molecules_per_cell.csv": ["n_molecules_per_cell", "n_mols_threshold_cell"],
    "figures_source/num_molecules_per_feature.csv": [
        "feature_name",
        "n_molecules",
        "is_gene",
        "n_mols_threshold",
    ],
    "figures_source/quality_by_fov.csv": _QV_COLUMNS,
    "figures_source/quality_distributions_comprehensive.csv": _QV_COLUMNS,
    "figures_source/unassigned_per_gene.csv": [
        "feature_name",
        "total",
        "unassigned",
        "perc_unassigned",
    ],
}


@pytest.fixture(scope="module")
def outdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    bundle = write_bundle(tmp_path_factory.mktemp("bundle"))

    out = tmp_path_factory.mktemp("out") / "moleculeqc"
    result = CliRunner().invoke(
        main,
        [
            "moleculeqc",
            "evaluate",
            "--xenium-bundle-dir",
            str(bundle),
            "--outdir",
            str(out),
            "--full-outputs",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    return out


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def default_outdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    bundle = write_bundle(tmp_path_factory.mktemp("bundle"))
    out = tmp_path_factory.mktemp("default") / "moleculeqc"
    evaluate(bundle, out)
    return out


def test_output_file_names(outdir: Path) -> None:
    assert _files(outdir) == EXPECTED_FILES


def test_a_default_run_writes_only_what_the_report_reads(default_outdir: Path) -> None:
    assert _files(default_outdir) == DEFAULT_FILES


def test_a_default_run_writes_the_same_bytes_as_a_full_run(
    outdir: Path, default_outdir: Path
) -> None:
    differ = [
        name
        for name in sorted(DEFAULT_FILES - {"molecule_qc_manifest.json"})
        if (outdir / name).read_bytes() != (default_outdir / name).read_bytes()
    ]
    assert differ == []


def test_the_manifest_lists_every_file_of_the_run(outdir: Path, default_outdir: Path) -> None:
    for root, expected in ((outdir, EXPECTED_FILES), (default_outdir, DEFAULT_FILES)):
        record = json.loads((root / "molecule_qc_manifest.json").read_text())
        assert record["files"] == sorted(expected - {"molecule_qc_manifest.json"})
    assert json.loads((outdir / "molecule_qc_manifest.json").read_text())["full_outputs"]


def test_metrics_json_top_level_keys(outdir: Path) -> None:
    metrics = json.loads((outdir / "molecule_qc_metrics.json").read_text())
    assert list(metrics) == EXPECTED_TOP_LEVEL_KEYS


def test_metrics_json_records_the_grading_and_the_threshold_file(outdir: Path) -> None:
    metrics = json.loads((outdir / "molecule_qc_metrics.json").read_text())
    grading = metrics.pop("grading")
    assert grading == {
        "schema_version": grading["schema_version"],
        "thresholds": read_moleculeqc_thresholds().record,
        **grade(metrics, read_moleculeqc_thresholds().config),
    }


def test_metrics_json_per_fov_keys(outdir: Path) -> None:
    fov_summary = json.loads((outdir / "molecule_qc_metrics.json").read_text())["fov_summary"]
    assert len(fov_summary) == len(FOVS)
    assert all(list(row) == EXPECTED_FOV_KEYS for row in fov_summary)


@pytest.mark.parametrize("name", sorted(EXPECTED_CSV_COLUMNS))
def test_csv_columns(outdir: Path, name: str) -> None:
    with (outdir / name).open(newline="") as fh:
        header = next(csv.reader(fh))
    assert header == EXPECTED_CSV_COLUMNS[name]


N_TIED_GENES = 600


@pytest.fixture(scope="module")
def tied_moleculeqc(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every gene has 20 molecules, 0/5/10 of them unassigned: three large ties."""

    rng = np.random.default_rng(11)
    genes = [f"Gene{i:03d}" for i in range(N_TIED_GENES)]
    feature = np.repeat(genes, 20)
    n_unassigned = np.repeat(rng.choice([0, 5, 10], N_TIED_GENES), 20)
    position = np.tile(np.arange(20), N_TIED_GENES)
    cells = np.array([f"cell{i:03d}" for i in range(7)])
    cell_id = np.where(position < n_unassigned, "UNASSIGNED", cells[position % 7])
    n = len(feature)
    tx = pd.DataFrame(
        {
            "cell_id": cell_id,
            "qv": rng.uniform(5.0, 40.0, n).astype(np.float32),
            "fov_name": rng.choice(["aa_1", "aa_2"], n),
            "codeword_category": "predesigned_gene",
            "is_gene": True,
            "feature_name": feature,
            "overlaps_nucleus": rng.integers(0, 2, n).astype(np.uint8),
        }
    ).sample(frac=1.0, random_state=0)
    bundle = tmp_path_factory.mktemp("tied")
    (bundle / "morphology_focus").mkdir()
    write_tables(bundle, tx, rng)
    out = tmp_path_factory.mktemp("tied-out") / "moleculeqc"
    result = CliRunner().invoke(
        main,
        [
            "moleculeqc",
            "evaluate",
            "--xenium-bundle-dir",
            str(bundle),
            "--outdir",
            str(out),
            "--full-outputs",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    return out


def test_unassigned_per_gene_ties_are_in_feature_order(tied_moleculeqc: Path) -> None:
    table = pd.read_csv(tied_moleculeqc / "figures_source" / "unassigned_per_gene.csv")
    assert table["perc_unassigned"].nunique() == 3
    expected = table.sort_values(
        ["perc_unassigned", "feature_name"], ascending=[False, True]
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(table, expected)


def test_the_density_status_reads_its_own_thresholds(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path / "bundle")
    cfg = read_moleculeqc_thresholds().config
    # Both cuts far above every deviation: every eligible FoV is a density FAIL.
    cfg["fov_density"]["z_warn"] = cfg["fov_density"]["z_fail"] = -1000.0
    path = tmp_path / "thresholds.yaml"
    path.write_text(yaml.safe_dump({"moleculeqc": cfg}))

    evaluate(bundle, tmp_path / "out", thresholds=path)

    rows = json.loads((tmp_path / "out" / "molecule_qc_metrics.json").read_text())["fov_summary"]
    assert {r["molecule_status"] for r in rows} == {"FAIL"}
    assert "FAIL" not in {r["status"] for r in rows}


def test_memory_lines_go_to_the_log(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    bundle = write_bundle(tmp_path / "bundle")
    with caplog.at_level("INFO"):
        evaluate(bundle, tmp_path / "out")
    assert "[MEM] PEAK" in caplog.text


def test_importing_molecule_qc_leaves_the_matplotlib_settings_alone() -> None:
    code = (
        "import matplotlib, json; before = json.dumps(dict(matplotlib.rcParams), default=str); "
        "import savier.moleculeqc.evaluate; "
        "print(before == json.dumps(dict(matplotlib.rcParams), default=str))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


def test_the_figure_style_holds_only_inside_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib.pyplot as plt

    seen = []

    def first_step() -> None:
        seen.append(plt.rcParams["figure.dpi"])
        raise RuntimeError("stop")

    evaluate_module = importlib.import_module("savier.moleculeqc.evaluate")
    monkeypatch.setattr(evaluate_module, "size_thread_pools", first_step)
    dpi = plt.rcParams["figure.dpi"]
    with pytest.raises(RuntimeError, match="stop"):
        evaluate(tmp_path, tmp_path / "out")
    assert (seen, plt.rcParams["figure.dpi"]) == ([FIGURE_DPI], dpi)


def test_a_missing_bundle_directory_raises_naming_it(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="not found: .*absent"):
        evaluate(tmp_path / "absent", tmp_path / "out")


def test_a_missing_bundle_file_raises_naming_it(tmp_path: Path) -> None:
    (tmp_path / "morphology_focus").mkdir()
    with pytest.raises(BundleError, match="has no transcripts.parquet"):
        evaluate(tmp_path, tmp_path / "out")


def test_a_transcript_table_without_a_required_column_raises(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path / "bundle")
    tx = pd.read_parquet(bundle / "transcripts.parquet")
    tx.drop(columns=["qv"]).to_parquet(bundle / "transcripts.parquet", index=False)
    with pytest.raises(BundleError, match=r"no column\(s\) \['qv'\]"):
        evaluate(bundle, tmp_path / "out")


def test_a_rerun_leaves_no_output_of_an_earlier_run(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path / "bundle")
    outdir = tmp_path / "out"
    outdir.mkdir()
    stale = "stale output of an earlier run"
    for name in MOLECULEQC_OUTPUT_FILES:
        (outdir / name).write_text(stale)
    for name in MOLECULEQC_OUTPUT_DIRS:
        (outdir / name).mkdir()
        (outdir / name / "stale_figure.png").write_text(stale)

    evaluate(bundle, outdir)
    html = report(outdir, bundle, "s1").read_text(encoding="utf-8")

    left = [p for p in outdir.rglob("*") if p.is_file() and p.read_bytes() == stale.encode()]
    assert left == []
    assert not (outdir / FIGURES_DIR / "stale_figure.png").exists()
    assert (outdir / REPORT_FILE).is_file()
    assert stale not in html


def test_the_run_records_its_software_versions(outdir: Path) -> None:
    # evaluate writes versions.yml at the start of the run.
    versions = read_versions(outdir, VERSIONS_STEP)
    assert list(versions)[:2] == ["savier", "python"]
    assert versions["savier"] == savier.__version__


def test_the_run_records_its_negative_control_prefixes(outdir: Path) -> None:
    from savier.feature_names import NEG_CONTROL_PREFIXES

    versions = read_versions(outdir, VERSIONS_STEP)
    assert versions["non_gene_prefixes"] == list(NEG_CONTROL_PREFIXES)


def test_an_outdir_of_image_qc_raises_and_keeps_its_files(tmp_path: Path) -> None:
    from savier.exceptions import OutputDirectoryError

    outdir = tmp_path / "out"
    outdir.mkdir()
    (outdir / "roi_qc_metrics.json").write_text("{}")
    with pytest.raises(OutputDirectoryError, match="image QC outputs"):
        evaluate(tmp_path, outdir)
    assert [p.name for p in outdir.iterdir()] == ["roi_qc_metrics.json"]


def test_a_thresholds_file_edited_mid_run_does_not_change_the_grading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from savier.moleculeqc import evaluate as evaluate_module

    bundle = write_bundle(tmp_path / "bundle")
    path = tmp_path / "thresholds.yaml"
    original = yaml.safe_dump({"moleculeqc": read_moleculeqc_thresholds().config}).encode()
    path.write_bytes(original)
    real = evaluate_module.molecules_and_genes_per_cell

    def _edit_then_run(*args: Any, **kwargs: Any) -> Any:
        path.write_bytes(original + b"# edited during the run\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(evaluate_module, "molecules_and_genes_per_cell", _edit_then_run)
    evaluate(bundle, tmp_path / "out", thresholds=path)

    grading = json.loads((tmp_path / "out" / "molecule_qc_metrics.json").read_text())["grading"]
    assert grading["thresholds"]["sha256"] == hashlib.sha256(original).hexdigest()
