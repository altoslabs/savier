"""Tests for the MultiQC custom-content files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from savier.imageqc.grading import grade as grade_image
from savier.moleculeqc.grading import grade as grade_molecule
from savier.multiqc import ANALYSES, check_sample_id, file_names, write_multiqc_files
from savier.thresholds import read_imageqc_thresholds, read_moleculeqc_thresholds


def _read_tsv(path: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    """Split a custom-content TSV the way MultiQC does: ``#`` lines are YAML."""
    lines = path.read_text(encoding="utf-8").splitlines()
    head = [line[1:] for line in lines if line.startswith("#")]
    rows = [line.split("\t") for line in lines if not line.startswith("#")]
    assert len(rows) == 2, rows
    return yaml.safe_load("\n".join(head)), rows[0], rows[1]


@pytest.fixture
def image_grading(image_outputs: dict[str, Any]) -> dict[str, Any]:
    o = image_outputs
    return grade_image(
        o["roi"], o["intensity"], o["cells"], o["snr"], read_imageqc_thresholds().config
    )


@pytest.fixture
def molecule_grading(molecule_metrics: dict[str, Any]) -> dict[str, Any]:
    return grade_molecule(molecule_metrics, read_moleculeqc_thresholds().config)


@pytest.fixture
def gradings(
    image_grading: dict[str, Any], molecule_grading: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    return {"imageqc": image_grading, "moleculeqc": molecule_grading}


@pytest.mark.parametrize("analysis", sorted(ANALYSES))
def test_files_carry_the_mqc_suffix(
    tmp_path: Path, gradings: dict[str, dict[str, Any]], analysis: str
) -> None:
    paths = write_multiqc_files(tmp_path, analysis, gradings[analysis], "s1")
    assert [p.name for p in paths] == list(file_names(analysis))
    assert all(p.stem.endswith("_mqc") for p in paths)


@pytest.mark.parametrize("analysis", sorted(ANALYSES))
def test_general_stats_hold_the_headline_values(
    tmp_path: Path, gradings: dict[str, dict[str, Any]], analysis: str
) -> None:
    write_multiqc_files(tmp_path, analysis, gradings[analysis], "s1")
    config, header, row = _read_tsv(tmp_path / file_names(analysis)[0])
    spec = ANALYSES[analysis]
    assert config["plot_type"] == "generalstats"
    assert [next(iter(h)) for h in config["headers"]] == list(spec.general)
    assert header == ["Sample", *spec.general]
    assert row[0] == "s1"


def test_values_are_scaled_to_their_unit(tmp_path: Path, image_grading: dict[str, Any]) -> None:
    write_multiqc_files(tmp_path, "imageqc", image_grading, "s1")
    config, header, row = _read_tsv(tmp_path / file_names("imageqc")[0])
    values = dict(zip(header, row, strict=True))
    usable = image_grading["metrics"]["usable_tissue"]["value"]
    assert float(values["usable_tissue"]) == pytest.approx(100 * usable)
    assert config["headers"][1] == {
        "usable_tissue": {
            "title": "Usable tissue",
            "description": "Image QC: Usable tissue",
            "suffix": "%",
        }
    }


def test_the_median_cell_size_column_is_in_square_micrometres(
    tmp_path: Path, molecule_grading: dict[str, Any]
) -> None:
    write_multiqc_files(tmp_path, "moleculeqc", molecule_grading, "s1")
    config, _, _ = _read_tsv(tmp_path / file_names("moleculeqc")[2])
    assert config["headers"]["median_cell_size"]["suffix"] == " µm²"


@pytest.mark.parametrize("analysis", sorted(ANALYSES))
def test_verdict_table_lists_every_category(
    tmp_path: Path, gradings: dict[str, dict[str, Any]], analysis: str
) -> None:
    write_multiqc_files(tmp_path, analysis, gradings[analysis], "s1")
    table = yaml.safe_load((tmp_path / file_names(analysis)[1]).read_text(encoding="utf-8"))
    keys = [key for key, _ in ANALYSES[analysis].categories]
    assert table["plot_type"] == "table"
    assert table["parent_id"] == "savier"
    assert list(table["headers"]) == keys
    assert table["data"] == {
        "s1": {key: gradings[analysis]["categories"][key]["verdict"] for key in keys}
    }


@pytest.mark.parametrize("analysis", sorted(ANALYSES))
def test_metrics_table_pairs_each_value_with_its_verdict(
    tmp_path: Path, gradings: dict[str, dict[str, Any]], analysis: str
) -> None:
    write_multiqc_files(tmp_path, analysis, gradings[analysis], "s1")
    config, header, row = _read_tsv(tmp_path / file_names(analysis)[2])
    metrics = gradings[analysis]["metrics"]
    values = dict(zip(header[1:], row[1:], strict=True))
    keys = [c.key for c in ANALYSES[analysis].columns]
    assert header[1:] == [k for key in keys for k in (key, f"{key}_verdict")]
    assert list(config["headers"]) == header[1:]
    assert all(values[f"{key}_verdict"] == metrics[key]["verdict"] for key in keys)


def test_ungraded_cell_metrics_are_left_out(tmp_path: Path, image_outputs: dict[str, Any]) -> None:
    o = image_outputs
    graded = grade_image(o["roi"], o["intensity"], None, o["snr"], read_imageqc_thresholds().config)
    write_multiqc_files(tmp_path, "imageqc", graded, "s1")
    _, header, _ = _read_tsv(tmp_path / file_names("imageqc")[2])
    assert "blurry" not in header and "tiles_in_focus" in header


def test_missing_value_is_an_empty_cell(tmp_path: Path, molecule_metrics: dict[str, Any]) -> None:
    molecule_metrics["log2_gene_vs_control_median_ratio"] = None
    graded = grade_molecule(molecule_metrics, read_moleculeqc_thresholds().config)
    write_multiqc_files(tmp_path, "moleculeqc", graded, "s1")
    _, header, row = _read_tsv(tmp_path / file_names("moleculeqc")[2])
    values = dict(zip(header, row, strict=True))
    assert (values["gene_vs_control_shift"], values["gene_vs_control_shift_verdict"]) == ("", "N/A")


def test_unknown_analysis_raises(tmp_path: Path, image_grading: dict[str, Any]) -> None:
    with pytest.raises(KeyError):
        write_multiqc_files(tmp_path, "unknown", image_grading, "s1")


@pytest.mark.parametrize("analysis", sorted(ANALYSES))
def test_each_table_has_its_own_anchor(
    tmp_path: Path, gradings: dict[str, dict[str, Any]], analysis: str
) -> None:
    _, verdicts, metrics = file_names(analysis)
    write_multiqc_files(tmp_path, analysis, gradings[analysis], "s1")
    anchors = {
        yaml.safe_load((tmp_path / verdicts).read_text(encoding="utf-8"))["section_anchor"],
        _read_tsv(tmp_path / metrics)[0]["section_anchor"],
    }
    assert anchors == {f"savier_{analysis}_verdicts", f"savier_{analysis}_metrics"}


@pytest.mark.parametrize("sample_id", ["a\tb", "a\nb", "a\rb"])
def test_a_sample_id_with_a_tab_or_a_line_break_writes_no_file(
    tmp_path: Path, image_grading: dict[str, Any], sample_id: str
) -> None:
    with pytest.raises(ValueError, match="holds a tab or a line break"):
        write_multiqc_files(tmp_path, "imageqc", image_grading, sample_id)
    assert list(tmp_path.iterdir()) == []


def test_a_plain_sample_id_passes_the_check() -> None:
    assert check_sample_id("sample A-1") == "sample A-1"
