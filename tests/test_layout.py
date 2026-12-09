"""Tests of savier.layout."""

from __future__ import annotations

from pathlib import Path

import pytest

from savier.exceptions import OutputDirectoryError
from savier.layout import check_no_other_outputs, remove_outputs


def test_only_the_listed_files_and_directories_are_removed(tmp_path: Path) -> None:
    (tmp_path / "out.json").write_text("{}")
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "a.png").write_bytes(b"png")
    (tmp_path / "notes.txt").write_text("the user's")
    (tmp_path / "other").mkdir()
    removed = remove_outputs(tmp_path, ["out.json", "absent.csv"], ["figures", "absent"])
    assert removed == [tmp_path / "out.json", tmp_path / "figures"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "other"]


def test_a_listed_file_name_that_is_a_directory_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "out.json").mkdir()
    assert remove_outputs(tmp_path, ["out.json"], []) == []
    assert (tmp_path / "out.json").is_dir()


def test_a_missing_output_directory_holds_nothing(tmp_path: Path) -> None:
    assert remove_outputs(tmp_path / "absent", ["out.json"], ["figures"]) == []


IMAGE = (("roi_qc_metrics.json", "versions.yml"), ("figures", "figures_cell_centred"))
MOLECULE = (("molecule_qc_metrics.json", "versions.yml"), ("figures", "figures_source"))


def test_an_outdir_with_the_other_analysis_outputs_raises_naming_them(tmp_path: Path) -> None:
    (tmp_path / "molecule_qc_metrics.json").write_text("{}")
    (tmp_path / "figures_source").mkdir()
    with pytest.raises(
        OutputDirectoryError, match=r"molecule QC outputs \(figures_source, molecule_qc_metrics"
    ):
        check_no_other_outputs(tmp_path, IMAGE, MOLECULE, "molecule QC")


def test_the_names_both_analyses_write_do_not_count(tmp_path: Path) -> None:
    (tmp_path / "versions.yml").write_text("x")
    (tmp_path / "figures").mkdir()
    (tmp_path / "notes.txt").write_text("not an output")
    check_no_other_outputs(tmp_path, IMAGE, MOLECULE, "molecule QC")
