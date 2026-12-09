"""Tests of savier.moleculeqc.layout."""

from __future__ import annotations

from pathlib import Path

from savier.layout import MOLECULEQC_OUTPUT_DIRS, MOLECULEQC_OUTPUT_FILES
from savier.moleculeqc.layout import (
    clear_outputs,
)


def test_clear_outputs_removes_the_molecule_outputs_and_nothing_else(tmp_path: Path) -> None:
    for name in MOLECULEQC_OUTPUT_FILES:
        (tmp_path / name).write_text("stale")
    for name in MOLECULEQC_OUTPUT_DIRS:
        (tmp_path / name).mkdir()
        (tmp_path / name / "stale.png").write_bytes(b"stale")
    (tmp_path / "notes.txt").write_text("the user's")
    removed = clear_outputs(tmp_path)
    assert sorted(p.name for p in removed) == sorted(
        [*MOLECULEQC_OUTPUT_FILES, *MOLECULEQC_OUTPUT_DIRS]
    )
    assert [p.name for p in tmp_path.iterdir()] == ["notes.txt"]
