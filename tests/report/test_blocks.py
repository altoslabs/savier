"""Tests of savier.report.blocks: each block checks its arguments when it is built."""

from __future__ import annotations

from pathlib import Path

import pytest

from savier.report import Callout, Figure, Heading, Note, Section, Table, Tabs, Verdict


@pytest.fixture
def png_file(tmp_path: Path) -> Path:
    path = tmp_path / "plot.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    return path


def test_heading_rejects_level_out_of_range() -> None:
    with pytest.raises(ValueError, match="level"):
        Heading("x", 7)


def test_figure_rejects_non_png_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="png"):
        Figure(tmp_path / "plot.pdf")


def test_table_rejects_ragged_row() -> None:
    with pytest.raises(ValueError, match="cells"):
        Table(("a", "b"), (("only one",),))


def test_invalid_verdict_raises() -> None:
    with pytest.raises(ValueError, match="Verdict"):
        Verdict("ok")


def test_figure_width_out_of_range_raises(png_file: Path) -> None:
    with pytest.raises(ValueError, match="width_percent"):
        Figure(png_file, width_percent=0)


def test_invalid_callout_kind_raises() -> None:
    with pytest.raises(ValueError, match="Callout kind"):
        Callout("danger", "x")


def test_collapsed_callout_without_title_raises() -> None:
    with pytest.raises(ValueError, match="title"):
        Callout("tip", "x", collapsed=True)


def test_invalid_anchor_raises() -> None:
    with pytest.raises(ValueError, match="Anchor"):
        Section("S", anchor='x" onclick="y')


def test_invalid_note_kind_raises() -> None:
    with pytest.raises(ValueError, match="Note kind"):
        Note("a", "b", "tip")


def test_summary_row_outside_table_raises() -> None:
    with pytest.raises(ValueError, match="Summary row"):
        Table(("c",), (("x",),), summary_rows=(1,))


def test_empty_tabs_raises() -> None:
    with pytest.raises(ValueError, match="panel"):
        Tabs(())


def test_the_module_has_no_empty_type_checking_block() -> None:
    import savier.report.blocks as blocks

    source = Path(blocks.__file__).read_text(encoding="utf-8")
    assert "if TYPE_CHECKING:\n    pass" not in source
