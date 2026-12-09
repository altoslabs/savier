"""Tests for figures read from an analysis output directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from savier.exceptions import SavierError
from savier.report import Figure, Text
from savier.report.figures import output_figure


def test_a_drawn_png_becomes_a_figure_with_the_relative_alt(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "a.png").write_bytes(b"\x89PNG")
    assert output_figure(tmp_path, "figures/a.png", drawn={"figures/a.png"}) == Figure(
        tmp_path / "figures" / "a.png", width_percent=88, alt="figures/a.png"
    )


def test_a_png_the_run_did_not_draw_becomes_a_line_of_text(tmp_path: Path) -> None:
    assert output_figure(tmp_path, "figures/a.png", drawn=frozenset()) == Text(
        "*Figure not drawn in this run:* `figures/a.png`"
    )


def test_a_drawn_png_that_is_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(SavierError, match="manifest lists this figure, but the file is missing"):
        output_figure(tmp_path, "figures/a.png", drawn={"figures/a.png"})
