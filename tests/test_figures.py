"""Tests for savier.figures."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from savier import figures
from savier.figures import save_figure, save_png_and_pdf

SRC = Path(__file__).resolve().parents[1] / "src" / "savier"


def _savefig_calls(root: Path) -> list[str]:
    """``file:line`` of each ``.savefig(...)`` call under *root*, except in figures.py."""
    found = []
    for path in sorted(root.rglob("*.py")):
        if path == SRC / "figures.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "savefig"
            ):
                found.append(f"{path.relative_to(SRC)}:{node.lineno}")
    return found


def _figure() -> Figure:
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1, 2], [2, 0, 1], label="line")
    ax.set_title("title")
    ax.legend()
    return fig


class TestOneWriter:
    def test_no_savefig_outside_figures_py(self) -> None:
        offenders = _savefig_calls(SRC)
        assert offenders == [], f"use savier.figures.save_figure: {offenders}"


class TestSaveFigure:
    def test_pdf_saved_twice_gives_identical_bytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fig = _figure()
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
        save_figure(fig, tmp_path / "a.pdf", dpi=300, bbox_inches="tight")
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "86400")
        save_figure(fig, tmp_path / "b.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)
        assert (tmp_path / "a.pdf").read_bytes() == (tmp_path / "b.pdf").read_bytes()

    def test_pdf_has_no_date_entry(self, tmp_path: Path) -> None:
        fig = _figure()
        save_figure(fig, tmp_path / "a.pdf")
        plt.close(fig)
        data = (tmp_path / "a.pdf").read_bytes()
        assert b"/CreationDate" not in data and b"/ModDate" not in data

    def test_pdf_keeps_given_metadata(self, tmp_path: Path) -> None:
        fig = _figure()
        save_figure(fig, tmp_path / "a.pdf", metadata={"Title": "savier-test"})
        plt.close(fig)
        assert b"savier-test" in (tmp_path / "a.pdf").read_bytes()

    def test_format_argument_selects_pdf(self, tmp_path: Path) -> None:
        fig = _figure()
        save_figure(fig, tmp_path / "a.out", format="pdf")
        plt.close(fig)
        assert b"/CreationDate" not in (tmp_path / "a.out").read_bytes()

    def test_png_equals_savefig_with_the_same_arguments(self, tmp_path: Path) -> None:
        fig = _figure()
        save_figure(fig, tmp_path / "a.png", dpi=100, bbox_inches="tight")
        fig.savefig(tmp_path / "b.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()


class TestSavePngAndPdf:
    def test_writes_the_png_then_the_pdf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[Path, dict[str, Any]]] = []
        monkeypatch.setattr(
            figures, "save_figure", lambda fig, path, **kw: calls.append((path, kw))
        )
        save_png_and_pdf(cast(Figure, None), tmp_path / "a", dpi=200, tight_png=False, pdf=True)
        assert calls == [
            (tmp_path / "a.png", {"dpi": 200}),
            (tmp_path / "a.pdf", {"dpi": 200, "bbox_inches": "tight"}),
        ]

    def test_writes_only_the_png_without_pdf(self, tmp_path: Path) -> None:
        fig = _figure()
        save_png_and_pdf(fig, tmp_path / "pair", dpi=100, pdf=False)
        plt.close(fig)
        assert {p.name for p in tmp_path.iterdir()} == {"pair.png"}

    def test_the_pdf_has_no_date(self, tmp_path: Path) -> None:
        fig = _figure()
        save_png_and_pdf(fig, tmp_path / "pair", dpi=100, pdf=True)
        plt.close(fig)
        assert {p.name for p in tmp_path.iterdir()} == {"pair.pdf", "pair.png"}
        assert b"/CreationDate" not in (tmp_path / "pair.pdf").read_bytes()
