"""The two analyses do not import each other; the output names are defined in the core."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import savier

PACKAGE = Path(savier.__file__).resolve().parent


def _imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
            modules |= {f"{node.module}.{alias.name}" for alias in node.names}
    return modules


@pytest.mark.parametrize(
    ("analysis", "other"), [("imageqc", "moleculeqc"), ("moleculeqc", "imageqc")]
)
def test_an_analysis_does_not_import_the_other(analysis: str, other: str) -> None:
    found = sorted(
        f"{path.relative_to(PACKAGE)}: {module}"
        for path in (PACKAGE / analysis).rglob("*.py")
        for module in _imported_modules(path)
        if module == f"savier.{other}" or module.startswith(f"savier.{other}.")
    )
    assert found == []


def test_every_output_name_is_imported_from_the_core_layout() -> None:
    import savier.layout

    core = {name for name in savier.layout.__all__ if name.isupper()}
    found = []
    for root in (PACKAGE, PACKAGE.parents[1] / "tests"):
        for path in root.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module in (
                    "savier.imageqc.layout",
                    "savier.moleculeqc.layout",
                ):
                    found += [f"{path.name}: {a.name}" for a in node.names if a.name in core]
    assert found == []
