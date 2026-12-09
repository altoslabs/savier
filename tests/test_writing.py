"""Tests of savier.writing."""

from __future__ import annotations

import ast
import os
import stat
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import savier
from savier.writing import atomic_path, write_text


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _open_mode(tmp_path: Path) -> int:
    """The mode a plain open() gives a new file here."""
    plain = tmp_path / "plain.txt"
    plain.write_text("x")
    return _mode(plain)


def test_the_file_appears_complete_with_the_mode_of_open(tmp_path: Path) -> None:
    target = tmp_path / "out.csv"
    with atomic_path(target) as temporary:
        temporary.write_text("a,b\n1,2\n")
        assert not target.exists(), "the file appears only when the writer is done"
    assert (target.read_text(), _mode(target)) == ("a,b\n1,2\n", _open_mode(tmp_path))


def test_the_temporary_file_is_next_to_the_target_with_its_suffix(tmp_path: Path) -> None:
    with atomic_path(tmp_path / "figure.png") as temporary:
        assert (temporary.parent, temporary.suffix) == (tmp_path, ".png")
        temporary.write_bytes(b"x")


def test_an_error_leaves_the_old_file_and_no_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    target.write_text("old")
    with pytest.raises(RuntimeError, match="writer failed"), atomic_path(target) as temporary:
        temporary.write_text("half")
        raise RuntimeError("writer failed")
    assert (target.read_text(), sorted(p.name for p in tmp_path.iterdir())) == (
        "old",
        ["out.json"],
    )


def test_a_successful_write_replaces_the_old_file(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old")
    with atomic_path(target) as temporary:
        temporary.write_text("new")
    assert (target.read_text(), os.listdir(tmp_path)) == ("new", ["out.txt"])


def test_matplotlib_writes_the_format_of_the_target_suffix(tmp_path: Path) -> None:
    fig = plt.figure()
    try:
        with atomic_path(tmp_path / "plot.pdf") as temporary:
            fig.savefig(temporary)
    finally:
        plt.close(fig)
    assert (tmp_path / "plot.pdf").read_bytes().startswith(b"%PDF")


#: Calls that write a file, and the position of the path they write (None: the receiver).
_WRITERS = {
    "to_csv": 0,
    "to_parquet": 0,
    "savefig": 0,
    "imwrite": 0,
    "write_text": None,
    "write_bytes": None,
    "copyfile": 1,
    "copy": 1,
    "copy2": 1,
}

#: The shutil functions among the writers.
_SHUTIL_COPIES = {"copyfile", "copy", "copy2"}


def _atomic_names(tree: ast.AST) -> set[str]:
    """The names that ``with atomic_path(...) as name`` binds in *tree*."""
    return {
        item.optional_vars.id
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        for item in node.items
        if isinstance(item.context_expr, ast.Call)
        and isinstance(item.context_expr.func, ast.Name)
        and item.context_expr.func.id == "atomic_path"
        and isinstance(item.optional_vars, ast.Name)
    }


def _target(call: ast.Call, position: int | None) -> ast.expr | None:
    if position is None:
        assert isinstance(call.func, ast.Attribute)
        target: ast.expr | None = call.func.value
    else:
        target = call.args[position] if len(call.args) > position else None
    # str(temporary) for a writer that takes a str
    if isinstance(target, ast.Call) and isinstance(target.func, ast.Name) and target.args:
        target = target.args[0] if target.func.id == "str" else target
    return target


def _direct_writes(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    atomic = _atomic_names(tree)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            mode = node.args[1] if len(node.args) > 1 else None
            if isinstance(mode, ast.Constant) and set(str(mode.value)) & set("wax"):
                found.append(f"{path.name}:{node.lineno} open(..., {mode.value!r})")
            continue
        if isinstance(func, ast.Attribute) and func.attr in _WRITERS:
            module = func.value.id if isinstance(func.value, ast.Name) else None
            if func.attr in _SHUTIL_COPIES and module != "shutil":
                continue  # DataFrame.copy() and the like copy no file
            target = _target(node, _WRITERS[func.attr])
            if not (isinstance(target, ast.Name) and target.id in atomic):
                found.append(f"{path.name}:{node.lineno} {func.attr}")
    return found


def test_every_output_file_is_written_through_atomic_path() -> None:
    src = Path(savier.__file__).parent
    found = [hit for path in sorted(src.rglob("*.py")) for hit in _direct_writes(path)]
    assert found == [], f"writes that bypass savier.writing.atomic_path: {found}"


@pytest.mark.parametrize("umask", [0o022, 0o027, 0o077])
def test_the_mode_follows_the_umask_of_the_write(tmp_path: Path, umask: int) -> None:
    old = os.umask(umask)
    try:
        write_text(tmp_path / "out.txt", "x")
    finally:
        os.umask(old)
    assert _mode(tmp_path / "out.txt") == 0o666 & ~umask
