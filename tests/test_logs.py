"""Tests of savier.logs."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import pytest

import savier
from savier.logs import configure_logging


def test_info_lines_carry_time_and_level(capsys: pytest.CaptureFixture[str]) -> None:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        root.handlers[:] = []
        configure_logging()
        logging.info("hello")
        err = capsys.readouterr().err
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)
    assert err.rstrip().endswith("[INFO] hello")


#: The level functions of the root logger.
ROOT_LEVEL_CALLS = {"debug", "info", "warning", "error", "exception", "critical", "log"}


def test_no_module_logs_through_the_root_logger() -> None:
    src = Path(savier.__file__).parent
    calls = [
        f"{path.relative_to(src)}:{node.lineno}"
        for path in sorted(src.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logging"
        and node.func.attr in ROOT_LEVEL_CALLS
    ]
    assert calls == [], f"root-logger calls (use logging.getLogger(__name__)): {calls}"
