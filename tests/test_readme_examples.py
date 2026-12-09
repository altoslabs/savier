"""The code examples in README.md and the package docstring call the real API."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import textwrap
import typing
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import pytest

import savier

README = Path(__file__).resolve().parents[1] / "README.md"


def _readme_blocks() -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", README.read_text(encoding="utf-8"), re.M | re.S)


def _docstring_blocks() -> list[str]:
    doc = savier.__doc__ or ""
    return [textwrap.dedent(m) for m in re.findall(r"::\n\n((?:(?: {4}.*)?\n)+)", doc)]


EXAMPLES = [pytest.param(b, id=f"README-{i}") for i, b in enumerate(_readme_blocks())] + [
    pytest.param(b, id=f"savier-docstring-{i}") for i, b in enumerate(_docstring_blocks())
]


def _imported_savier_functions(source: str) -> list[tuple[ModuleType, str]]:
    """``(namespace, name)`` for every savier function the example can call.

    An imported function counts in its module. An imported subpackage counts
    with each function in its ``__all__``.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "savier":
            assert node.module is not None
            module = importlib.import_module(node.module)
            for alias in node.names:
                obj = getattr(module, alias.name)
                if inspect.isfunction(obj):
                    found.append((module, alias.name))
                elif inspect.ismodule(obj):
                    found += [(obj, n) for n in obj.__all__ if inspect.isfunction(getattr(obj, n))]
    return found


def _recorder(name: str, real: Callable[..., Any], calls: list[str]) -> Callable[..., Any]:
    """Bind the call to *real*'s signature and record it; return a stand-in result.

    The result is an autospec instance of the declared return class (None for ``-> None``),
    so an example that reads an attribute of the result reads one that the class has.
    """
    signature = inspect.signature(real)
    returns = typing.get_type_hints(real)["return"]

    def record(*args: Any, **kwargs: Any) -> Any:
        signature.bind(*args, **kwargs)
        calls.append(name)
        return None if returns is type(None) else mock.create_autospec(returns, instance=True)

    return record


def test_the_readme_has_examples() -> None:
    assert len(_readme_blocks()) >= 1
    assert len(_docstring_blocks()) >= 1


@pytest.mark.parametrize("source", EXAMPLES)
def test_example_calls_bind_to_the_real_signatures(
    source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    targets = _imported_savier_functions(source)
    assert targets, "the example imports no savier function"
    calls: list[str] = []
    for namespace, name in targets:
        label = f"{namespace.__name__}.{name}"
        monkeypatch.setattr(namespace, name, _recorder(label, getattr(namespace, name), calls))

    exec(compile(source, "<example>", "exec"), {"__name__": "__example__"})

    assert sorted(set(calls)) == sorted({f"{ns.__name__}.{name}" for ns, name in targets})
