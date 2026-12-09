"""A DeprecationWarning at a savier call site fails the test.

The rule is ``filterwarnings`` in ``pyproject.toml``. A library that deprecates an
API attributes the warning to its caller, so the module of the warning is the
savier module that made the call. The pandas 3 ``Pandas4Warning`` is a
DeprecationWarning. A FutureWarning stays a warning (scanpy's ``read_10x_h5``).
"""

from __future__ import annotations

import warnings

import pytest


def _warn(category: type[Warning], module: str) -> list[type[Warning]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn_explicit("deprecated", category, "file.py", 1, module=module)
    return [w.category for w in caught]


def test_a_deprecation_at_a_savier_call_site_is_an_error() -> None:
    with pytest.raises(DeprecationWarning):
        _warn(DeprecationWarning, "savier.imageqc.cells")


def test_a_deprecation_at_another_call_site_is_only_a_warning() -> None:
    assert _warn(DeprecationWarning, "otherlib") == [DeprecationWarning]


def test_a_future_warning_at_a_savier_call_site_is_only_a_warning() -> None:
    assert _warn(FutureWarning, "savier.moleculeqc.cell_io") == [FutureWarning]
