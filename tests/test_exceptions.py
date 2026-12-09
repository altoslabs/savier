"""Tests of savier.exceptions."""

from __future__ import annotations

import pytest

from savier import exceptions


@pytest.mark.parametrize("name", [n for n in exceptions.__all__ if n != "SavierError"])
def test_every_savier_error_has_the_one_base_class(name: str) -> None:
    error = getattr(exceptions, name)
    assert issubclass(error, exceptions.SavierError)
    assert issubclass(exceptions.SavierError, Exception)


def test_a_caller_can_catch_every_savier_error_with_the_base_class() -> None:
    with pytest.raises(exceptions.SavierError, match="bundle"):
        raise exceptions.BundleError("bundle is malformed")
