"""The ``gpu`` marker skips a test on a host with too few CUDA devices."""

from __future__ import annotations

from typing import cast

import pytest

from savier.imageqc import backend
from tests import conftest


class _Item:
    """The part of a pytest item that the hook reads."""

    def __init__(self, marker: pytest.Mark | None) -> None:
        self._marker = marker

    def get_closest_marker(self, name: str) -> pytest.Mark | None:
        return self._marker if name == "gpu" else None


@pytest.mark.parametrize(
    ("marker", "found"),
    [(pytest.mark.gpu.mark, []), (pytest.mark.gpu(devices=2).mark, [0])],
)
def test_a_gpu_test_skips_with_too_few_devices(
    monkeypatch: pytest.MonkeyPatch, marker: pytest.Mark, found: list[int]
) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: found)
    with pytest.raises(pytest.skip.Exception, match=f"found {len(found)}"):
        conftest.pytest_runtest_setup(cast(pytest.Item, _Item(marker)))


@pytest.mark.parametrize(
    ("marker", "found"),
    [(pytest.mark.gpu.mark, [0]), (pytest.mark.gpu(devices=2).mark, [0, 1]), (None, [])],
)
def test_a_test_runs_with_enough_devices_or_without_the_marker(
    monkeypatch: pytest.MonkeyPatch, marker: pytest.Mark | None, found: list[int]
) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: found)
    conftest.pytest_runtest_setup(cast(pytest.Item, _Item(marker)))
