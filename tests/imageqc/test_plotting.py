"""Tests of savier.imageqc.plotting."""

from __future__ import annotations

import functools
import gc
import multiprocessing.connection
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from savier.imageqc import plotting


class TestFigureWorkerLimit:
    """The forked figure fan-out must be capped."""

    def test_capped_at_max(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(plotting, "usable_cpus", lambda: 96)
        assert plotting.figure_worker_limit(50) <= plotting.FIGURE_WORKERS_MAX

    def test_always_at_least_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(plotting, "usable_cpus", lambda: 1)
        assert plotting.figure_worker_limit(5) >= 1


def _touch(*, path: Path) -> None:
    path.write_text("done")


class TestRunFigurePool:
    def test_runs_partial_tasks(self, tmp_path: Path) -> None:
        out = tmp_path / "out.txt"
        plotting.run_figure_pool([functools.partial(_touch, path=out)], phase="test")
        assert out.read_text() == "done"

    def test_a_failed_task_raises_after_the_others_finish(self, tmp_path: Path) -> None:
        out = tmp_path / "out.txt"

        tasks = [functools.partial(_fail), functools.partial(_touch, path=out)]
        with pytest.raises(RuntimeError, match=r"_fail \(exit 1\)"):
            plotting.run_figure_pool(tasks, phase="test")
        assert out.read_text() == "done"


def _fail() -> None:
    raise ValueError("boom")


@pytest.mark.parametrize(
    ("height", "width", "panel_height"),
    [(300, 100, 18.0), (100, 400, 3.0), (5, 0, 6.0)],
    ids=["tall", "flat-floored", "no-width"],
)
def test_a_slide_panel_follows_the_aspect_ratio(
    height: float, width: float, panel_height: float
) -> None:
    assert plotting.slide_panel_height(height, width) == panel_height


def test_subsample_idx_zero_keeps_every_point() -> None:
    assert len(plotting.subsample_idx(np.ones(20_000, dtype=bool), 0)) == 20_000


def test_subsample_idx_caps_at_max_points() -> None:
    assert len(plotting.subsample_idx(np.ones(20_000, dtype=bool), 500)) == 500


def _value(*, value: object) -> object:
    return value


def test_the_pool_returns_the_task_values_in_task_order() -> None:
    tasks = [functools.partial(_value, value=v) for v in ("a", ["b", "c"], None, 4)]
    assert plotting.run_figure_pool(tasks, phase="test") == ["a", ["b", "c"], None, 4]


def _dies_mid_send() -> None:
    """Write the start of a 100-byte message to the result pipe, then end the process."""
    conn = next(
        o
        for o in gc.get_objects()
        if isinstance(o, multiprocessing.connection.Connection) and o.writable and not o.closed
    )
    os.write(conn.fileno(), struct.pack("!i", 100) + b"x" * 10)
    os._exit(9)


def _exits_without_a_value() -> None:
    sys.exit(0)


def test_a_child_killed_while_sending_raises_after_the_others_finish(tmp_path: Path) -> None:
    out = tmp_path / "out.txt"
    tasks = [functools.partial(_dies_mid_send), functools.partial(_touch, path=out)]
    with pytest.raises(RuntimeError, match=r"_dies_mid_send \(exit 9, value truncated\)"):
        plotting.run_figure_pool(tasks, phase="test")
    assert out.read_text() == "done"


def test_a_child_that_exits_without_a_value_raises() -> None:
    with pytest.raises(RuntimeError, match=r"_exits_without_a_value \(no value\)"):
        plotting.run_figure_pool([functools.partial(_exits_without_a_value)], phase="test")


def test_failures_are_named_in_task_order() -> None:
    tasks = [functools.partial(_exits_without_a_value), functools.partial(_fail)] * 2
    with pytest.raises(RuntimeError) as err:
        plotting.run_figure_pool(tasks, phase="test")
    assert str(err.value).endswith(
        "_exits_without_a_value (no value), _fail (exit 1), "
        "_exits_without_a_value (no value), _fail (exit 1)"
    )
