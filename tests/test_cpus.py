"""Tests of savier.cpus."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from savier import cpus
from savier.imageqc import plotting

requires_affinity = pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity"), reason="needs os.sched_getaffinity"
)


class TestUsableCpus:
    @requires_affinity
    def test_counts_the_affinity_mask(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2})
        monkeypatch.setattr(cpus, "cgroup_cpu_quota", lambda: None)
        assert cpus.usable_cpus() == 3

    @requires_affinity
    @pytest.mark.parametrize(("quota", "expected"), [(2, 2), (8, 3)])
    def test_is_capped_by_the_cgroup_quota(
        self, monkeypatch: pytest.MonkeyPatch, quota: int, expected: int
    ) -> None:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2})
        monkeypatch.setattr(cpus, "cgroup_cpu_quota", lambda: quota)
        assert cpus.usable_cpus() == expected

    @requires_affinity
    def test_follows_a_real_affinity_change(self) -> None:
        code = (
            "import os; from savier.cpus import usable_cpus; "
            "os.sched_setaffinity(0, {min(os.sched_getaffinity(0))}); print(usable_cpus())"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "1"

    @requires_affinity
    def test_figure_pool_follows_the_affinity_mask(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
        assert plotting.figure_worker_limit(50) == 1


def test_pyarrow_pools_follow_the_usable_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa

    before = (pa.cpu_count(), pa.io_thread_count())
    monkeypatch.setattr(cpus, "usable_cpus", lambda: 3)
    try:
        cpus.size_thread_pools()
        assert (pa.cpu_count(), pa.io_thread_count()) == (3, 3)
    finally:
        pa.set_cpu_count(before[0])
        pa.set_io_thread_count(before[1])
