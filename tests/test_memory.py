"""Tests of savier.memory."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import TextIO

import pytest

from savier import memory

requires_proc = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="reads /proc, which exists only on Linux",
)


class TestMemoryInstrumentation:
    """working_set must exclude reclaimable page cache."""

    def _write_cgroup(
        self, root: Path, usage: int, inactive: int, active: int, v2: bool = True
    ) -> tuple[str, str, str, str]:
        if v2:
            (root / "memory.current").write_text(f"{usage}\n")
            (root / "memory.stat").write_text(
                f"anon 1234\ninactive_file {inactive}\nactive_file {active}\n"
            )
            return (
                str(root / "memory.current"),
                str(root / "memory.stat"),
                "inactive_file",
                "active_file",
            )
        (root / "memory.usage_in_bytes").write_text(f"{usage}\n")
        (root / "memory.stat").write_text(
            f"total_inactive_file {inactive}\ntotal_active_file {active}\n"
        )
        return (
            str(root / "memory.usage_in_bytes"),
            str(root / "memory.stat"),
            "total_inactive_file",
            "total_active_file",
        )

    def test_subtracts_inactive_file_v2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = self._write_cgroup(tmp_path, usage=200, inactive=150, active=10)
        monkeypatch.setattr(memory, "CGROUP_SOURCES", (source,))
        result = memory.cgroup_memory()
        assert result is not None
        working_set, page_cache = result
        assert working_set == 50  # 200 usage - 150 reclaimable
        assert page_cache == 160

    def test_supports_cgroup_v1(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = self._write_cgroup(tmp_path, usage=500, inactive=400, active=25, v2=False)
        monkeypatch.setattr(memory, "CGROUP_SOURCES", (source,))
        result = memory.cgroup_memory()
        assert result is not None
        working_set, page_cache = result
        assert working_set == 100
        assert page_cache == 425

    def test_falls_through_to_second_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = ("/nonexistent/current", "/nonexistent/stat", "inactive_file", "a")
        source = self._write_cgroup(tmp_path, usage=90, inactive=40, active=0)
        monkeypatch.setattr(memory, "CGROUP_SOURCES", (missing, source))
        result = memory.cgroup_memory()
        assert result is not None
        assert result[0] == 50

    def test_returns_none_when_no_cgroup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            memory,
            "CGROUP_SOURCES",
            (("/nonexistent/a", "/nonexistent/b", "inactive_file", "active_file"),),
        )
        assert memory.cgroup_memory() is None

    def test_never_reports_negative_working_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = self._write_cgroup(tmp_path, usage=10, inactive=999, active=0)
        monkeypatch.setattr(memory, "CGROUP_SOURCES", (source,))
        result = memory.cgroup_memory()
        assert result is not None
        assert result[0] == 0.0

    @requires_proc
    def test_process_rss_is_positive(self) -> None:
        rss = memory.process_rss()
        assert rss is not None
        assert rss > 0

    def test_log_mem_tracks_high_water_mark(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(memory.MEM_PEAK, "working_set", 0.0)
        (tmp_path / "lo").mkdir(parents=True, exist_ok=True)
        low = self._write_cgroup(tmp_path / "lo", usage=0, inactive=0, active=0)
        (tmp_path / "hi").mkdir(parents=True, exist_ok=True)
        high = self._write_cgroup(tmp_path / "hi", usage=800, inactive=100, active=0)

        monkeypatch.setattr(memory, "CGROUP_SOURCES", (high,))
        memory.log_mem("peak stage")
        monkeypatch.setattr(memory, "CGROUP_SOURCES", (low,))
        memory.log_mem("later quiet stage")

        assert memory.MEM_PEAK["working_set"] == 700

    def test_log_mem_survives_missing_cgroup(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(memory, "CGROUP_SOURCES", ())
        with caplog.at_level(logging.INFO):
            memory.log_mem("no cgroup")
            memory.log_mem_summary()
        assert "[MEM] no cgroup: peak_rss=" in caplog.text
        assert "working_set=" not in caplog.text.split("[MEM] PEAK")[0]
        assert "[MEM] PEAK cgroup_peak=" in caplog.text


def _hold_200mb(_: int) -> float:
    """Worker for the tree-RSS test."""
    import numpy as np

    buf = np.ones(25_000_000, dtype=np.float64)
    time.sleep(3.0)
    return float(buf[0])


@requires_proc
class TestTreeRss:
    """`tree_rss` must count our child processes, and only our own."""

    def test_counts_child_processes(self) -> None:
        import multiprocessing as mp

        alone = memory.tree_rss()
        assert alone is not None and alone > 0

        # spawn: the children start from a fresh interpreter.
        ctx = mp.get_context("spawn")
        with_children = alone
        with ctx.Pool(3) as pool:
            pending = pool.map_async(_hold_200mb, range(3))
            deadline = time.monotonic() + 60.0
            while not pending.ready() and time.monotonic() < deadline:
                rss = memory.tree_rss()
                assert rss is not None
                with_children = max(with_children, rss)
                time.sleep(0.1)
            pending.get(timeout=60)

        assert with_children > alone + 300 * 1024**2, (
            f"{(with_children - alone) / 1024**3:.2f} GB delta for three ~200 MB "
            "children — child memory is not being counted"
        )

    def test_excludes_processes_outside_our_tree(self) -> None:
        everything = 0.0
        others = 0
        me = os.getpid()
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/status") as fh:
                    for line in fh:
                        if line.startswith("VmRSS:"):
                            everything += float(line.split()[1]) * 1024.0
                            if int(entry) != me:
                                others += 1
                            break
            except (OSError, ValueError, IndexError):
                continue
        if others == 0:
            pytest.skip("no other readable processes — nothing to exclude")
        ours = memory.tree_rss()
        assert ours is not None
        assert ours <= everything, "our tree cannot exceed all of /proc"
        assert ours < everything, (
            f"tree RSS {ours / 1024**3:.2f} GB equals the total over "
            f"{others} other processes — unrelated processes are being counted"
        )

    def test_returns_none_when_proc_is_unreadable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(memory.os, "listdir", lambda *_: (_ for _ in ()).throw(OSError()))
        assert memory.tree_rss() is None


class TestCgroupPeak:
    """`read_cgroup_peak` reads the kernel's continuous all-process high-water mark."""

    def test_reads_v2_then_v1(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        v2 = tmp_path / "memory.peak"
        v1 = tmp_path / "max_usage_in_bytes"
        v1.write_text("111\n")
        monkeypatch.setattr(memory, "CGROUP_PEAK_PATHS", (str(v2), str(v1)))
        assert memory.read_cgroup_peak() == 111.0
        v2.write_text("222\n")
        assert memory.read_cgroup_peak() == 222.0

    def test_none_when_absent(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            memory,
            "CGROUP_PEAK_PATHS",
            (str(tmp_path / "nope"), str(tmp_path / "also-nope")),
        )
        assert memory.read_cgroup_peak() is None

    def test_none_on_unparseable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bad = tmp_path / "memory.peak"
        bad.write_text("max\n")
        monkeypatch.setattr(memory, "CGROUP_PEAK_PATHS", (str(bad),))
        assert memory.read_cgroup_peak() is None

    def test_summary_reports_every_figure(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(memory, "read_cgroup_peak", lambda: 123 * 1024**3)
        monkeypatch.setitem(memory.MEM_PEAK, "tree_rss", 40 * 1024**3)
        monkeypatch.setitem(memory.MEM_PEAK, "working_set", 30 * 1024**3)
        monkeypatch.setitem(memory.MEM_PEAK, "rss", 50 * 1024**3)
        with caplog.at_level("INFO"):
            memory.log_mem_summary()
        text = caplog.text
        for token in (
            "cgroup_peak=123.0GB",
            "tree_rss=40.0GB",
            "working_set=30.0GB",
            "main_process_rss=50.0GB",
        ):
            assert token in text, token
        assert "none is the peak RSS of the whole process tree" in text


def test_tree_rss_counts_the_children_of_pid_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """With savier as PID 1, the processes with PPid 1 are its children."""
    status = {1: "PPid:\t0\nVmRSS:\t10 kB\n", 7: "PPid:\t1\nVmRSS:\t20 kB\n"}

    def fake_open(path: str, *args: object, **kwargs: object) -> TextIO:
        import io

        return io.StringIO(status[int(path.split("/")[2])])

    monkeypatch.setattr(memory.os, "listdir", lambda _path: [str(pid) for pid in status])
    monkeypatch.setattr(memory.os, "getpid", lambda: 1)
    monkeypatch.setattr(memory, "open", fake_open, raising=False)
    assert memory.tree_rss() == 30 * 1024.0
