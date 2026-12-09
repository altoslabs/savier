"""CPU count available to this process."""

from __future__ import annotations

import os

import pyarrow as pa


def cgroup_cpu_quota() -> int | None:
    """Cores the cgroup CPU quota permits, or None if unlimited or unreadable."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            raw_quota, raw_period = fh.read().split()
    except (OSError, ValueError):
        return None
    if raw_quota == "max":
        return None
    try:
        return max(1, int(int(raw_quota) / int(raw_period)))
    except (ValueError, ZeroDivisionError):
        return None


def usable_cpus() -> int:
    """CPUs in this process's affinity mask, capped by the cgroup CPU quota."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    quota = cgroup_cpu_quota()
    return min(n, quota) if quota else n


def size_thread_pools() -> None:
    """Size pyarrow's CPU and I/O thread pools to :func:`usable_cpus`."""
    n = usable_cpus()
    pa.set_cpu_count(n)
    pa.set_io_thread_count(n)
