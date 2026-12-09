"""Process and cgroup memory accounting for the ``[MEM]`` log lines."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


GIB = float(1024**3)

# High-water marks across the run, reported in the final summary.
MEM_PEAK: dict[str, float] = {"working_set": 0.0, "rss": 0.0}

# (usage file, stat file, inactive_file key, active_file key) for cgroup v2 then
# v1.
CGROUP_SOURCES = (
    (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory.stat",
        "inactive_file",
        "active_file",
    ),
    (
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "/sys/fs/cgroup/memory/memory.stat",
        "total_inactive_file",
        "total_active_file",
    ),
)

#: Kernel-maintained high-water usage for the whole cgroup, v2 then v1. Continuous
#: and over every process. It includes page cache.
CGROUP_PEAK_PATHS = (
    "/sys/fs/cgroup/memory.peak",
    "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
)


def read_cgroup_peak() -> float | None:
    """Peak cgroup usage in bytes, or None where the counter is absent."""
    for path in CGROUP_PEAK_PATHS:
        try:
            with open(path) as fh:
                return float(fh.read().strip())
        except (OSError, ValueError):
            continue
    return None


def cgroup_memory() -> tuple[float, float] | None:
    """``(working_set_bytes, page_cache_bytes)`` for this cgroup, or None.

    The working set is ``usage - inactive_file``; the usage counter also counts
    reclaimable page cache.
    """
    for usage_path, stat_path, inactive_key, active_key in CGROUP_SOURCES:
        try:
            with open(usage_path) as fh:
                usage = float(fh.read().strip())
            inactive_file = 0.0
            active_file = 0.0
            with open(stat_path) as fh:
                for line in fh:
                    key, _, value = line.partition(" ")
                    if key == inactive_key:
                        inactive_file = float(value)
                    elif key == active_key:
                        active_file = float(value)
        except (OSError, ValueError):
            continue
        return max(usage - inactive_file, 0.0), inactive_file + active_file
    return None


# Cgroup memory hard limit, v2 then v1. Paired with `cgroup_memory`'s working-set
# read to size the figure pool from available RAM.
_CGROUP_LIMIT_PATHS = (
    "/sys/fs/cgroup/memory.max",  # v2
    "/sys/fs/cgroup/memory/memory.limit_in_bytes",  # v1
)


def cgroup_memory_limit() -> float | None:
    """Cgroup memory hard limit in bytes, or None if unlimited/unreadable.

    v2 reports the literal string ``max`` when unlimited; v1 reports a sentinel
    close to ``2**63``, so an implausibly large limit is also treated as
    unlimited.
    """
    for path in _CGROUP_LIMIT_PATHS:
        try:
            with open(path) as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        if raw == "max":
            return None
        try:
            value = float(raw)
        except ValueError:
            continue
        if value >= float(1 << 60):
            return None
        return value
    return None


def tree_rss() -> float | None:
    """RSS of this process and all its descendants, in bytes.

    None when ``/proc`` cannot be listed or this process is not in it.
    """
    ppid_of: dict[int, int] = {}
    rss_of: dict[int, float] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/status") as fh:
                ppid = None
                rss = None
                for line in fh:
                    if line.startswith("PPid:"):
                        ppid = int(line.split()[1])
                    elif line.startswith("VmRSS:"):
                        rss = float(line.split()[1]) * 1024.0
                    if ppid is not None and rss is not None:
                        break
        except (OSError, ValueError, IndexError):
            continue  # exited between listdir and read, or not readable
        if ppid is None:
            continue
        ppid_of[pid] = ppid
        rss_of[pid] = rss or 0.0

    me = os.getpid()
    if me not in rss_of:
        return None
    # Walk parents to decide membership.
    total = 0.0
    for pid in rss_of:
        walker = pid
        for _ in range(64):  # bounded: never loop on a malformed parent chain
            if walker == me:
                total += rss_of[pid]
                break
            nxt = ppid_of.get(walker)
            if nxt is None or nxt == walker or nxt == 0:
                break
            walker = nxt
    return total


def process_rss() -> float | None:
    """Peak RSS of this process in bytes (VmHWM), excluding children."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) * 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def log_mem(stage: str) -> None:
    """Log the cgroup working set and the peak RSS at a stage; update the high-water marks."""
    parts = []
    tree = tree_rss()
    if tree is not None and tree > MEM_PEAK.get("tree_rss", 0.0):
        MEM_PEAK["tree_rss"] = tree
    cgroup = cgroup_memory()
    if cgroup is not None:
        working_set, page_cache = cgroup
        MEM_PEAK["working_set"] = max(MEM_PEAK["working_set"], working_set)
        parts.append(
            f"working_set={working_set / GIB:.1f}GB "
            f"(+{page_cache / GIB:.1f}GB reclaimable page cache)"
        )
    rss = process_rss()
    if rss is not None:
        MEM_PEAK["rss"] = max(MEM_PEAK["rss"], rss)
        parts.append(f"peak_rss={rss / GIB:.1f}GB")
    if parts:
        logger.info(f"  [MEM] {stage}: {' '.join(parts)}")


def log_mem_summary() -> None:
    """Final high-water summary."""
    tree = MEM_PEAK.get("tree_rss", 0.0)
    cgroup_peak = read_cgroup_peak()
    parts = [
        f"cgroup_peak={cgroup_peak / GIB:.1f}GB" if cgroup_peak is not None else "cgroup_peak=n/a",
        f"tree_rss={tree / GIB:.1f}GB",
        f"working_set={MEM_PEAK['working_set'] / GIB:.1f}GB",
        f"main_process_rss={MEM_PEAK['rss'] / GIB:.1f}GB",
    ]
    logger.info("[MEM] PEAK " + " ".join(parts))
    logger.info(
        "[MEM] The figures above attribute memory to stages; none is the peak RSS of "
        "the whole process tree: cgroup_peak includes page cache, tree_rss and "
        "working_set are sampled at stage boundaries, and main_process_rss excludes "
        "the forked figure workers."
    )
