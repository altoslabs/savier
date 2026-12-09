"""Figure helpers and the forked figure process pool."""

from __future__ import annotations

import logging
import multiprocessing
import multiprocessing.connection
import time
import traceback
import warnings
from collections.abc import Callable, Iterable
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING, Any, cast

import matplotlib
import numpy as np
from numpy.typing import ArrayLike, NDArray

from savier.cpus import usable_cpus
from savier.memory import GIB, cgroup_memory, cgroup_memory_limit

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.contour import QuadContourSet
    from matplotlib.image import AxesImage

logger = logging.getLogger(__name__)


matplotlib.use("Agg")

# Fixed per-channel colorbar caps for the intensity spatial heatmaps. Tiles above
# a cap saturate to the extend="max" triangle.
INTENSITY_DISPLAY_CAP = {"dapi": 4000, "boundary": 4000, "intrna": 2000}


#: Pseudocount of the transcript SNR ratio that the figures show: (real + 1) / (neg + 1)
#: has a value for a tile without negative-probe transcripts.
SHOWN_RATIO_PSEUDOCOUNT = 1
#: Column name of that ratio in the figure-source tables.
SHOWN_RATIO_COLUMN = "tx_snr_ratio_pseudocount"


def shown_tx_snr_ratio(df: pd.DataFrame) -> pd.Series:
    """The per-tile transcript SNR ratio that the figures show: ``(real + 1) / (neg + 1)``.

    It has a value for every tile; ``roi_tx_snr_ratio`` (real / neg) is NaN for neg = 0.
    """
    return (df["snr_real_tx"].astype(np.float64) + SHOWN_RATIO_PSEUDOCOUNT) / (
        df["snr_neg_tx"].astype(np.float64) + SHOWN_RATIO_PSEUDOCOUNT
    )


def plotted_blur_class(df: pd.DataFrame) -> tuple[str, str]:
    """Column and name of the tile blur class that the focus figures draw.

    The 2D GMM class when it is there, else the 1D class. ``classify_tile_blur`` always
    writes the 1D class (GMM, or the percentile rule when the GMM cannot be fitted); the
    2D class is missing when the 2D GMM cannot be fitted.
    """
    if "is_blurred_gmm_2d" in df.columns:
        return "is_blurred_gmm_2d", "2D GMM"
    return "is_blurred_gmm", "1D GMM"


def _task_name(fn: Callable[[], Any]) -> str:
    """Name of a figure task: its function, or the function a ``functools.partial`` wraps."""
    return getattr(fn, "func", fn).__name__


def _run_figure_task(fn: Callable[[], Any], conn: Connection[Any, Any]) -> None:
    """Run one figure task in a child; send its return value back, or log its traceback."""
    try:
        conn.send(fn())
    except Exception:
        logger.error(f"Figure task {_task_name(fn)} failed:\n{traceback.format_exc()}")
        raise
    finally:
        conn.close()


#: Longest-axis pixel budget for arrays sent to imshow/contour/label2rgb.
_FIG_DISPLAY_MAX_PX = 2000


def _thumb(arr: ArrayLike) -> NDArray[Any]:
    """Downsample a 2-D array to <= ``_FIG_DISPLAY_MAX_PX`` on its long axis, for DISPLAY only.

    Float arrays are area-averaged (block mean, NaN-safe). Integer/bool arrays
    (labels, masks) are block-MAX reduced: a block stays non-zero if any pixel in it
    is. No-op on already-small / non-2-D input. Never use for exported data -- only
    at the draw call. Pair with ``extent`` of the *original* shape (see
    ``imshow_thumb``) so axes are unchanged.
    """
    a = np.asarray(arr)
    if a.ndim != 2:
        return a
    # Ceiling division.
    step = max(1, -(-max(a.shape) // _FIG_DISPLAY_MAX_PX))
    if step == 1:
        return a
    if np.issubdtype(a.dtype, np.floating):
        return bin_nanmean(a, step)
    ny, nx = (a.shape[0] // step) * step, (a.shape[1] // step) * step
    return a[:ny, :nx].reshape(ny // step, step, nx // step, step).max(axis=(1, 3))


#: Target number of display bins along the long axis for the binned focus and
#: classification heatmaps.
FOCUS_HEATMAP_BINS_LONG = 180


def bin_nanmean(arr: ArrayLike, step: int) -> NDArray[np.floating[Any]]:
    """Block-reduce a 2-D float array by ``step``x``step``, averaging over the finite
    (non-NaN) pixels of each block. Blocks with no finite pixel return NaN.

    NaN encodes "no tissue here" for the caller: pre-set non-tissue pixels to NaN and
    this returns the per-bin mean over tissue only. The all-NaN ``RuntimeWarning`` is
    suppressed.
    """
    a = np.asarray(arr)
    ny = (a.shape[0] // step) * step
    nx = (a.shape[1] // step) * step
    blocks = a[:ny, :nx].reshape(ny // step, step, nx // step, step)
    with warnings.catch_warnings():  # all-NaN blocks give NaN
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))


def imshow_thumb(
    ax: Axes,
    arr: ArrayLike,
    *,
    rgb: Callable[[NDArray[Any]], NDArray[Any]] | None = None,
    **kwargs: Any,
) -> AxesImage:
    """``ax.imshow`` of ``arr`` downsampled but with the extent/axes of the FULL
    ``arr``. ``rgb`` is an optional callable (e.g. ``label2rgb``) applied to the
    downsampled array."""
    a = np.asarray(arr)
    disp = _thumb(a)
    if rgb is not None:
        disp = rgb(disp)
    if a.ndim == 2:
        kwargs.setdefault("extent", (-0.5, a.shape[1] - 0.5, a.shape[0] - 0.5, -0.5))
    return ax.imshow(disp, **kwargs)


def contour_thumb(ax: Axes, mask: ArrayLike, **kwargs: Any) -> QuadContourSet:
    """``ax.contour`` of a boolean/label ``mask`` downsampled to display resolution,
    with X/Y mapped to the FULL-res pixel coordinate space so the boundary overlays an
    ``imshow_thumb`` panel exactly."""
    a = np.asarray(mask)
    m = _thumb(a)
    ny, nx = m.shape
    h, w = a.shape
    xs = np.linspace(0, w - 1, nx)
    ys = np.linspace(0, h - 1, ny)
    return ax.contour(xs, ys, m, **kwargs)


#: Points per axis of the grid on which kde_density_grid evaluates the KDE.
KDE_GRID_SIZE = 128


def kde_density_grid(
    kde: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    xs: ArrayLike,
    ys: ArrayLike,
) -> NDArray[np.float64]:
    """Evaluate a fitted ``gaussian_kde`` at every ``(xs, ys)`` via a coarse grid +
    bilinear interpolation. Keeps ALL points -- no outlier dropped."""
    from scipy.interpolate import RegularGridInterpolator

    xs = np.asarray(xs)
    ys = np.asarray(ys)
    gx = np.linspace(float(xs.min()), float(xs.max()), KDE_GRID_SIZE)
    gy = np.linspace(float(ys.min()), float(ys.max()), KDE_GRID_SIZE)
    grid_x, grid_y = np.meshgrid(gx, gy)
    gz = kde(np.vstack([grid_x.ravel(), grid_y.ravel()])).reshape(KDE_GRID_SIZE, KDE_GRID_SIZE)
    interp = RegularGridInterpolator((gy, gx), gz, bounds_error=False, fill_value=None)
    return interp(np.column_stack([ys, xs]))


#: Upper bound on concurrent forked figure workers.
FIGURE_WORKERS_MAX = 8

#: Peak extra RAM, in GB, of one figure child on top of the shared copy-on-write planes.
_FIGURE_PER_WORKER_GB = 2.0


def figure_worker_limit(n_tasks: int) -> int:
    """Concurrent figure-rendering processes to allow for ``n_tasks`` figures.

    Gated on BOTH the usable CPUs and the cgroup memory limit. The
    width is::

        min(n_tasks, usable_cpus, floor(available_gb / per_figure_gb), FIGURE_WORKERS_MAX)

    where ``available_gb`` is the cgroup memory limit minus the working set
    (``usage - inactive_file``; see ``cgroup_memory``).
    When the memory files cannot be read, falls back to the CPU-and-cap width and
    logs that memory gating was skipped.
    """
    if n_tasks <= 0:
        return 1

    cpu = usable_cpus()
    width = min(n_tasks, cpu, FIGURE_WORKERS_MAX)

    limit = cgroup_memory_limit()
    mem = cgroup_memory()
    if limit is not None and mem is not None:
        working_set, _page_cache = mem
        available_gb = max(0.0, limit - working_set) / GIB
        mem_width = max(1, int(available_gb // _FIGURE_PER_WORKER_GB))
        width = max(1, min(width, mem_width))
        logger.info(
            f"[FIGPOOL] width={width} (tasks={n_tasks}, cpus={cpu}, "
            f"mem_avail={available_gb:.1f}GB / {_FIGURE_PER_WORKER_GB:.0f}GB "
            f"-> {mem_width}, cap={FIGURE_WORKERS_MAX})"
        )
    else:
        width = max(1, width)
        logger.info(
            f"[FIGPOOL] width={width} (tasks={n_tasks}, cpus={cpu}, "
            f"cap={FIGURE_WORKERS_MAX}, memory gate skipped: cgroup mem unreadable)"
        )
    return width


def run_figure_pool(tasks: Iterable[Callable[[], Any]], *, phase: str = "") -> list[Any]:
    """Render independent figure tasks concurrently in forked child processes.

    Rolling pool: keeps up to ``width`` children alive at once and starts the
    next task the instant a slot frees (submit + as-completed semantics).

    A raw fork ``Process`` never pickles its target, so children inherit the planes
    copy-on-write.

    Returns the return values of the tasks, in task order; each comes back from its
    child through a pipe. A task that raises logs its traceback in the child
    (``_run_figure_task``). After every task has finished, a non-zero exit of any
    child raises.

    Raises:
        RuntimeError: a task exited non-zero, sent a truncated value, or exited 0
            without sending one. Raised after every task has finished; the message
            names each failed task, in task order, with its reasons.
    """
    tasks = list(tasks)
    if not tasks:
        return []

    width = figure_worker_limit(len(tasks))
    mp_ctx = multiprocessing.get_context("fork")
    logger.info(f"[FIGPOOL] {phase or 'figures'}: dispatching {len(tasks)} task(s)")

    pending = list(reversed(list(enumerate(tasks))))  # pop() from the end keeps task order
    names = [_task_name(fn) for fn in tasks]
    # sentinel fd -> (process, start, task index, receiving end of its pipe)
    running: dict[int, tuple[BaseProcess, float, int, Connection[Any, Any]]] = {}
    # receiving end -> task index, until it is read
    receiving: dict[Connection[Any, Any], int] = {}
    results: list[Any] = [None] * len(tasks)
    received: set[int] = set()
    failures: dict[int, list[str]] = {}  # task index -> reasons

    def _launch() -> None:
        index, fn = pending.pop()
        recv_end, send_end = mp_ctx.Pipe(duplex=False)
        p = mp_ctx.Process(target=_run_figure_task, args=(fn, send_end))
        p.start()
        send_end.close()
        running[p.sentinel] = (p, time.perf_counter(), index, recv_end)
        receiving[recv_end] = index

    def _receive(conn: Connection[Any, Any]) -> None:
        index = receiving.pop(conn)
        try:
            results[index] = conn.recv()
        except EOFError:  # nothing sent: the exit-code check below records why
            return
        except OSError:  # the child ended in the middle of its value
            failures.setdefault(index, []).append("value truncated")
            return
        received.add(index)

    while pending and len(running) < width:
        _launch()

    while running:
        # Block until a child sends its value or exits; no busy-wait. A process
        # sentinel is a file descriptor that becomes ready when the process ends.
        # Reading the pipe as soon as it is ready keeps a child from blocking on a
        # full pipe while the parent waits for it to exit.
        for ready in multiprocessing.connection.wait([*running, *receiving]):
            if ready in receiving:
                _receive(ready)
                continue
            if ready not in running:  # a pipe read already, with its process, in this batch
                continue
            p, started, index, recv_end = running.pop(ready)
            p.join()
            if recv_end in receiving:
                _receive(recv_end)
            recv_end.close()
            logger.info(
                f"  [TIMING] figure {names[index]} ({phase or 'figures'}): "
                f"{time.perf_counter() - started:.1f}s"
            )
            if p.exitcode != 0:
                failures.setdefault(index, []).insert(0, f"exit {p.exitcode}")
            elif index not in received and index not in failures:
                failures[index] = ["no value"]
            if pending:
                _launch()

    if failures:
        detail = ", ".join(
            f"{names[index]} ({', '.join(failures[index])})" for index in sorted(failures)
        )
        raise RuntimeError(f"{phase or 'figures'}: figure task(s) failed: {detail}")
    return results


#: Seed of every random subsample a figure draws.
FIGURE_SEED = 42


def subsample_idx(mask: ArrayLike, max_points: int) -> NDArray[np.intp]:
    """Return indices where *mask* is True, randomly subsampled to *max_points*; 0 keeps all."""
    idx = np.where(np.asarray(mask))[0]
    if max_points <= 0 or len(idx) <= max_points:
        return idx
    rng = np.random.default_rng(FIGURE_SEED)
    return rng.choice(idx, size=max_points, replace=False)


#: Width, in inches, of one panel of a slide figure.
SLIDE_PANEL_WIDTH = 6


def slide_panel_height(height: float, width: float) -> float:
    """Height, in inches, of a panel SLIDE_PANEL_WIDTH wide with the aspect *height* / *width*.

    The height is at least half the width. A *width* of 0 gives a square panel.
    """
    aspect = height / width if width > 0 else 1.0
    return max(SLIDE_PANEL_WIDTH * 0.5, SLIDE_PANEL_WIDTH * aspect)


#: Most points the density estimate of a scatter is fitted on.
KDE_MAX_POINTS = 8000

#: Fewest points a 2-D density estimate can be fitted on.
KDE_MIN_POINTS = 3


def density_scatter(
    ax: Axes,
    x_vals: NDArray[np.float64],
    y_vals: NDArray[np.float64],
    max_points: int,
    *,
    name: str,
) -> None:
    """Scatter of *x_vals* against *y_vals*, coloured by a 2-D KDE fitted in log10 space.

    The KDE is fitted on at most :data:`KDE_MAX_POINTS` points; at most *max_points*
    points are drawn (0 draws all), densest last. With fewer than
    :data:`KDE_MIN_POINTS` points, or a constant axis, no KDE can be fitted: a warning
    names the figure *name*, and the points are drawn in one colour.
    """
    from scipy.stats import gaussian_kde

    x_kde = np.log10(np.clip(x_vals, 1e-9, None))
    y_kde = np.log10(np.clip(y_vals, 1e-9, None))
    n_pts = len(x_kde)
    pidx = subsample_idx(np.ones(n_pts, dtype=bool), max_points)
    if n_pts < KDE_MIN_POINTS or np.ptp(x_kde) == 0 or np.ptp(y_kde) == 0:
        logger.warning(
            f"{name}: {n_pts} point(s) or a constant axis: no density estimate, "
            "the points are drawn in one colour"
        )
        ax.scatter(x_vals[pidx], y_vals[pidx], s=8, alpha=0.6, rasterized=True)
        return
    sidx = subsample_idx(np.ones(n_pts, dtype=bool), KDE_MAX_POINTS)
    kde = gaussian_kde(np.vstack([x_kde[sidx], y_kde[sidx]]))
    kde_f64 = cast("Callable[[NDArray[np.float64]], NDArray[np.float64]]", kde)
    zc = kde_density_grid(kde_f64, x_kde[pidx], y_kde[pidx])
    order = zc.argsort(kind="stable")  # high-density points last (on top)
    scatter = ax.scatter(
        x_vals[pidx][order],
        y_vals[pidx][order],
        c=zc[order],
        s=8,
        cmap="viridis",
        alpha=0.6,
        rasterized=True,
    )
    figure = ax.figure
    if figure is None:
        raise ValueError("density_scatter draws a colour bar, so its axes must be in a figure")
    figure.colorbar(scatter, ax=ax, label="Cell density (relative)")
