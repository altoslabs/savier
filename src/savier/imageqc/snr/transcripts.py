"""ROI transcript SNR from streamed transcript counts."""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import NDArray

from savier.bundle import require_parquet_columns
from savier.cpus import usable_cpus
from savier.feature_names import excluded_mask_for_column, neg_mask_for_column
from savier.layout import SNR_ROI_TX_TABLE
from savier.verdicts import at_least, at_most, worst
from savier.writing import atomic_path

if TYPE_CHECKING:
    from concurrent.futures import Future

    import pyarrow as pa

logger = logging.getLogger(__name__)


#: Transcript rows per batch for the per-ROI SNR reduction.
ROI_TX_BATCH_ROWS = 2_000_000


class RoiLattice:
    """The ``roi_id`` of each cell of the tile lattice, for point-to-tile lookup.

    :meth:`build` returns None when two tiles fall in the same lattice cell.
    """

    __slots__ = ("_grid", "_stride_x", "_stride_y", "_max_ix", "_max_iy")

    def __init__(
        self, grid: NDArray[np.int32], stride_x: int, stride_y: int, max_ix: int, max_iy: int
    ) -> None:
        self._grid = grid
        self._stride_x = stride_x
        self._stride_y = stride_y
        self._max_ix = max_ix
        self._max_iy = max_iy

    @classmethod
    def build(cls, df_grid_roi: pd.DataFrame, stride_x: int, stride_y: int) -> RoiLattice | None:
        x1 = df_grid_roi["x1"].to_numpy(dtype=np.int64)
        y1 = df_grid_roi["y1"].to_numpy(dtype=np.int64)
        rids = df_grid_roi["roi_id"].to_numpy(dtype=np.int32)
        ix = x1 // stride_x
        iy = y1 // stride_y
        max_ix, max_iy = int(ix.max()) + 1, int(iy.max()) + 1
        flat_idx = iy.astype(np.int64) * max_ix + ix.astype(np.int64)
        if len(np.unique(flat_idx)) != len(flat_idx):
            return None
        grid = np.full(max_iy * max_ix, -1, dtype=np.int32)
        grid[flat_idx] = rids
        return cls(grid.reshape(max_iy, max_ix), stride_x, stride_y, max_ix, max_iy)

    def assign(self, x_px: np.ndarray, y_px: np.ndarray) -> np.ndarray:
        """roi_id per point. Out-of-lattice coordinates clip to the edge ROI."""
        xi = (x_px.astype(np.int64, copy=False) // self._stride_x).clip(0, self._max_ix - 1)
        yi = (y_px.astype(np.int64, copy=False) // self._stride_y).clip(0, self._max_iy - 1)
        return self._grid[yi, xi]


def accumulate_roi_tx_counts(
    lattice: RoiLattice,
    row_ix: pd.Series,
    x_px: np.ndarray,
    y_px: np.ndarray,
    is_neg: np.ndarray,
    counters: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    roi_id_is_arange: bool = False,
    is_excluded: np.ndarray | None = None,
) -> None:
    """Fold one batch of transcripts into the per-ROI counters.

    Two count-preserving shortcuts:

    * When ``roi_id_is_arange`` (``roi_id == arange(n_rois)``), the
      ``roi_id -> row index`` map is the identity: a valid id maps to
      itself and an out-of-grid ``-1`` stays ``-1``. The pandas ``reindex`` is then a
      no-op, so ``j`` is ``assign`` directly.
    * ``real = total - neg``. Every *counted* transcript is exactly one of neg / real.

    ``is_excluded`` marks features that are neither (decoding failures, see
    ``savier.feature_names.EXCLUDED_PREFIXES``). They are removed from ``ok`` before
    any counting, so they leave ``total``, ``neg`` and ``real`` alike.
    """
    assign = np.asarray(lattice.assign(x_px, y_px), dtype=np.int64)
    j = assign if roi_id_is_arange else row_ix.reindex(assign, fill_value=-1).to_numpy()
    ok = (j >= 0) & (assign >= 0)
    if is_excluded is not None:
        ok &= ~is_excluded
    real_c, neg_c, total_c = counters
    n = real_c.shape[0]
    total_b = np.bincount(j[ok], minlength=n)
    neg_b = np.bincount(j[ok & is_neg], minlength=n)
    total_c += total_b
    neg_c += neg_b
    real_c += total_b - neg_b


def stream_roi_tx_counts(
    df_grid_roi: pd.DataFrame,
    row_ix: pd.Series,
    path: Path,
    pixel_size_um: float,
    stride_xy: tuple[int, int],
    *,
    neg_prefixes: tuple[str, ...],
    roi_id_is_arange: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int]:
    """Per-ROI real/neg/total transcript counts, read in batches, folded in parallel.

    The outputs are three per-ROI int64 arrays.

    Batches are decoded and folded on a thread pool sized to ``usable_cpus()``.
    Each worker thread owns a private ``(real, neg, total)`` counter triple and folds
    every batch it draws into it via ``accumulate_roi_tx_counts``; the per-thread
    partials are summed on the main thread once the pool drains. In-flight batches
    are capped at the worker count.
    """
    n_rois = len(df_grid_roi)
    ps = float(pixel_size_um)
    if ps <= 0:
        raise ValueError("pixel_size_um must be positive")

    lattice = RoiLattice.build(df_grid_roi, int(stride_xy[0]), int(stride_xy[1]))
    if lattice is None:
        raise ValueError(
            f"the tile table is not a lattice of stride {stride_xy}: two tiles share a cell"
        )

    columns = ["feature_name", "x_location", "y_location"]
    require_parquet_columns(path, columns)
    handle = pq.ParquetFile(str(path))
    max_workers = usable_cpus()
    logger.info(
        "SNR ROI transcript counts: streaming %s rows in %s-row batches across %d threads",
        f"{handle.metadata.num_rows:,}",
        f"{ROI_TX_BATCH_ROWS:,}",
        max_workers,
    )

    # One counter triple per worker thread. Registered under a lock the first time a
    # thread runs, so the main thread can sum them after the pool drains.
    tls = threading.local()
    partials: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    partials_lock = threading.Lock()

    def _fold_one(batch: pa.RecordBatch) -> int:
        thread_counters = getattr(tls, "counters", None)
        if thread_counters is None:
            thread_counters = (
                np.zeros(n_rois, dtype=np.int64),
                np.zeros(n_rois, dtype=np.int64),
                np.zeros(n_rois, dtype=np.int64),
            )
            tls.counters = thread_counters
            with partials_lock:
                partials.append(thread_counters)
        frame = batch.to_pandas()
        accumulate_roi_tx_counts(
            lattice,
            row_ix,
            frame["x_location"].to_numpy(dtype=np.float64) / ps,
            frame["y_location"].to_numpy(dtype=np.float64) / ps,
            neg_mask_for_column(frame["feature_name"], neg_prefixes),
            thread_counters,
            roi_id_is_arange=roi_id_is_arange,
            is_excluded=excluded_mask_for_column(frame["feature_name"]),
        )
        return len(frame)

    n_used = 0
    n_batches = 0
    batch_iter = handle.iter_batches(batch_size=ROI_TX_BATCH_ROWS, columns=columns)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        # Cap outstanding futures at the worker count so at most ~max_workers batches
        # are resident at once.
        inflight: deque[Future[int]] = deque()
        for batch in batch_iter:
            inflight.append(pool.submit(_fold_one, batch))
            del batch
            if len(inflight) >= max_workers:
                n_used += inflight.popleft().result()
                n_batches += 1
        while inflight:
            n_used += inflight.popleft().result()
            n_batches += 1

    real_c = np.zeros(n_rois, dtype=np.int64)
    neg_c = np.zeros(n_rois, dtype=np.int64)
    total_c = np.zeros(n_rois, dtype=np.int64)
    for p_real, p_neg, p_total in partials:
        real_c += p_real
        neg_c += p_neg
        total_c += p_total
    logger.info(
        "SNR ROI transcript counts: %s rows in %d batches across %d threads",
        f"{n_used:,}",
        n_batches,
        len(partials),
    )
    return (real_c, neg_c, total_c), n_used


def roi_tx_verdict(med_ratio: float, med_neg_pct: float, cuts: dict[str, Any]) -> str:
    """WARN or FAIL when the median ratio is below ``ratio_warn`` or ``ratio_fail``, or the
    median negative-control share is above ``neg_pct_warn`` or ``neg_pct_fail``; else PASS."""
    return worst(
        [
            at_least(med_ratio, float(cuts["ratio_warn"]), float(cuts["ratio_fail"])),
            at_most(med_neg_pct, float(cuts["neg_pct_warn"]), float(cuts["neg_pct_fail"])),
        ]
    )


def compute_roi_snr(
    df_grid_roi: pd.DataFrame,
    *,
    transcripts_path: Path,
    pixel_size_um: float,
    roi_grid_stride: tuple[int, int],
    snr_thresholds: dict[str, Any],
    neg_prefixes: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Per-ROI real vs neg transcript counts, ratio, neg_pct; **mutates** *df_grid_roi* in place
    (caller should pass a copy if the original must stay unchanged).

    Reads *transcripts_path* (Parquet) in batches and never holds it whole; the
    micrometre coordinates are divided by *pixel_size_um*.

    ``roi_grid_stride`` must match the tile grid of ``calculate_roi_focusscore``,
    ``(roi_size, roi_size)``.
    """
    df = df_grid_roi
    if "roi_id" not in df.columns:
        df = df.copy()
        df["roi_id"] = np.arange(len(df), dtype=np.int32)

    n_rois = len(df)
    row_ix = pd.Series(np.arange(n_rois, dtype=np.int32), index=df["roi_id"].values)

    # With roi_id == arange(n_rois), row_ix is the identity and the per-batch
    # reindex can be skipped.
    roi_ids = df["roi_id"].to_numpy()
    roi_id_is_arange = bool(
        roi_ids.dtype.kind in ("i", "u")
        and np.array_equal(roi_ids, np.arange(n_rois, dtype=roi_ids.dtype))
    )

    counters, n_used = stream_roi_tx_counts(
        df,
        row_ix,
        Path(transcripts_path),
        pixel_size_um,
        roi_grid_stride,
        neg_prefixes=neg_prefixes,
        roi_id_is_arange=roi_id_is_arange,
    )

    real_c, neg_c, total_c = counters

    df["snr_real_tx"] = real_c
    df["snr_neg_tx"] = neg_c
    df["snr_total_tx"] = total_c
    df["neg_pct"] = np.divide(
        neg_c.astype(np.float64),
        total_c.astype(np.float64),
        out=np.full(n_rois, np.nan, dtype=np.float64),
        where=total_c > 0,
    )

    ratio = np.divide(
        real_c.astype(np.float64),
        neg_c.astype(np.float64),
        out=np.full(n_rois, np.nan, dtype=np.float64),
        where=neg_c > 0,
    )
    df["roi_tx_snr_ratio"] = ratio
    df["roi_tx_snr_log"] = np.log10(np.maximum(ratio, 1e-12))

    med_ratio = float(np.nanmedian(ratio[total_c > 0]))
    med_neg_pct = float(np.nanmedian(df.loc[total_c > 0, "neg_pct"]))
    # A bundle with no negative-control probes leaves every ratio NaN, so
    # med_ratio is NaN.
    _ratio_undefined = not math.isfinite(med_ratio)
    if _ratio_undefined:
        summary = {
            "status": "skipped",
            "method": "roi_tx_target_vs_neg",
            "reason": "no_negative_control_transcripts",
            "n_transcripts_used": int(n_used),
            "n_rois_with_tx": int(np.sum(total_c > 0)),
            "median_neg_pct": med_neg_pct if math.isfinite(med_neg_pct) else None,
        }
        return df, summary

    verdict = roi_tx_verdict(med_ratio, med_neg_pct, snr_thresholds["roi_tx"])

    summary = {
        "status": "ok",
        "method": "roi_tx_target_vs_neg",
        "n_transcripts_used": int(n_used),
        "n_rois_with_tx": int(np.sum(total_c > 0)),
        "median_roi_tx_snr_ratio": med_ratio,
        "median_neg_pct": med_neg_pct,
        "verdict": verdict,
    }
    return df, summary


def save_snr_roi_tx_table(df: pd.DataFrame, outdir: Path) -> Path:
    """
    Persist the grid with ``compute_roi_snr`` columns (``snr_real_tx``, ``snr_neg_tx``,
    ``snr_total_tx``, ``neg_pct``, ``roi_tx_snr_ratio``, …).

    Writes ``SNR_roi_tx.parquet`` and returns its path.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path_pq = outdir / SNR_ROI_TX_TABLE
    with atomic_path(path_pq) as temporary:
        df.to_parquet(temporary, index=False)
    logger.info("Wrote %s", path_pq)
    return path_pq
