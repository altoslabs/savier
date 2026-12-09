"""Image SNR: Otsu foreground over background per ROI window."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from savier.verdicts import at_least

#: The smallest background standard deviation and foreground / background ratio
#: of the dB formula.
SNR_EPS = 1e-12

# Image SNR — lightweight path (ROI DataFrame columns)
# Top quartile of tissue ROIs = signal; bottom quartile = background;
# SNR_dB = 20 * log10(mean_fg / std_bg)


def image_snr_verdict(snr_db: float, cuts: dict[str, Any]) -> str:
    """PASS at ``snr_db >= cuts["warn"]``, WARN at ``snr_db >= cuts["fail"]``, else FAIL."""
    return at_least(snr_db, float(cuts["warn"]), float(cuts["fail"]))


def compute_image_snr_from_roi_df(
    df_grid_roi: pd.DataFrame,
    *,
    snr_thresholds: dict[str, Any],
) -> dict[str, Any]:
    """
    Slide-level image SNR (dB) from the tile DAPI intensities (``dapi_intensity``) of
    the tissue tiles; same value conceptually applies to all tissue ROIs (lightweight path).
    """
    intensity_col = "dapi_intensity"

    df = df_grid_roi.copy()
    tissue = df[df["overlaps_tissue"]].copy()

    if len(tissue) < 8:
        return {
            "status": "skipped",
            "reason": "too_few_tissue_rois",
            "n": int(len(tissue)),
        }

    vals = tissue[intensity_col].astype(np.float64).to_numpy()
    q25, q75 = np.percentile(vals, [25, 75])
    bg = vals[vals <= q25]
    fg = vals[vals >= q75]
    if len(bg) < 2 or len(fg) < 2:
        return {"status": "skipped", "reason": "empty_quartile_split"}

    mean_fg = float(np.mean(fg))
    std_bg = float(np.std(bg, ddof=1)) if len(bg) > 1 else float(np.std(bg))
    if std_bg < SNR_EPS:
        return {"status": "skipped", "reason": "zero_background_std"}

    ratio = mean_fg / std_bg
    snr_db = 20.0 * math.log10(max(ratio, SNR_EPS))
    verdict = image_snr_verdict(snr_db, snr_thresholds["image_snr_db"])

    return {
        "status": "ok",
        "method": "roi_df_quartiles",
        "intensity_col": intensity_col,
        "snr_db": snr_db,
        "mean_foreground": mean_fg,
        "std_background": std_bg,
        "n_tissue_rois": int(len(tissue)),
        "verdict": verdict,
    }


def roi_snr_db_batch(tiles: Any, xp: Any = np) -> Any:
    """SNR in dB of each window in a stack of equal-size ROI windows.

    The SNR of a window is its Otsu foreground mean over its background standard
    deviation (``ddof=1``), in dB. ``tiles`` is ``(K, h, w)`` or ``(K, N)``; the
    result is a ``(K,)`` float64 array, one value per window, from one batched
    reduction with no Python loop over the windows. With ``xp=cupy`` it runs on
    the GPU.

    The threshold is that of ``skimage.filters.threshold_otsu``: 256 bins over the
    span of each window, with the bin assignment of ``numpy.histogram``.

    A window gives NaN when it has fewer than 4 pixels, is constant, has fewer
    than 2 foreground or background pixels, or has a background standard deviation
    below ``SNR_EPS``. Use :func:`roi_snr_db_windows` for windows of different
    shapes.

    Raises:
        ValueError: If a pixel is not finite.
    """
    nbins = 256
    flat = xp.asarray(tiles).reshape(xp.asarray(tiles).shape[0], -1).astype(xp.float64)
    K, N = flat.shape[0], flat.shape[1]
    out = xp.full(K, xp.nan, dtype=xp.float64)
    if not bool(xp.isfinite(flat).all()):
        raise ValueError("An ROI window for the Otsu SNR has a pixel that is not finite")
    if N < 4:
        return out

    mn = flat.min(axis=1)
    mx = flat.max(axis=1)
    ok = mx > mn  # constant windows -> NaN
    if not bool(ok.any()):
        return out
    sub = flat[ok]
    mn_s = mn[ok]
    step = (mx[ok] - mn_s) / nbins

    # numpy's uniform-bin assignment for np.histogram(row, nbins, (min, max)),
    # including its float corrections against the arithmetic edge mn + idx*step.
    idx = ((sub - mn_s[:, None]) / step[:, None]).astype(xp.intp)
    idx = xp.where(idx == nbins, nbins - 1, idx)
    idx = xp.clip(idx, 0, nbins - 1)
    left = mn_s[:, None] + idx * step[:, None]
    idx = xp.where(sub < left, idx - 1, idx)
    idx = xp.clip(idx, 0, nbins - 1)
    right = mn_s[:, None] + (idx + 1) * step[:, None]
    idx = xp.where((sub >= right) & (idx != nbins - 1), idx + 1, idx)
    idx = xp.clip(idx, 0, nbins - 1)

    Ks = sub.shape[0]
    flat_idx = (idx + xp.arange(Ks)[:, None] * nbins).reshape(-1)
    counts = xp.bincount(flat_idx, minlength=Ks * nbins).reshape(Ks, nbins).astype(xp.float64)
    centers = mn_s[:, None] + (xp.arange(nbins) + 0.5) * step[:, None]

    # skimage.filters.threshold_otsu's histogram math, per row.
    with np.errstate(invalid="ignore", divide="ignore"):
        w1 = xp.cumsum(counts, axis=1)
        w2 = xp.cumsum(counts[:, ::-1], axis=1)[:, ::-1]
        cb = counts * centers
        mean1 = xp.cumsum(cb, axis=1) / w1
        mean2 = (xp.cumsum(cb[:, ::-1], axis=1) / w2[:, ::-1])[:, ::-1]
    var12 = w1[:, :-1] * w2[:, 1:] * (mean1[:, :-1] - mean2[:, 1:]) ** 2
    thr = centers[xp.arange(Ks), xp.argmax(var12, axis=1)]

    fg = sub >= thr[:, None]
    nfg = fg.sum(axis=1)
    nbg = N - nfg
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_fg = xp.where(fg, sub, 0.0).sum(axis=1) / nfg
        mean_bg = xp.where(~fg, sub, 0.0).sum(axis=1) / nbg
        ss_bg = xp.where(~fg, (sub - mean_bg[:, None]) ** 2, 0.0).sum(axis=1)
        std_bg = xp.sqrt(ss_bg / (nbg - 1))
        ratio = xp.maximum(mean_fg / std_bg, SNR_EPS)
    good = (nfg >= 2) & (nbg >= 2) & (std_bg >= SNR_EPS)
    db = xp.full(Ks, xp.nan, dtype=xp.float64)
    db = xp.where(good, 20.0 * xp.log10(ratio), db)
    out[ok] = db
    return out


#: Windows per batch of :func:`roi_snr_db_windows`. Bounds the ``(K, N)`` and
#: ``(K, 256)`` float64 temporaries of :func:`roi_snr_db_batch`.
OTSU_ROI_CHUNK = 8_192


def roi_snr_db_windows(
    image: Any,
    y0: NDArray[np.integer],
    y1: NDArray[np.integer],
    x0: NDArray[np.integer],
    x1: NDArray[np.integer],
    xp: Any = np,
) -> NDArray[np.float64]:
    """Otsu SNR in dB of each window ``image[y0[i]:y1[i], x0[i]:x1[i]]``.

    The windows can have different shapes: a window clipped at the image edge is
    smaller than an interior one. The windows of one shape go through
    :func:`roi_snr_db_batch` in chunks of :data:`OTSU_ROI_CHUNK`. ``image`` is a
    2-D array of ``xp`` (``numpy`` or ``cupy``). The result is a host float64 array,
    one value per window.

    Raises:
        ValueError: If a pixel of a window is not finite.
    """
    heights = np.asarray(y1) - np.asarray(y0)
    widths = np.asarray(x1) - np.asarray(x0)
    out = np.full(heights.size, np.nan, dtype=np.float64)
    for height, width in np.unique(np.stack([heights, widths], axis=1), axis=0):
        group = np.flatnonzero((heights == height) & (widths == width))
        for start in range(0, group.size, OTSU_ROI_CHUNK):
            sel = group[start : start + OTSU_ROI_CHUNK]
            stack = xp.stack([image[y0[p] : y1[p], x0[p] : x1[p]] for p in sel])
            db = roi_snr_db_batch(stack, xp=xp)
            out[sel] = db if xp is np else xp.asnumpy(db)
    return out


#: The focus map the image SNR reads: the per-pixel DAPI mean.
MEAN_MAP_KEY = "dapi_mean_map"


def compute_image_snr_from_pixel_maps(
    focus_maps: dict[str, Any] | None,
    df_grid_roi: pd.DataFrame,
    *,
    snr_thresholds: dict[str, Any],
    precomputed_db: Any | None = None,
) -> dict[str, Any]:
    """
    Per-ROI SNR_dB from pixel tiles: Otsu foreground vs background std (accurate path).
    Uses ``dapi_mean_map`` slices [y1:y2, x1:x2] per ROI row.

    ``precomputed_db`` supplies one dB value per ROI when the caller already
    reduced them during a tiled pass, in which case no pixel map is needed.

    Raises:
        ValueError: If ``precomputed_db`` does not hold one value per row of
            ``df_grid_roi``.
    """
    if precomputed_db is None:
        arr = focus_maps.get(MEAN_MAP_KEY) if focus_maps else None
        if arr is None:
            return {"status": "skipped", "reason": f"missing focus_maps[{MEAN_MAP_KEY!r}]"}

        img = np.asarray(arr)
        h, w = img.shape[:2]

    required = {"x1", "x2", "y1", "y2"}
    if not required.issubset(df_grid_roi.columns):
        return {"status": "skipped", "reason": f"df_grid_roi needs columns {required}"}

    df = df_grid_roi.copy()

    x1a = df["x1"].to_numpy(dtype=np.int64)
    x2a = df["x2"].to_numpy(dtype=np.int64)
    y1a = df["y1"].to_numpy(dtype=np.int64)
    y2a = df["y2"].to_numpy(dtype=np.int64)

    # Per-tile dB array aligned with df rows (NaN for skipped tiles).
    per_tile_db: NDArray[np.float64] = np.full(len(df), np.nan, dtype=np.float64)
    if precomputed_db is not None:
        supplied = np.asarray(precomputed_db, dtype=np.float64)
        if supplied.shape != (len(df_grid_roi),):
            raise ValueError(
                f"precomputed_db has shape {supplied.shape}; the tile table has "
                f"{len(df_grid_roi)} rows"
            )
        per_tile_db = supplied[: len(df)].copy()
    else:
        # Each ROI window is clipped to the image.
        y_start, x_start = np.maximum(0, y1a), np.maximum(0, x1a)
        y_stop, x_stop = np.minimum(h, y2a), np.minimum(w, x2a)
        valid = (y_stop > y_start) & (x_stop > x_start)
        per_tile_db[valid] = roi_snr_db_windows(
            img, y_start[valid], y_stop[valid], x_start[valid], x_stop[valid]
        )
    dbs = [float(v) for v in per_tile_db[~np.isnan(per_tile_db)]]

    # Write per-tile values back to the caller's df_grid_roi, in place.
    df_grid_roi.loc[df.index, "snr_image_otsu_db"] = per_tile_db

    if not dbs:
        return {"status": "skipped", "reason": "no_valid_roi_tiles"}

    # Aggregate over TISSUE tiles only.
    #
    # per_tile_db above stays unfiltered: it is written back to
    # df_grid_roi["snr_image_otsu_db"]. Only the median and the verdict are
    # tissue-scoped.
    _is_tissue = df["overlaps_tissue"].to_numpy(dtype=bool)
    _agg = per_tile_db[_is_tissue & ~np.isnan(per_tile_db)]
    if _agg.size == 0:
        # Tiles produced values but none of them are tissue. aggregate_snr_verdict
        # lists a part without a verdict under components_not_computed.
        return {
            "status": "skipped",
            "reason": "no_valid_tissue_roi_tiles",
            "n_rois_all_tiles": len(dbs),
        }

    med_db = float(np.median(_agg))
    return {
        "status": "ok",
        "method": "per_roi_otsu",
        "map_key": MEAN_MAP_KEY,
        "scope": "tissue_tiles",
        "n_rois_computed": int(_agg.size),
        "n_rois_all_tiles": len(dbs),
        "snr_db_median": med_db,
        "snr_db_mean": float(np.mean(_agg)),
        "snr_db_p25": float(np.percentile(_agg, 25)),
        "snr_db_p75": float(np.percentile(_agg, 75)),
        "verdict": image_snr_verdict(med_db, snr_thresholds["image_snr_db"]),
    }
