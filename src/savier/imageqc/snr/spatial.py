"""Spatial autocorrelation of the negative-control probes."""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import pandas as pd

from savier.exceptions import SavierError
from savier.verdicts import FAIL, NOT_COMPUTED, PASS, WARN, at_most, worst

# Spatial clustering of neg_pct — quadrant spread + Moran (optional)


#: A Moran's I whose permutation p-value is at least this is not significant, so it passes.
MORAN_P_SIM_PASS = 0.05
#: Most tiles Moran's I is computed on; a larger grid is subsampled.
MORAN_MAX_ROIS = 25_000
#: Permutations of esda's significance test.
MORAN_PERMUTATIONS = 99
#: Seed of the tile subsample and of esda's permutations.
MORAN_SEED = 42
#: The install extra that provides Moran's I.
MORAN_EXTRA = "spatial-stats"
#: The modules of that extra that Moran's I imports.
MORAN_MODULES = ("esda.moran", "libpysal.weights")


def require_moran() -> None:
    """Check that Moran's I can run, before the analysis starts.

    Raises:
        SavierError: A module of the spatial-stats extra is not installed; the message
            names the extra and its install command.
    """
    for module in MORAN_MODULES:
        try:
            importlib.import_module(module)
        except ImportError as exc:
            raise SavierError(
                f"Moran's I (--snr-with-moran) needs the {MORAN_EXTRA} extra "
                f"({exc.name} is not installed): pip install 'savier[{MORAN_EXTRA}]'"
            ) from exc


def quadrant_verdict(spread: float, cuts: dict[str, Any]) -> str:
    """WARN above ``quadrant_spread_warn``, FAIL above ``quadrant_spread_fail``, else PASS."""
    return at_most(spread, float(cuts["quadrant_spread_warn"]), float(cuts["quadrant_spread_fail"]))


def moran_verdict(moran_i: float, p_sim: float, cuts: dict[str, Any]) -> str:
    """WARN above ``moran_warn``, FAIL above ``moran_fail``; PASS when not significant.

    A NaN ``moran_i`` (a constant ``neg_pct`` field) is NOT_COMPUTED. A ``p_sim`` of at
    least :data:`MORAN_P_SIM_PASS` passes whatever the value; a NaN ``p_sim`` leaves the
    value's verdict.
    """
    if math.isnan(moran_i):
        return NOT_COMPUTED
    if not math.isnan(p_sim) and p_sim >= MORAN_P_SIM_PASS:
        return PASS
    return at_most(moran_i, float(cuts["moran_warn"]), float(cuts["moran_fail"]))


def compute_neg_spatial_autocorrelation(
    df_grid_roi: pd.DataFrame,
    *,
    include_moran: bool = False,
    snr_thresholds: dict[str, Any],
) -> dict[str, Any]:
    """
    Quadrant variance proxy on neg_pct, plus Moran's I with 4-neighbour weights
    when ``include_moran`` is True.

    When ``len(df) > MORAN_MAX_ROIS``, a fixed-seed random subsample is used **only**
    for the Moran branch. Quadrant summary still uses all finite-``neg_pct`` ROIs.

    If ``include_moran`` is False, the Moran branch is not run (quadrant summary
    only). If True, esda and libpysal (the ``spatial-stats`` extra) must be installed.
    """
    if "neg_pct" not in df_grid_roi.columns:
        return {"status": "skipped", "reason": "neg_pct not computed"}

    df = df_grid_roi[np.isfinite(df_grid_roi["neg_pct"])].copy()
    if len(df) < 8:
        return {"status": "skipped", "reason": "too_few_rois"}

    cx = (df["x1"].astype(np.float64) + df["x2"].astype(np.float64)) / 2.0
    cy = (df["y1"].astype(np.float64) + df["y2"].astype(np.float64)) / 2.0
    z = df["neg_pct"].astype(np.float64).values

    # Quadrant proxy
    mx, my = float(np.median(cx)), float(np.median(cy))
    # The spread compares the means of the quadrants that have tiles; an empty quadrant
    # has no mean. With fewer than 2 such quadrants the quadrant part is NOT_COMPUTED.
    quad = np.full(4, np.nan, dtype=np.float64)
    nq = np.zeros(4, dtype=np.int64)
    for k, mask in enumerate(
        [
            (cx < mx) & (cy < my),
            (cx >= mx) & (cy < my),
            (cx < mx) & (cy >= my),
            (cx >= mx) & (cy >= my),
        ]
    ):
        nq[k] = int(np.sum(mask))
        if nq[k] > 0:
            quad[k] = float(np.mean(z[mask]))
    filled = nq > 0
    _ns = snr_thresholds["neg_spatial"]
    spread: float | None
    if int(filled.sum()) >= 2:
        spread = float((np.max(quad[filled]) - np.min(quad[filled])) / (np.mean(z) + 1e-9))
        q_verdict = quadrant_verdict(spread, _ns)
    else:
        spread = None
        q_verdict = NOT_COMPUTED

    out: dict[str, Any] = {
        "status": "ok",
        "method_primary": "quadrant_spread",
        "quadrant_neg_pct_means": [None if math.isnan(m) else m for m in quad.tolist()],
        "quadrant_counts": nq.tolist(),
        "quadrant_spread_index": spread,
        "quadrant_verdict": q_verdict,
    }

    # Optional Moran (subsampled when n is large — see docstring)
    if include_moran:
        from esda.moran import Moran
        from libpysal.weights import W
        from scipy.spatial import cKDTree

        n_all = len(df)
        if n_all > MORAN_MAX_ROIS:
            rng = np.random.default_rng(MORAN_SEED)
            pick = rng.choice(n_all, size=MORAN_MAX_ROIS, replace=False)
            cx_m = cx.iloc[pick].to_numpy(dtype=np.float64)
            cy_m = cy.iloc[pick].to_numpy(dtype=np.float64)
            z_m = z[pick]
            out["moran_subsample"] = {
                "n_used": int(MORAN_MAX_ROIS),
                "n_available": int(n_all),
                "seed": int(MORAN_SEED),
            }
        else:
            cx_m = cx.to_numpy(dtype=np.float64)
            cy_m = cy.to_numpy(dtype=np.float64)
            z_m = z

        xy = np.column_stack([cx_m, cy_m])
        # kNN weights, k=4 neighbours
        tree = cKDTree(xy)
        _d, idx = tree.query(xy, k=min(5, len(xy)))
        assert isinstance(idx, np.ndarray)
        neighbors = {i: [int(j) for j in idx[i][1:]] for i in range(len(xy))}

        w = W(neighbors, silence_warnings=True)
        # esda's Moran draws its permutations from numpy's *legacy* global
        # RNG (np.random.permutation).
        #
        # Seed the legacy stream for the call and restore the caller's state
        # afterwards.
        _np_state = np.random.get_state()
        np.random.seed(MORAN_SEED)
        try:
            mi = Moran(z_m, w, permutations=int(MORAN_PERMUTATIONS))
        finally:
            np.random.set_state(_np_state)
        moran_i = float(mi.I)
        p_sim = float(mi.p_sim) if mi.p_sim is not None else float("nan")
        m_verdict = moran_verdict(moran_i, p_sim, _ns)
        out["method_secondary"] = "moran_knn4"
        out["moran_i"] = moran_i
        out["moran_p_sim"] = p_sim
        out["moran_verdict"] = m_verdict
    else:
        out["moran_note"] = "skipped (Moran disabled; quadrant summary only)"

    # Combined: the worse of the quadrant and the Moran verdicts that have a value. With
    # neither, the part has no verdict, and the SNR aggregate lists it as not computed.
    graded = [v for v in (q_verdict, out.get("moran_verdict")) if v in (PASS, WARN, FAIL)]
    if not graded:
        out["reason"] = "fewer than 2 quadrants have tiles, and no Moran's I value"
        return out
    out["verdict"] = worst(graded)

    if out["verdict"] in (WARN, FAIL):
        out["report_note"] = (
            "Elevated spatial clustering of negative-control probes can reflect "
            "genuine biological heterogeneity (e.g. necrosis, adipose tissue, or "
            "varying cell density) rather than a technical artefact. Consider "
            "reviewing the spatial distribution map before concluding a quality issue."
        )
    return out
