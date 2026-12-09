"""Slide SNR from the cell-feature matrix."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from savier.feature_names import build_feature_masks
from savier.stats import ratio_percent
from savier.thresholds import spatialqm_metric
from savier.verdicts import at_least

# Slide-level matrix SNR (h5): the pooled-mean log ratio and the SpatialQM per-gene SNR


def load_expression_matrix_h5(
    path: Path,
) -> tuple[Any, list[str], list[str], dict[str, Any]]:
    """
    Load 10x-style Xenium h5 sparse matrix [features x cells].

    10x / Xenium may store **CSR** (``len(indptr) == n_features + 1``) or **CSC**
    (``len(indptr) == n_cells + 1``). Returns ``(mat, names, ftype, meta)``: the
    features x cells **scipy.sparse.csr_matrix** (not densified), the feature names,
    the feature types and a dict with the path and the sparse layout.
    """
    import h5py

    path = Path(path)
    meta: dict[str, Any] = {"path": str(path)}
    with h5py.File(path, "r") as f:
        if "matrix" in f:
            g = f["matrix"]
            shape_t = tuple(g["shape"][:]) if "shape" in g else None
            if shape_t is None or len(shape_t) != 2:
                raise ValueError("h5 matrix missing valid shape")
            n_feat, n_cell = int(shape_t[0]), int(shape_t[1])
            data = g["data"][:]
            indices = g["indices"][:]
            indptr = g["indptr"][:]
            from scipy.sparse import csc_matrix, csr_matrix

            if len(indptr) == n_feat + 1:
                mat = csr_matrix((data, indices, indptr), shape=shape_t, dtype=np.float64)
                meta["sparse_layout"] = "csr"
            elif len(indptr) == n_cell + 1:
                mat = csc_matrix((data, indices, indptr), shape=shape_t, dtype=np.float64).tocsr()
                meta["sparse_layout"] = "csc_assembled_csr"
            else:
                raise ValueError(
                    f"Unrecognized sparse indptr length {len(indptr)} for shape {shape_t}"
                )
            fg = g["features"]
            if "name" in fg:
                raw = fg["name"][:]
            elif "id" in fg:
                raw = fg["id"][:]
            else:
                raise ValueError("h5 matrix/features has neither 'name' nor 'id'")
            names = [x.decode() if isinstance(x, bytes) else str(x) for x in raw]
            if "feature_type" in fg:
                ftype = [
                    x.decode() if isinstance(x, bytes) else str(x) for x in fg["feature_type"][:]
                ]
            else:
                ftype = ["Gene Expression"] * len(names)
        else:
            raise ValueError("Unrecognized h5 layout (expected 'matrix' group)")

    meta.update({"n_features": mat.shape[0], "n_cells": mat.shape[1]})
    return mat, names, ftype, meta


PSEUDOCOUNT = 0.1

EPS = 1e-8


def _mean_all(x: Any) -> float:
    """Mean across all elements; works for scipy sparse and dense arrays."""
    m = x.mean()
    if hasattr(m, "A1"):
        return float(m.A1[0])
    return float(np.asarray(m).reshape(-1)[0])


def _mean_per_feature(feature_by_cell: Any) -> np.ndarray:
    """Row means (features across cells); works for sparse and dense."""
    out = feature_by_cell.mean(axis=1)
    return np.asarray(out, dtype=np.float64).ravel()


def pooled_ratio_verdict(snr: float, pass_min: float, fail_below: float) -> str:
    """FAIL at ``snr < fail_below``, WARN at ``snr < pass_min``, else PASS."""
    return at_least(snr, pass_min, fail_below)


def spatialqm_verdict(value: float, warn: float, fail: float) -> str:
    """PASS at ``value >= warn``, WARN at ``value >= fail``, else FAIL."""
    return at_least(value, warn, fail)


def compute_slide_pooled_log_ratio(
    mat: Any,
    feature_names: list[str],
    snr_thresholds: dict[str, Any],
    *,
    neg_prefixes: tuple[str, ...],
) -> dict[str, Any]:
    """
    The pooled-mean log ratio: log10(mean_real + 0.1) - log10(mean_neg + 0.1) over the
    matrix elements (features × cells) of the real and the negative-probe subsets.

    The result is the ``SNR_slide_plummer`` component; that output name is not the SNR of
    Plummer et al.
    """
    is_real, is_neg = build_feature_masks(feature_names, neg_prefixes)
    if not np.any(is_real) or not np.any(is_neg):
        return {"status": "skipped", "reason": "missing real or neg features"}

    real_mat = mat[is_real]
    neg_mat = mat[is_neg]

    mean_real = _mean_all(real_mat)
    mean_neg = _mean_all(neg_mat)
    log_real = math.log10(mean_real + PSEUDOCOUNT)
    log_neg = math.log10(mean_neg + PSEUDOCOUNT)
    snr = float(log_real - log_neg)

    real_feature_means = _mean_per_feature(real_mat)
    dynamic_range = float(math.log10(float(real_feature_means.max()) + PSEUDOCOUNT) - log_neg)
    noise_floor_pct = float(ratio_percent(mean_neg, mean_real + EPS))

    _pl = snr_thresholds["slide_plummer"]
    pmin = float(_pl["pass_min"])
    fbelow = float(_pl["fail_below"])
    verdict = pooled_ratio_verdict(snr, pmin, fbelow)

    return {
        "status": "ok",
        "method": "plummer_corrected",
        "formula": "log10(mean_real+0.1)-log10(mean_neg+0.1)",
        "snr": snr,
        "dynamic_range": dynamic_range,
        "mean_real": mean_real,
        "mean_neg": mean_neg,
        "n_real_genes": int(np.sum(is_real)),
        "n_neg_probes": int(np.sum(is_neg)),
        "noise_floor_pct": noise_floor_pct,
        "verdict": verdict,
        "thresholds_used": {
            "pass_min": pmin,
            "fail_below": fbelow,
            "note": "PASS if snr >= pass_min; WARN if fail_below <= snr < pass_min; "
            "FAIL if snr < fail_below",
        },
    }


def compute_slide_snr_spatialqm_corrected(
    mat: Any,
    feature_names: list[str],
    snr_thresholds: dict[str, Any],
    *,
    neg_prefixes: tuple[str, ...],
) -> dict[str, Any]:
    """
    Per-gene variant: snr_g = log10(mean_gene_g + 0.1) - log10(mean_neg + 0.1);
    slide_snr = mean(snr_g).
    """
    is_real, is_neg = build_feature_masks(feature_names, neg_prefixes)
    if not np.any(is_real) or not np.any(is_neg):
        return {"status": "skipped", "reason": "missing real or neg features"}

    real_mat = mat[is_real]
    neg_mat = mat[is_neg]
    mean_neg = _mean_all(neg_mat)
    log_neg = math.log10(mean_neg + PSEUDOCOUNT)

    real_feature_means = _mean_per_feature(real_mat)
    per_gene_snr = np.log10(real_feature_means + PSEUDOCOUNT) - log_neg
    snr_mean = float(np.mean(per_gene_snr))
    snr_median = float(np.median(per_gene_snr))
    snr_p10 = float(np.percentile(per_gene_snr, 10))
    pct_genes_above_neg = float(np.mean(per_gene_snr > 0.0) * 100.0)
    dynamic_range = float(math.log10(float(real_feature_means.max()) + PSEUDOCOUNT) - log_neg)

    _sq = snr_thresholds["slide_spatialqm"]
    verdict_metric = spatialqm_metric(_sq)
    sq_warn = float(_sq["warn"])
    sq_fail = float(_sq["fail"])

    values = {"pct_genes_above_neg": pct_genes_above_neg, "snr_mean": snr_mean}
    verdict_value = values[verdict_metric]
    verdict = spatialqm_verdict(verdict_value, sq_warn, sq_fail)

    return {
        "status": "ok",
        "method": "spatialqm_per_gene_corrected",
        "snr_mean": snr_mean,
        "snr_median": snr_median,
        "snr_p10": snr_p10,
        "pct_genes_above_neg": pct_genes_above_neg,
        "dynamic_range": dynamic_range,
        "mean_neg": mean_neg,
        "n_real_genes": int(np.sum(is_real)),
        "n_neg_probes": int(np.sum(is_neg)),
        "verdict": verdict,
        "thresholds_used": {
            "metric": verdict_metric,
            "warn": sq_warn,
            "fail": sq_fail,
        },
    }
