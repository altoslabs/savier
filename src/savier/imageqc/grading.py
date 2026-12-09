"""Image QC verdicts from the outputs of ``evaluate`` and the threshold mapping.

:func:`grade` takes the parsed ``roi_qc_metrics.json``, its ``intensity_quality`` and
``snr`` blocks, ``image_qc_metrics.json`` (``None`` without cell segmentation) and the
``imageqc`` threshold mapping (the ``config`` of
:func:`savier.thresholds.read_imageqc_thresholds`). It returns a JSON-serialisable
mapping::

    {
        "schema_version": 1,
        "mask": {"ok": bool, "status": verdict},
        "intensity": {channel: {...}, "overall": {...}},
        "snr": {"components": {key: {...}}, "overall": verdict},
        "metrics": {name: {"value": ..., "verdict": ..., <the cuts used>}},
        "categories": {name: {"verdict": ..., ...}},
        "cuts": {...},
    }

``cuts`` holds the cut-offs that the report quotes in its prose.
:func:`write_grading` adds the block, with a record of the threshold file, to
``roi_qc_metrics.json``.

``metrics`` holds the rows of the section tables. ``categories`` holds the five
at-a-glance rows, built from the same rows. Every rule meets its threshold with the
better verdict (:func:`savier.verdicts.at_least`, :func:`~savier.verdicts.at_most`).

The SNR, tissue mask and intensity verdicts are the ones ``evaluate`` wrote;
grading shows them and never grades those quantities again. The other rows are
graded here, once, against the threshold mapping passed in.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from savier.jsonfile import write_json
from savier.layout import (
    CELL_METRICS_FILE,
    ROI_METRICS_FILE,
    STATUS_FILE,
)
from savier.stats import percent
from savier.thresholds import Thresholds, channel_config, grading_record, spatialqm_metric
from savier.verdicts import (
    FAIL,
    NOT_AVAILABLE,
    NOT_COMPUTED,
    PASS,
    WARN,
    at_least,
    at_most,
    worst,
)

__all__ = [
    "CHANNELS",
    "ImageQCOutputs",
    "load_outputs",
    "write_failure_status",
    "write_grading",
    "SCHEMA_VERSION",
    "SNR_COMPONENTS",
    "dense_verdict",
    "grade",
    "low_texture_verdict",
    "slide_snr",
]

SCHEMA_VERSION = 1

#: Stain channels: key in the metrics files, key in the threshold file, display label.
CHANNELS = (
    ("dapi", "DAPI", "DAPI"),
    ("boundary", "boundary", "Boundary"),
    ("intrna", "intRNA", "IntRNA"),
)

#: The tile-level SNR components of the signal-to-noise category, in display order.
SNR_COMPONENTS = (
    "SNR_image_roi_quartile_db",
    "SNR_image_otsu",
    "SNR_roi_tx",
    "SNR_roi_neg_spatial",
)


def _finite(value: Any) -> float | None:
    """Return *value* as a float when it is a finite number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


#: The share of blurred tissue tiles in the blur block; null when there are no tissue tiles.
_TISSUE_BLURRED = "pct_blurred_gmm_tissue_filtered"


def _blur(roi: Mapping[str, Any]) -> Mapping[str, Any]:
    """The 2D GMM blur summary, else the 1D one."""
    return roi.get("blur_gmm_2d") or roi.get("blur_gmm_1d") or {}


#: evaluate's intensity labels and their verdicts.
_INTENSITY_VERDICT = {"pass": PASS, "warn": WARN, "not_available": NOT_AVAILABLE}


def _intensity(stats: Mapping[str, Any], thresholds: Mapping[str, Any]) -> dict[str, Any]:
    """The intensity verdicts ``evaluate`` gave.

    They are ``quality_status`` per channel and their roll-up ``overall_quality``. The
    floor is the one ``evaluate`` measured the tiles against (``critical_threshold``).
    """
    out: dict[str, Any] = {}
    channels = thresholds["channels"]
    for key, cfg_key, label in CHANNELS:
        if key not in stats:
            continue
        s = stats[key]
        raw = s["quality_status"]
        out[key] = {
            "label": label,
            "mean": _finite(s.get("mean")),
            "floor": float(s["critical_threshold"]),
            "pct_below": _finite(s.get("pct_tissue_roi_below_critical")),
            "pct_warn": 100.0 * float(channel_config(dict(channels), cfg_key)["intensity_warn"]),
            "raw": raw,
            "verdict": _INTENSITY_VERDICT[raw],
        }
    if "overall_quality" in stats:
        raw = stats["overall_quality"]
        out["overall"] = {"raw": raw, "verdict": _INTENSITY_VERDICT[raw]}
    return out


def slide_snr(components: Mapping[str, Any], snr: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The slide-level SNR components that ran, with the verdict ``evaluate`` gave them.

    Plummer shows ``snr`` against ``slide_plummer.pass_min`` and ``fail_below``.
    SpatialQM shows the value that ``slide_spatialqm.metric`` names (one of
    :data:`~savier.thresholds.SPATIALQM_METRICS`) against ``warn`` and ``fail``.

    Raises:
        ValueError: If ``slide_spatialqm.metric`` names no known value.
    """
    out: dict[str, dict[str, Any]] = {}
    plummer = components.get("SNR_slide_plummer")
    if isinstance(plummer, dict) and plummer.get("status") == "ok":
        cuts = snr["slide_plummer"]
        out["SNR_slide_plummer"] = {
            "value": _finite(plummer.get("snr")),
            "pass_min": float(cuts["pass_min"]),
            "warn_min": float(cuts["fail_below"]),
            "verdict": plummer["verdict"],
        }
    spatialqm = components.get("SNR_slide_spatialqm")
    if isinstance(spatialqm, dict) and spatialqm.get("status") == "ok":
        cuts = snr["slide_spatialqm"]
        field = spatialqm_metric(cuts)
        out["SNR_slide_spatialqm"] = {
            "value": _finite(spatialqm.get(field)),
            "field": field,
            "pass_min": float(cuts["warn"]),
            "warn_min": float(cuts["fail"]),
            "verdict": spatialqm["verdict"],
        }
    return out


def _snr(snr_summary: Mapping[str, Any] | None, thresholds: Mapping[str, Any]) -> dict[str, Any]:
    """The SNR verdicts ``evaluate`` gave: each part's, and the worst of all parts.

    A part without a verdict did not run, so it is NOT_COMPUTED.
    """
    components = (snr_summary or {}).get("components")
    if not snr_summary or not isinstance(components, dict):
        return {
            "present": False,
            "components": {},
            "slide": {},
            "overall": NOT_COMPUTED,
            "category": NOT_COMPUTED,
        }
    out = {}
    for key in SNR_COMPONENTS:
        payload = components.get(key)
        if not isinstance(payload, dict):
            continue
        reason = str(payload.get("reason", "") or payload.get("moran_note", ""))
        out[key] = {"verdict": payload.get("verdict", NOT_COMPUTED), "reason": reason}
    overall = snr_summary["verdict"]["overall_snr_verdict"]
    return {
        "present": True,
        "components": out,
        "slide": slide_snr(components, thresholds["snr"]),
        "overall": overall,
        "category": overall,
    }


def _mask(roi: Mapping[str, Any]) -> dict[str, Any]:
    """The tissue-mask status ``evaluate`` gave (PASS when any tile is in tissue, else FAIL)."""
    tm = roi.get("tissue_mask_qc")
    if not isinstance(tm, dict) or not tm:
        return {
            "present": False,
            "ok": False,
            "status": NOT_AVAILABLE,
            "rois_in_tissue": None,
            "total_rois": None,
        }
    status = tm["status"]
    if status not in (PASS, FAIL):
        raise ValueError(f"Unknown tissue-mask status {status!r}")
    return {
        "present": True,
        "ok": status == PASS,
        "status": status,
        "rois_in_tissue": tm.get("rois_in_tissue"),
        "total_rois": tm.get("total_rois"),
    }


def _morphology_metrics(roi: Mapping[str, Any], t: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    m = roi.get("morphology") or {}
    morph, slide = t["morphology"], t["slide_level"]
    edge, hole = _finite(m.get("edge_zone_frac")), _finite(m.get("hole_area_frac"))
    usable, cluster = (
        _finite(m.get("usable_tissue_frac")),
        _finite(m.get("cluster_zone_bad_fraction")),
    )
    cluster_fail = float(slide["cluster_zone_fail"])
    coverage = _finite((roi.get("tissue_coverage") or {}).get("mean"))
    return {
        "edge_zone": {
            "value": edge,
            "warn": float(morph["edge_zone_warn"]),
            "verdict": at_most(edge, float(morph["edge_zone_warn"])),
        },
        "hole_area": {
            "value": hole,
            "warn": float(morph["hole_area_warn"]),
            "verdict": at_most(hole, float(morph["hole_area_warn"])),
        },
        "usable_tissue": {
            "value": usable,
            "warn": float(slide["usable_tissue_warn"]),
            "pct_blurred": _finite(_blur(roi).get(_TISSUE_BLURRED)),
            "verdict": at_least(usable, float(slide["usable_tissue_warn"])),
        },
        "cluster_zone": {
            "value": cluster,
            "fail": cluster_fail,
            "verdict": at_most(cluster, cluster_fail, cluster_fail),
        },
        "tissue_coverage": {
            "value": coverage,
            "warn": float(morph["tissue_coverage_warn"]),
            "verdict": at_least(coverage, float(morph["tissue_coverage_warn"])),
        },
    }


#: Components of the morphology category: label and section row.
_MORPHOLOGY_PARTS = (
    ("tissue coverage", "tissue_coverage"),
    ("edge-zone burden", "edge_zone"),
    ("hole-area burden", "hole_area"),
    ("usable tissue", "usable_tissue"),
    ("largest low-quality zone", "cluster_zone"),
)


def _morphology_category(
    metrics: Mapping[str, Mapping[str, Any]], mask: Mapping[str, Any]
) -> dict[str, Any]:
    """Worst of the tissue mask and the graded morphology rows."""
    components = [
        {"label": label, "value": metrics[key]["value"], "verdict": metrics[key]["verdict"]}
        for label, key in _MORPHOLOGY_PARTS
        if metrics[key]["value"] is not None
    ]
    verdicts = [mask["status"]] if mask["present"] else []
    return {
        "verdict": worst(verdicts + [c["verdict"] for c in components]),
        "components": components,
    }


def _focus_category(
    roi: Mapping[str, Any], metrics: Mapping[str, Mapping[str, Any]], mask: Mapping[str, Any]
) -> dict[str, Any]:
    """The tiles-in-focus row, with the GMM component separation as context."""
    separation = _finite((roi.get("laplacian_sharpness") or {}).get("component_separation"))
    tiles = metrics["tiles_in_focus"]
    return {
        "verdict": tiles["verdict"],
        "mask_ok": mask["ok"],
        "in_focus": tiles["value"],
        "separation": separation,
    }


def _stain_category(intensity: Mapping[str, Any], mask: Mapping[str, Any]) -> dict[str, Any]:
    if not mask["ok"]:
        return {"verdict": FAIL, "mask_failed": True}
    overall = intensity.get("overall")
    dapi = intensity.get("dapi") or {}
    return {
        "verdict": overall["verdict"] if overall else NOT_AVAILABLE,
        "mask_failed": False,
        "overall_raw": overall["raw"] if overall else None,
        "dapi_pct_below": dapi.get("pct_below"),
    }


def _worst_outlier(outliers: Any, key: str) -> dict[str, Any] | None:
    if not isinstance(outliers, dict) or not outliers:
        return None
    cluster = max(outliers, key=lambda k: outliers[k][key])
    return {"cluster": str(cluster), **outliers[cluster]}


def _low_texture_cuts(t: Mapping[str, Any]) -> tuple[float, float]:
    """WARN and FAIL cuts, in %, of the share of cells with low nuclear texture."""
    focus = t["focus"]
    return 100.0 * float(focus["low_texture_cell_warn"]), 100.0 * float(
        focus["low_texture_cell_fail"]
    )


def low_texture_verdict(pct: float | None, t: Mapping[str, Any]) -> str:
    """The one rule for the share of cells with low nuclear texture.

    WARN above ``focus.low_texture_cell_warn``, FAIL above ``focus.low_texture_cell_fail``.
    """
    return at_most(pct, *_low_texture_cuts(t))


def _dense_share(cells: Mapping[str, Any]) -> float | None:
    """Percentage of cells in optically dense regions."""
    total = cells["total_cells"]
    return percent(int(cells["cells_with_artifacts"]), total) if total > 0 else None


def dense_verdict(pct: float | None, t: Mapping[str, Any]) -> str:
    """WARN above ``cell_level.pct_cells_in_optically_dense_regions_warn``."""
    return at_most(pct, float(t["cell_level"]["pct_cells_in_optically_dense_regions_warn"]))


def _cell_metrics(cells: Mapping[str, Any], t: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    level = t["cell_level"]
    total = cells["total_cells"]
    out: dict[str, dict[str, Any]] = {}
    low = _finite(cells.get("pct_low_nuclear_texture"))
    low_warn, low_fail = _low_texture_cuts(t)
    out["low_nuclear_texture"] = {
        "value": low,
        "count": cells.get("cells_low_nuclear_texture"),
        "total": total,
        "warn": low_warn,
        "fail": low_fail,
        "verdict": low_texture_verdict(low, t),
    }
    intensity_warn = float(level["pct_cells_below_intensity_warn"])
    for _, _, label in CHANNELS:
        pct = _finite(cells.get(f"pct_cells_below_intensity_{label}"))
        count = round(pct * total / 100.0) if pct is not None and total > 0 else None
        out[f"low_intensity_{label}"] = {
            "value": pct,
            "count": count,
            "total": total,
            "warn": intensity_warn,
            "verdict": at_most(pct, intensity_warn),
        }
    dense = _dense_share(cells)
    out["optically_dense"] = {
        "value": dense,
        "count": cells["cells_with_artifacts"],
        "total": total,
        "warn": float(level["pct_cells_in_optically_dense_regions_warn"]),
        "verdict": dense_verdict(dense, t),
    }
    blur_warn = float(level["pct_blurred_gmm_2d_roi_warn"])
    blurry = _finite(cells.get("pct_blurred_gmm_2d_roi"))
    out["blurry"] = {
        "value": blurry,
        "count": cells.get("cells_blurred_gmm_2d_roi"),
        "total": cells.get("cells_evaluated_for_blur", total),
        "warn": blur_warn,
        "verdict": at_most(blurry, blur_warn),
    }
    blur_out = _worst_outlier(cells.get("cluster_blur_outliers"), "pct_blurred")
    out["blur_outlier"] = {"worst": blur_out, "verdict": WARN if blur_out else PASS}
    ccfs_out = _worst_outlier(cells.get("cluster_ccfs_outliers"), "pct_low_texture")
    out["ccfs_outlier"] = {
        "worst": ccfs_out,
        "verdict": WARN if ccfs_out else (PASS if "cluster_ccfs" in cells else NOT_AVAILABLE),
    }
    return out


#: Rows of the cell-quality category: label and row.
_CELL_PARTS = (
    ("low nuclear texture", "low_nuclear_texture"),
    ("blurry cells (GMM)", "blurry"),
    ("cells in optically dense regions", "optically_dense"),
)


def _cell_category(metrics: Mapping[str, Mapping[str, Any]], segmented: bool) -> dict[str, Any]:
    """Worst of the graded cell rows that have a value, and WARN for a blur outlier cluster."""
    if not segmented:
        return {"verdict": NOT_AVAILABLE, "components": [], "outlier": None}
    components = [
        {"label": label, "value": metrics[key]["value"], "verdict": metrics[key]["verdict"]}
        for label, key in _CELL_PARTS
        if metrics[key]["value"] is not None
    ]
    outlier = metrics["blur_outlier"]["worst"]
    verdicts: list[str] = [c["verdict"] for c in components]
    if outlier:
        verdicts.append(metrics["blur_outlier"]["verdict"])
    return {"verdict": worst(verdicts), "components": components, "outlier": outlier}


def _focus_metrics(
    roi: Mapping[str, Any], mask: Mapping[str, Any], t: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    focus, dapi = t["focus"], channel_config(dict(t["channels"]), "DAPI")
    lap = roi.get("laplacian_sharpness") or {}
    blur = _blur(roi)
    focus_warn, focus_fail = float(dapi["focus_warn"]), float(dapi["focus_fail"])
    in_focus = denominator = None
    if mask["ok"]:
        if _TISSUE_BLURRED in blur:
            # evaluate writes null when the mask holds no tissue tiles.
            blurred = _finite(blur[_TISSUE_BLURRED])
            denominator = (
                "tiles within the tissue mask" if blurred is not None else "no tissue tiles"
            )
        else:
            blurred = _finite(blur.get("pct_blurred_gmm"))
            denominator = "all tiles"
        in_focus = 100.0 - blurred if blurred is not None else None
    if not mask["ok"]:
        tiles_verdict = NOT_AVAILABLE
    elif in_focus is None:
        tiles_verdict = NOT_COMPUTED
    else:
        tiles_verdict = at_least(in_focus, 100.0 * (1.0 - focus_warn), 100.0 * (1.0 - focus_fail))
    tiles_in_focus = {
        "value": in_focus,
        "denominator": denominator if mask["ok"] else "no tissue mask",
        "pass_min": 100.0 * (1.0 - focus_warn),
        "warn_min": 100.0 * (1.0 - focus_fail),
        "verdict": tiles_verdict,
    }
    median = _finite(roi["focus_score"]["tissue_median"]) if mask["ok"] else None
    median_warn = float(focus["focus_median_warn"])
    median_verdict = at_least(median, median_warn)
    corr = _finite(lap.get("focus_lap_spearman_corr")) if mask["ok"] else None
    corr_status = lap.get("focus_lap_corr_status") if mask["ok"] else None
    corr_warn, corr_fail = float(dapi["lap_focus_corr_warn"]), float(dapi["lap_focus_corr_fail"])
    separation = _finite(lap.get("component_separation")) if mask["ok"] else None
    sep_warn = float(focus["gmm_2d_laplacian_component_separation_warn"])
    sep_fail = float(focus["gmm_2d_laplacian_component_separation_fail"])
    # The counts are None when the run did not measure them: no tissue mask, or 1 usable
    # tile or fewer (evaluate then writes no laplacian_sharpness block).
    measured = mask["ok"] and bool(lap)
    return {
        "tiles_in_focus": tiles_in_focus,
        "focus_median": {"value": median, "warn": median_warn, "verdict": median_verdict},
        "lap_corr": {
            "value": corr,
            "uniform": corr_status == "uniform",
            "warn": corr_warn,
            "fail": corr_fail,
            "verdict": NOT_AVAILABLE
            if corr_status == "uniform"
            else at_least(corr, corr_warn, corr_fail),
        },
        "separation": {
            "value": separation,
            "warn": sep_warn,
            "fail": sep_fail,
            "verdict": at_least(separation, sep_warn, sep_fail),
            "callout": (
                None
                if separation is None or separation >= sep_warn
                else at_least(separation, sep_warn, sep_fail)
            ),
        },
        "boundary_excluded": {
            "value": lap["n_boundary_excluded"] if measured else None,
            "used": lap["n_rois_used"] if measured else None,
        },
    }


def _slide_focus(
    lap: Mapping[str, Any], low_texture: Mapping[str, Any] | None, t: Mapping[str, Any]
) -> dict[str, Any]:
    """REVIEW when the low-nuclear-texture row is WARN or FAIL, else INSPECT."""
    low = low_texture or {"value": None, "verdict": NOT_AVAILABLE}
    return {
        "low_texture_pct": low["value"],
        "lap_var_median_raw": _finite(lap.get("lap_var_median_raw")),
        "label": "REVIEW" if low["verdict"] in (WARN, FAIL) else "INSPECT",
        "ccfs_threshold": float(t["focus"]["ccfs_low_texture_threshold"]),
    }


def _quoted_cuts(
    intensity: Mapping[str, Any], cells: Mapping[str, Any] | None, t: Mapping[str, Any]
) -> dict[str, Any]:
    """Cut-offs that the report states in its prose."""
    snr, channels = t["snr"], t["channels"]
    floors = {}
    for key, cfg_key, _ in CHANNELS:
        default = channel_config(dict(channels), cfg_key)["intensity_critical"]
        floors[key] = int(intensity[key]["floor"]) if key in intensity else default
    return {
        "image_snr_db": dict(snr["image_snr_db"]),
        "roi_tx": dict(snr["roi_tx"]),
        "neg_spatial": {
            key: snr["neg_spatial"][key] for key in ("quadrant_spread_warn", "quadrant_spread_fail")
        },
        "cell_floors": floors,
        "ccfs_threshold": (cells or {}).get(
            "ccfs_low_texture_threshold", t["focus"]["ccfs_low_texture_threshold"]
        ),
        "tile_intensity_warn_pct": 100.0
        * float(channel_config(dict(channels), "DAPI")["intensity_warn"]),
        "min_tissue_coverage": float(t["min_tissue_coverage_for_intensity_qc"]),
    }


#: Blocks of ``roi_qc_metrics.json`` that every finished run writes.
_RUN_ROI_BLOCKS = (
    "focus_score",
    "tissue_coverage",
    "tissue_mask_qc",
    "intensity_quality",
    "morphology",
)
#: Keys of the ``intensity_quality`` block that every finished run writes.
_RUN_INTENSITY_KEYS = ("dapi", "boundary", "intrna", "overall_quality")
#: The blur blocks; a finished run writes at least one (the 2D GMM can fail to fit).
_BLUR_BLOCKS = ("blur_gmm_2d", "blur_gmm_1d")
#: Keys of ``image_qc_metrics.json`` that every run with cells writes.
_RUN_CELL_KEYS = (
    "total_cells",
    "cells_low_nuclear_texture",
    "pct_low_nuclear_texture",
    "cells_with_artifacts",
)


def _check_run_outputs(
    roi: Mapping[str, Any], stats: Mapping[str, Any], cells: Mapping[str, Any] | None
) -> None:
    """Raise when a finished run's outputs lack a block that every run writes.

    ``laplacian_sharpness`` is not checked: a run with at most one usable tile has none.
    """
    missing = [block for block in _RUN_ROI_BLOCKS if block not in roi]
    if not any(block in roi for block in _BLUR_BLOCKS):
        missing.append(" or ".join(_BLUR_BLOCKS))
    missing += [f"intensity_quality.{key}" for key in _RUN_INTENSITY_KEYS if key not in stats]
    if missing:
        raise KeyError(f"{ROI_METRICS_FILE} has no {', '.join(missing)}; the file is broken")
    if cells is not None:
        missing = [key for key in _RUN_CELL_KEYS if key not in cells]
        if missing:
            raise KeyError(f"{CELL_METRICS_FILE} has no {', '.join(missing)}; the file is broken")


def grade(
    roi_metrics: Mapping[str, Any],
    intensity_stats: Mapping[str, Any],
    cell_metrics: Mapping[str, Any] | None,
    snr_summary: Mapping[str, Any] | None,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    """Grade the image QC outputs against the ``imageqc`` *thresholds*.

    *intensity_stats* is the ``intensity_quality`` block of *roi_metrics*;
    *snr_summary* is its ``snr`` block, ``None`` when SNR did not run.

    Raises:
        KeyError: If the outputs lack a block that every finished run writes, or
            *thresholds* lacks a key a rule reads.
    """
    _check_run_outputs(roi_metrics, intensity_stats, cell_metrics)
    return _grade(roi_metrics, intensity_stats, cell_metrics, snr_summary, thresholds)


def _grade(
    roi: Mapping[str, Any],
    stats: Mapping[str, Any],
    cell_metrics: Mapping[str, Any] | None,
    snr_summary: Mapping[str, Any] | None,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    """:func:`grade` without the completeness check: a failed run grades empty outputs."""
    mask = _mask(roi)
    intensity = _intensity(stats, thresholds)
    snr = _snr(snr_summary, thresholds)
    metrics: dict[str, dict[str, Any]] = {
        **_morphology_metrics(roi, thresholds),
        **_focus_metrics(roi, mask, thresholds),
    }
    if cell_metrics is not None:
        metrics.update(_cell_metrics(cell_metrics, thresholds))
    metrics["slide_focus"] = _slide_focus(
        roi.get("laplacian_sharpness") or {}, metrics.get("low_nuclear_texture"), thresholds
    )
    categories = {
        "morphology": _morphology_category(metrics, mask),
        "focus": _focus_category(roi, metrics, mask),
        "stain_intensity": _stain_category(intensity, mask),
        "signal_to_noise": {"verdict": snr["category"], "present": snr["present"]},
        "cell_quality": _cell_category(metrics, bool(cell_metrics)),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "mask": mask,
        "intensity": intensity,
        "snr": snr,
        "metrics": metrics,
        "categories": categories,
        "cuts": _quoted_cuts(intensity, cell_metrics, thresholds),
    }


@dataclass(frozen=True)
class ImageQCOutputs:
    """The files of one image QC output directory.

    ``failed`` is set when the status file says the analysis failed or
    ``roi_qc_metrics.json`` is missing. ``grading`` is the block that ``evaluate``
    wrote: in ``roi_qc_metrics.json``, or for a failed analysis in the status file;
    ``None`` when there is none. ``sample_id`` is the one in the status file; ``None``
    without a status file.
    """

    roi: Mapping[str, Any]
    intensity: Mapping[str, Any]
    cells: Mapping[str, Any] | None
    snr: Mapping[str, Any] | None
    failed: bool = False
    exit_code: object = "unknown"
    grading: Mapping[str, Any] | None = None
    sample_id: str | None = None


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_outputs(outdir: str | Path) -> ImageQCOutputs:
    """Read the image QC outputs in *outdir*; absent optional files become empty."""
    outdir = Path(outdir)
    status_path = outdir / STATUS_FILE
    status = _read_json(status_path) if status_path.is_file() else {}
    roi_path = outdir / ROI_METRICS_FILE
    failed = status.get("status") == "failed" or not roi_path.is_file()
    if failed:
        return ImageQCOutputs(
            roi={},
            intensity={},
            cells=None,
            snr=None,
            failed=True,
            exit_code=status.get("exit_code", "unknown"),
            grading=status.get("grading"),
            sample_id=status.get("sample_id"),
        )
    roi = _read_json(roi_path)
    cells_path = outdir / CELL_METRICS_FILE
    return ImageQCOutputs(
        roi=roi,
        intensity=roi["intensity_quality"],
        cells=_read_json(cells_path) if cells_path.is_file() else None,
        snr=roi.get("snr"),
        grading=roi.get("grading"),
        sample_id=status.get("sample_id"),
    )


def write_grading(
    outdir: str | Path, thresholds: Thresholds, sample_id: str, *, cells: bool
) -> None:
    """Grade what this run of ``evaluate`` wrote to *outdir* and record the result.

    Intensity and SNR come from the run's ``roi_qc_metrics.json`` (``intensity_quality``,
    and ``snr`` when SNR ran); ``image_qc_metrics.json`` is read only when *cells* says
    the run wrote it. A file that an earlier run left in *outdir* is never read. Adds a
    ``grading`` block, with the record of the threshold file (its sha256, and its path or,
    for the packaged file, its package resource), to ``roi_qc_metrics.json`` and writes
    ``image_qc_status.json`` with status ``ok``.
    """
    outdir = Path(outdir)
    roi = _read_json(outdir / ROI_METRICS_FILE)
    cell_metrics = _read_json(outdir / CELL_METRICS_FILE) if cells else None
    graded = grade(
        roi,
        roi["intensity_quality"],
        cell_metrics,
        roi.get("snr"),
        thresholds.config,
    )
    roi = {**roi, "grading": grading_record(graded, thresholds)}
    write_json(outdir / ROI_METRICS_FILE, roi, nan="token")
    _write_status(outdir, {"status": "ok", "sample_id": sample_id})


def write_failure_status(
    outdir: str | Path, thresholds: Thresholds, sample_id: str, exit_code: int
) -> None:
    """Write ``image_qc_status.json`` for an analysis that stopped with *exit_code*.

    The file holds the grading of empty outputs.
    """
    graded = _grade({}, {}, None, None, thresholds.config)
    status = {
        "status": "failed",
        "sample_id": sample_id,
        "exit_code": exit_code,
        "grading": grading_record(graded, thresholds),
    }
    _write_status(Path(outdir), status)


def _write_status(outdir: Path, status: Mapping[str, Any]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / STATUS_FILE, status, nan="token", newline=True)
