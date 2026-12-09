"""Per-ROI stain intensities and their quality grades."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from savier.exceptions import ThresholdConfigError
from savier.stats import ratio_percent
from savier.thresholds import channel_config
from savier.verdicts import PASS, WARN, at_least, at_most, worst

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


#: The intensity verdicts as ``intensity_assessment.json`` writes them.
_STATUS_LABEL = {PASS: "pass", WARN: "warn"}


def channel_quality_status(pct_below: float, mean: float, floor: float, pct_warn: float) -> str:
    """'warn' when more than *pct_warn* % of tissue tiles, or the mean, are below *floor*.

    Else 'pass'. There is no FAIL tier.
    """
    verdict = worst([at_most(pct_below, pct_warn), at_least(mean, floor)])
    return _STATUS_LABEL[verdict]


def assess_raw_intensity_quality(
    df_roi_intensities: pd.DataFrame,
    dapi_threshold_critical: float,
    boundary_threshold_critical: float,
    intrna_threshold_critical: float,
    min_tissue_coverage: float,
    channel_pct_thresholds: dict[str, Any],
) -> dict[str, Any]:
    """
    Assess raw intensity quality from per-tile intensities.
    Handles missing channels gracefully (NaN values).

    Only tiles with ``tissue_coverage >= min_tissue_coverage`` are assessed.

    Threshold Method:
    -----------------
    Each channel has a single absolute minimum intensity threshold (``intensity_critical``
    from YAML).  The metric is the fraction of tissue tiles whose mean intensity falls
    below that threshold: ``pct_tissue_roi_below_critical``.

    Quality Status Determination (WARN-only):
    ------------------------------------------
    Per-channel verdict is driven by ``pct_tissue_roi_below_critical`` compared
    against the YAML ``intensity_warn`` fraction (converted to %). There is no
    FAIL tier:
      - **warn**: pct_tissue_roi_below_critical > warn%  OR  mean < critical_threshold
      - **pass**: otherwise
    The ``critical_threshold`` is XOA-version-specific (selected by the caller).

    Parameters:
    -----------
    df_roi_intensities : pandas DataFrame
        DataFrame with per-tile intensities (dapi_intensity, boundary_intensity, intrna_intensity).
    dapi_threshold_critical : float
        Critical DAPI threshold.
    boundary_threshold_critical : float
        Critical boundary threshold.
    intrna_threshold_critical : float
        Critical IntRNA threshold.
    min_tissue_coverage : float
        Minimum tissue_coverage of a tile to enter the assessment.
    channel_pct_thresholds : dict
        The ``channels:`` section of the thresholds YAML.

    Returns:
    --------
    dict
        ``_intensity_qc_scope``: tile counts before and after the coverage filter;
        ``overall_quality``: 'not_available' when no tile passes the coverage filter,
        else 'warn' when a channel warns, else 'pass'; and one dict per channel with:
        - mean, median, p10, p25, p75, p90: Intensity statistics
        - critical_threshold: Absolute minimum intensity threshold
        - n_tissue_rois_below_critical: Count of tissue tiles below threshold
        - pct_tissue_roi_below_critical: Percentage of tissue tiles below threshold
        - pct_warn_threshold: YAML-derived population threshold (%)
        - pct_fail_threshold: None
        - quality_status: 'pass', 'warn', or 'not_available'
        A 'not_available' channel (absent, or no tile past the coverage filter) has NaN
        statistics, None counts, and no pct_warn_threshold or pct_fail_threshold.
    """
    stats: dict[str, Any] = {}
    n_rois_input = int(len(df_roi_intensities))
    df_work = df_roi_intensities[
        df_roi_intensities["tissue_coverage"] >= float(min_tissue_coverage)
    ]
    n_rois_used = int(len(df_work))
    stats["_intensity_qc_scope"] = {
        "n_rois_input": n_rois_input,
        "n_rois_used": n_rois_used,
        "min_tissue_coverage": float(min_tissue_coverage),
        "uses_tissue_coverage_filter": True,
    }

    for channel, critical_threshold in [
        ("dapi", dapi_threshold_critical),
        ("boundary", boundary_threshold_critical),
        ("intrna", intrna_threshold_critical),
    ]:
        _ch = channel_config(channel_pct_thresholds, channel)
        pct_warn_frac = float(_ch["intensity_warn"])
        col_name = f"{channel}_intensity"
        intensities = df_work[col_name].to_numpy()

        intensities_valid = intensities[~np.isnan(intensities)]
        # An absent channel, or no tile past the coverage filter: nothing was counted.
        if len(intensities_valid) == 0:
            stats[channel] = {
                "mean": np.nan,
                "median": np.nan,
                "p10": np.nan,
                "p25": np.nan,
                "p75": np.nan,
                "p90": np.nan,
                "critical_threshold": float(critical_threshold),
                "n_tissue_rois_below_critical": None,
                "pct_tissue_roi_below_critical": None,
                "quality_status": "not_available",
            }
            continue

        mean_int = np.mean(intensities_valid)
        median_int = np.median(intensities_valid)
        p10 = np.percentile(intensities_valid, 10)
        p25 = np.percentile(intensities_valid, 25)
        p75 = np.percentile(intensities_valid, 75)
        p90 = np.percentile(intensities_valid, 90)

        n_below = int(np.sum(intensities_valid < critical_threshold))
        pct_tissue_roi_below_critical = ratio_percent(n_below, len(intensities_valid))

        pct_warn = pct_warn_frac * 100.0
        quality_status = channel_quality_status(
            pct_tissue_roi_below_critical, float(mean_int), float(critical_threshold), pct_warn
        )

        stats[channel] = {
            "mean": float(mean_int),
            "median": float(median_int),
            "p10": float(p10),
            "p25": float(p25),
            "p75": float(p75),
            "p90": float(p90),
            "critical_threshold": float(critical_threshold),
            "pct_warn_threshold": float(pct_warn),
            "pct_fail_threshold": None,
            "n_tissue_rois_below_critical": n_below,
            "pct_tissue_roi_below_critical": float(pct_tissue_roi_below_critical),
            "quality_status": quality_status,
        }

    statuses = [stats[ch]["quality_status"] for ch in ["dapi", "boundary", "intrna"]]
    if n_rois_used == 0:
        overall_quality = "not_available"
    elif "warn" in statuses:
        overall_quality = "warn"
    else:
        overall_quality = "pass"

    stats["overall_quality"] = overall_quality

    return stats


def compute_whole_grid_stain_percentiles(
    df_grid_roi: pd.DataFrame,
) -> dict[str, dict[str, float | None]]:
    """Mask-independent stain percentiles (p95 / p99) per channel over the WHOLE
    tile grid (no tissue-mask filter).
    DIAGNOSTIC ONLY. NOT a gate.

    Returns ``{channel: {"p95": float|None, "p99": float|None}}`` for dapi,
    boundary, intrna. None when the channel is all-NaN (not in the bundle).
    """
    out: dict[str, dict[str, float | None]] = {}
    for ch, col in (
        ("dapi", "dapi_intensity"),
        ("boundary", "boundary_intensity"),
        ("intrna", "intrna_intensity"),
    ):
        vals = df_grid_roi[col].to_numpy(np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            out[ch] = {
                "p95": float(np.percentile(vals, 95)),
                "p99": float(np.percentile(vals, 99)),
            }
        else:
            out[ch] = {"p95": None, "p99": None}
    return out


def assess_intensity(
    *,
    min_tissue_coverage: float,
    df_roi_intensities: pd.DataFrame,
    qc_thresholds: dict[str, Any],
    xoa_major: int | None,
) -> tuple[Callable[[str], float], dict[str, Any]]:
    """Grade the raw stain intensities against the floors of XOA major version *xoa_major*.

    *xoa_major* is ``None`` when the bundle's version is unknown.
    """
    _ch_cfg = qc_thresholds["channels"]

    # XOA-version-specific intensity floors. Pick `intensity_critical_v{major}` when
    # present, else the plain `intensity_critical`. Version unknown → plain.
    logger.info(f"  XOA major version for intensity floors: {xoa_major}")

    def pick_critical(ch_key: str) -> float:
        # Case-insensitive channel lookup.
        ch = channel_config(_ch_cfg, ch_key)
        key = f"intensity_critical_v{xoa_major}"
        if xoa_major is None:
            return ch["intensity_critical"]
        if key not in ch:
            logger.warning(
                f"  channels.{ch_key} has no {key} for XOA major version {xoa_major}; "
                f"the intensity floor is the version-independent intensity_critical "
                f"({ch['intensity_critical']})"
            )
            return ch["intensity_critical"]
        v = ch[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ThresholdConfigError(f"channels.{ch_key}.{key} must be a number, got {v!r}")
        return v

    _ic_dapi = pick_critical("DAPI")
    _ic_boundary = pick_critical("boundary")
    _ic_intrna = pick_critical("intRNA")
    logger.info("Assessing raw intensity quality...")
    intensity_stats = assess_raw_intensity_quality(
        df_roi_intensities,
        dapi_threshold_critical=_ic_dapi,
        boundary_threshold_critical=_ic_boundary,
        intrna_threshold_critical=_ic_intrna,
        min_tissue_coverage=min_tissue_coverage,
        channel_pct_thresholds=_ch_cfg,
    )
    return pick_critical, intensity_stats
