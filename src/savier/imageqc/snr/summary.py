"""SNR component keys, verdict, the SNR run and ``snr_metrics.json``."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from savier.bundle import read_xenium_pixel_size_um
from savier.imageqc.snr.image import (
    compute_image_snr_from_pixel_maps,
    compute_image_snr_from_roi_df,
)
from savier.imageqc.snr.slide import (
    compute_slide_pooled_log_ratio,
    compute_slide_snr_spatialqm_corrected,
    load_expression_matrix_h5,
)
from savier.imageqc.snr.spatial import compute_neg_spatial_autocorrelation
from savier.imageqc.snr.transcripts import compute_roi_snr, save_snr_roi_tx_table
from savier.jsonfile import write_json
from savier.layout import (
    SNR_FILE,
)
from savier.memory import log_mem
from savier.verdicts import NOT_COMPUTED, worst

logger = logging.getLogger(__name__)


# JSON ``summary["components"]`` keys.
SNR_CKEY_IMAGE_ROI_QUARTILE_DB = "SNR_image_roi_quartile_db"

SNR_CKEY_IMAGE_OTSU = "SNR_image_otsu"

SNR_CKEY_ROI_TX = "SNR_roi_tx"

SNR_CKEY_SLIDE_PLUMMER = "SNR_slide_plummer"

SNR_CKEY_SLIDE_SPATIALQM = "SNR_slide_spatialqm"

SNR_CKEY_ROI_NEG_SPATIAL = "SNR_roi_neg_spatial"


def save_snr_json(summary: dict[str, Any], outdir: Path) -> None:
    """Write snr_metrics.json; a non-finite value is written as null."""
    out_json = outdir / SNR_FILE
    write_json(out_json, summary, nan="null")
    logger.info("Wrote %s", out_json)


def aggregate_snr_verdict(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The worst verdict of the parts: any FAIL gives FAIL, else any WARN gives WARN.

    Components that could not run return ``{"status": "skipped"}`` with no
    ``verdict`` key. If NO component produced a verdict the aggregate is
    NOT_COMPUTED. Components that did not report are always listed.
    """
    verdicts = [sub["verdict"] for sub in parts.values() if sub.get("verdict") is not None]
    not_computed = [str(key) for key, sub in parts.items() if sub.get("verdict") is None]
    overall = worst(verdicts) if verdicts else NOT_COMPUTED
    out: dict[str, Any] = {"overall_snr_verdict": overall}
    if not_computed:
        out["components_not_computed"] = sorted(not_computed)
    return out


def run_snr_module(
    xenium_bundle_dir: Path,
    df_grid_roi: pd.DataFrame,
    outdir: Path,
    *,
    focus_maps: dict[str, Any] | None,
    roi_snr_db: Any | None,
    pixel_size_um: float | None,
    full_outputs: bool,
    snr_include_moran: bool,
    roi_grid_stride: tuple[int, int],
    snr_thresholds: dict[str, Any],
    neg_prefixes: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Run all SNR sub-components; returns grid (with transcript columns when computed) and
    summary dict.

    With *full_outputs*, writes ``snr_metrics.json`` under outdir and, when the ROI
    transcript SNR succeeds, ``SNR_roi_tx.parquet``, and sets
    ``components[SNR_roi_tx]["per_roi_table_file"]`` to its basename.

    If ``snr_include_moran`` is False, neg-control spatial uses quadrant spread only (no
    PySAL Moran).

    ``roi_grid_stride``: ``(stride_x, stride_y)`` of the tile grid of
    ``calculate_roi_focusscore``; each transcript goes to the tile of its lattice cell.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    bundle = Path(xenium_bundle_dir)

    df = df_grid_roi.copy()
    parts: dict[str, dict[str, Any]] = {}

    # 1) Image SNR (ROI df quartiles → dB)
    parts[SNR_CKEY_IMAGE_ROI_QUARTILE_DB] = compute_image_snr_from_roi_df(
        df, snr_thresholds=snr_thresholds
    )

    # 2) Image SNR (Otsu)
    if focus_maps or roi_snr_db is not None:
        parts[SNR_CKEY_IMAGE_OTSU] = compute_image_snr_from_pixel_maps(
            focus_maps,
            df,
            snr_thresholds=snr_thresholds,
            precomputed_db=roi_snr_db,
        )
    else:
        parts[SNR_CKEY_IMAGE_OTSU] = {"status": "skipped", "reason": "no focus_maps"}

    # 3) ROI transcript SNR
    tx_path = bundle / "transcripts.parquet"
    if tx_path.exists():
        if pixel_size_um is None:
            parts[SNR_CKEY_ROI_TX] = {
                "status": "skipped",
                "reason": "pixel_size_um required to convert transcript coordinates to pixels",
            }
        else:
            df, rtx = compute_roi_snr(
                df,
                transcripts_path=tx_path,
                pixel_size_um=pixel_size_um,
                roi_grid_stride=roi_grid_stride,
                snr_thresholds=snr_thresholds,
                neg_prefixes=neg_prefixes,
            )
            if full_outputs and rtx.get("status") == "ok":
                rtx["per_roi_table_file"] = save_snr_roi_tx_table(df, outdir).name
            parts[SNR_CKEY_ROI_TX] = rtx
    else:
        parts[SNR_CKEY_ROI_TX] = {"status": "skipped", "reason": "no transcripts file"}

    # 4) Slide SNR
    h5_path = bundle / "cell_feature_matrix.h5"
    if h5_path.exists():
        mat, names, _ftype, _meta = load_expression_matrix_h5(h5_path)
        parts[SNR_CKEY_SLIDE_PLUMMER] = compute_slide_pooled_log_ratio(
            mat, names, snr_thresholds=snr_thresholds, neg_prefixes=neg_prefixes
        )
        parts[SNR_CKEY_SLIDE_SPATIALQM] = compute_slide_snr_spatialqm_corrected(
            mat, names, snr_thresholds=snr_thresholds, neg_prefixes=neg_prefixes
        )
    else:
        parts[SNR_CKEY_SLIDE_PLUMMER] = {
            "status": "skipped",
            "reason": "no cell_feature_matrix.h5",
        }
        parts[SNR_CKEY_SLIDE_SPATIALQM] = {
            "status": "skipped",
            "reason": "no cell_feature_matrix.h5",
        }

    # 5) Neg spatial autocorrelation (needs neg_pct)
    if "neg_pct" in df.columns:
        parts[SNR_CKEY_ROI_NEG_SPATIAL] = compute_neg_spatial_autocorrelation(
            df, include_moran=snr_include_moran, snr_thresholds=snr_thresholds
        )
    else:
        parts[SNR_CKEY_ROI_NEG_SPATIAL] = {
            "status": "skipped",
            "reason": "neg_pct not available",
        }

    verdict = aggregate_snr_verdict(parts)
    summary = {
        "components": parts,
        "verdict": verdict,
    }

    if full_outputs:
        save_snr_json(summary, outdir)
    return df, summary


def run_snr(
    *,
    data: dict[str, Any],
    df_roi_intensities: pd.DataFrame,
    focus_maps: dict[str, Any] | None,
    no_snr: bool,
    qc_thresholds: dict[str, Any],
    roi_size: int,
    full_outputs: bool,
    snr_with_moran: bool,
    roi_snr_db: NDArray[np.float64] | None,
    xenium_bundle_dir: Path | str,
    neg_prefixes: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Return ``(df_roi_intensities, snr_summary)``; the summary is None when ``no_snr`` is set."""
    snr_summary = None
    if not no_snr:
        logger.info("Computing SNR metrics (roi_qc / snr_metrics)...")
        t_snr = time.time()
        pix_um = read_xenium_pixel_size_um(Path(xenium_bundle_dir))
        if pix_um is None:
            logger.info("  experiment.xenium has no pixel size: ROI transcript SNR is skipped")
        df_roi_intensities, snr_summary = run_snr_module(
            Path(xenium_bundle_dir),
            df_roi_intensities,
            data["outdir"],
            focus_maps=focus_maps,
            # Positional order, not a join: roi_snr_db is indexed by the
            # compute_roi_grid() order that built df_grid_roi, and the tile
            # table is a copy of df_grid_roi without filtering or reordering,
            # so row i is the same ROI in both.
            roi_snr_db=roi_snr_db,
            pixel_size_um=pix_um,
            full_outputs=full_outputs,
            snr_include_moran=snr_with_moran,
            # The tile grid of calculate_roi_focusscore.
            roi_grid_stride=(roi_size, roi_size),
            snr_thresholds=qc_thresholds["snr"],
            neg_prefixes=neg_prefixes,
        )
        logger.info(f"[TIMING] SNR metrics: {time.time() - t_snr:.1f}s")
        log_mem("SNR metrics")
    else:
        logger.info("SNR metrics disabled (--no-snr)")
    return df_roi_intensities, snr_summary
