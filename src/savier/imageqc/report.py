"""The image QC report.

:func:`build` turns the outputs of :func:`savier.imageqc.evaluate.evaluate`, with their
``grading`` block, into report blocks. :func:`report` reads the outputs from an output
directory and writes ``image_qc_report.html`` there.

The verdicts and every cut-off come from the ``grading`` block that ``evaluate``
wrote; the report reads no threshold file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from savier.bundle import read_xenium_pixel_size_um
from savier.exceptions import SavierError
from savier.imageqc import report_text as prose
from savier.imageqc.geometry import (
    DAPI_LOW_INTENSITY_FLOOR,
    EDGE_DISTANCE_THRESHOLD_PX_DS,
    HOLE_DISTANCE_THRESHOLD_PX_DS,
    MAJORITY_TISSUE_COVERAGE,
    MASK_DOWNSAMPLE,
    SNR_NEG_FRACTION_VMAX,
    SNR_RATIO_VMAX,
    SNR_RATIO_VMIN,
    UNIFORM_CV,
)
from savier.imageqc.grading import (
    CHANNELS,
    SCHEMA_VERSION,
    SNR_COMPONENTS,
    ImageQCOutputs,
    load_outputs,
)
from savier.imageqc.layout import (
    VERSIONS_STEP,
)
from savier.imageqc.outliers import (
    CLUSTER_OUTLIER_FLOOR_PCT,
    CLUSTER_OUTLIER_MAD_SCALE,
    CLUSTER_OUTLIER_MAD_Z,
    CLUSTER_OUTLIER_MIN_CELLS,
    CLUSTER_OUTLIER_MIN_CLUSTERS,
)
from savier.layout import (
    IMAGEQC_MANIFEST_FILE,
    ROI_METRICS_FILE,
    STATUS_FILE,
    read_manifest,
)
from savier.report import (
    Block,
    Callout,
    Heading,
    Section,
    Text,
    check_grading_schema,
    footer,
    report_sample_id,
    report_time,
    write_report,
)
from savier.report.figures import FIGURE_WIDTH_PERCENT, output_figure
from savier.report.sections import (
    DASH,
    NA,
    NOT_AVAILABLE_TEXT,
    explanation_callout,
    interpretation_callout,
    section_link,
)
from savier.report.status import caveat, status_table
from savier.report.versions import VersionValue, read_versions, versions_line
from savier.stats import percent
from savier.verdicts import FAIL, NOT_AVAILABLE, NOT_COMPUTED, PASS, WARN

__all__ = ["REPORT_FILE", "build", "report"]

#: The report file that :func:`report` writes into the output directory.
REPORT_FILE = "image_qc_report.html"

TITLE = "Xenium Image QC"


#: The usable-tissue note names the blur rate above this % of failed tissue tiles.
_USABLE_NOTE_MIN_FAILED_PCT = 30.0

_EXPLAIN = "Metric explanation"
_HELP = "Interpretation help"

_SNR_NAMES = {
    "SNR_image_roi_quartile_db": "Image SNR (tile quartile, dB)",
    "SNR_image_otsu": "Image SNR (Otsu split)",
    "SNR_roi_tx": "Transcript SNR (per tile)",
    "SNR_roi_neg_spatial": "Negative-control spatial uniformity",
}
_SNR_METHODS = {
    "per_roi_otsu": (
        "Otsu thresholding",
        "Otsu threshold separates signal from background tiles; their contrast is "
        "converted to a dB-like SNR.",
    ),
    "roi_df_quartiles": (
        "Quartile-based dB ratio",
        "Compares robust upper- vs lower-quartile DAPI intensity per tile; ratio "
        "converted to a dB-like SNR.",
    ),
    "roi_tx_target_vs_neg": (
        "Decoded target vs negative-control",
        "Per tile, counts decoded target transcripts vs negative-control probes; "
        "reports the median target-to-negative ratio and median negative-probe burden "
        "across tiles.",
    ),
    "quadrant_spread": (
        "Quadrant variance + Moran's I",
        "Measures dispersion / clustering of negative-control burden across image "
        "quadrants (with optional Moran's I).",
    ),
}
_SNR_HINTS = {
    "SNR_image_roi_quartile_db": (
        "Weak optical contrast between signal-rich and background-like tiles. Check "
        "intensity ([Section 3.3](#sec-3-3)) and focus ([Section 3.2](#sec-3-2)) before "
        "treating it as a noise problem."
    ),
    "SNR_image_otsu": (
        "Otsu split between tissue signal and low-intensity background is poor. Often "
        "co-occurs with low DAPI intensity — see [Section 3.3](#sec-3-3)."
    ),
    "SNR_roi_tx": (
        "Decoded transcripts vs negative controls are close at tile level. Inspect the "
        "SNR spatial heatmap below for whether the issue is global or patchy."
    ),
    "SNR_roi_neg_spatial": (
        "Negative-control burden is spatially uneven — likely a localised technical "
        "artefact rather than uniform background. Check tissue mask and edge zones in "
        "[Section 2](#sec-2)."
    ),
}
_CHANNEL_HINTS = {
    "dapi": (
        "Low DAPI undermines segmentation; review the spatial intensity figure below and "
        "the morphology mask in [Section 2](#sec-2) before treating it as a sample failure."
    ),
    "intrna": (
        "IntRNA is the most tissue-dependent channel. White matter, adipose, or necrotic "
        "tumour areas can produce many low-IntRNA tiles in otherwise valid slides — "
        "interpret against tissue composition."
    ),
    "boundary": (
        "Boundary signal can decouple from DAPI in stromal, lymphoid, multinucleated, or "
        "mixed tissue/background tiles. Cross-check with morphology channel overview in "
        "[Section 2.1](#sec-2-1)."
    ),
}


def _lines(parts: Sequence[str]) -> str:
    return "\\\n".join(parts)


def _advisory_cut(fraction: float, *, minimum: bool) -> str:
    """The cut text of an advisory rule on a fraction: WARN past the cut, never FAIL."""
    cut = f"{100 * fraction:.1f}%"
    if minimum:
        return f"PASS >= {cut}; WARN < {cut} (advisory, no FAIL)"
    return f"PASS <= {cut}; WARN > {cut} (advisory, no FAIL)"


def _pct(fraction: float | None) -> str:
    return f"{100.0 * fraction:.1f}%" if fraction is not None else NOT_AVAILABLE_TEXT


def _status_body(name: str, status: str, why: str, anchor: str) -> str:
    parts = [f"**{name}** is currently **{status}**."]
    if why and not why.lower().startswith("see section"):
        parts.append(f"Why: {why}.")
    parts.append(f"Drill into the underlying components in {section_link(anchor).text}.")
    return " ".join(parts)


# -- Section 1 -------------------------------------------------------------------------


def _glance_morphology(g: Mapping[str, Any]) -> tuple[str, str, str]:
    category, mask = g["categories"]["morphology"], g["mask"]
    rin, total = mask["rois_in_tissue"], mask["total_rois"]
    if isinstance(rin, int | float) and isinstance(total, int | float) and total > 0:
        detail = f"tissue tiles={int(rin):,}/{int(total):,} ({percent(rin, total):.1f}%)"
    else:
        detail = "See section 2.1 for morphology QC summary."
    drivers = [
        f"{c['label']}={100.0 * c['value']:.1f}% ({c['verdict']})"
        for c in category["components"]
        if c["verdict"] in (WARN, FAIL)
    ]
    why = _lines(drivers) if category["verdict"] in (WARN, FAIL) and drivers else detail
    return category["verdict"], detail, why


def _glance_focus(g: Mapping[str, Any]) -> tuple[str, str, str]:
    f = g["categories"]["focus"]
    if not f["mask_ok"]:
        detail = "no tissue mask — focus QC not performed"
    elif f["in_focus"] is None:
        detail = "See section 3.2 for tile focus/blurriness metrics."
    else:
        sep = f"d={f['separation']:.1f}" if f["separation"] is not None else "d=N/A"
        detail = f"tiles in focus={f['in_focus']:.1f}% (component separation {sep})"
    return f["verdict"], detail, detail


def _glance_stain(g: Mapping[str, Any]) -> tuple[str, str, str]:
    s = g["categories"]["stain_intensity"]
    if s["mask_failed"]:
        parts = [
            "tissue mask failed — sample unusable; intensity not measurable (see the "
            "mask-independent stain p99 in Section 3.3)"
        ]
    else:
        parts = []
        if s["overall_raw"]:
            parts.append(f"overall={s['overall_raw']}")
        if s["dapi_pct_below"] is not None:
            parts.append(
                f"DAPI percentage of tissue tiles below intensity floor={s['dapi_pct_below']:.1f}%"
            )
    detail = _lines(parts) if parts else "See section 3.3 for channel-level details."
    return s["verdict"], detail, detail


def _glance_snr(g: Mapping[str, Any]) -> tuple[str, str, str]:
    s = g["categories"]["signal_to_noise"]
    if not s["present"]:
        return NOT_COMPUTED, "No SNR data found for this run.", "No SNR data found for this run."
    detail = "See section 3.4 for tile/image/transcript and slide-level SNR components."
    return s["verdict"], detail, detail


def _glance_cells(g: Mapping[str, Any], blur_note: str) -> tuple[str, str, str]:
    c = g["categories"]["cell_quality"]
    parts, verdicts = [], []
    for component in c["components"]:
        parts.append(f"{component['label']}={component['value']:.1f}%")
        verdicts.append(component["verdict"])
    if c["outlier"]:
        o = c["outlier"]
        parts.append(
            f"cluster outlier: C{o['cluster']} ({o['pct_blurred']:.0f}% blurry cells (GMM), "
            f"n={o['n_cells']:,})"
        )
        verdicts.append(g["metrics"]["blur_outlier"]["verdict"])
    detail = _lines(parts) if parts else "See section 4 for per-cell QC summary and figures."
    why = detail
    drivers = [p for p, v in zip(parts, verdicts, strict=True) if v in (WARN, FAIL)]
    if c["verdict"] in (WARN, FAIL) and drivers:
        why = _lines(drivers)
        if any("blurry cells (GMM)" in d for d in drivers):
            why += "\\\n" + blur_note
    return c["verdict"], detail, why


_GLANCE = (
    ("Morphology", "sec-2-1", _glance_morphology),
    ("Focus", "sec-3-2", _glance_focus),
    ("Stain intensity", "sec-3-3", _glance_stain),
    ("Signal-to-noise", "sec-3-4", _glance_snr),
)


def _at_a_glance(g: Mapping[str, Any]) -> list[Block]:
    blur_note = prose.CELL_BLUR_NOTE.format(min_coverage_fraction=f"{_min_coverage(g):g}")
    rows: list[list[object]] = []
    for label, anchor, row in (
        *_GLANCE,
        ("Cell quality", "sec-4", lambda graded: _glance_cells(graded, blur_note)),
    ):
        verdict, detail, why = row(g)
        name = caveat(label, verdict, _status_body(label, verdict, why, anchor))
        rows.append([name, verdict, Text(detail), section_link(anchor)])
    return [
        explanation_callout(_EXPLAIN, prose.S1_EXPLAIN),
        interpretation_callout(_HELP, prose.S1_HELP),
        status_table(["Category", "Status", "Detail", "Links"], rows),
    ]


# -- Section 2 -------------------------------------------------------------------------


#: The DAPI floor of the usable-tissue and low-quality-zone metrics, as the prose states it.
_DAPI_FLOOR = f"{DAPI_LOW_INTENSITY_FLOOR:g}"


def _min_coverage(g: Mapping[str, Any]) -> float:
    """The tissue coverage, as a fraction, that a tile needs for the focus, blur and
    usable-tissue metrics: the cut of the run's thresholds, from the grading block *g*."""
    return float(g["cuts"]["min_tissue_coverage"])


def _cut_pct(fraction: float) -> str:
    """A coverage cut as the prose states it: 0.2 is "20%"."""
    return f"{100 * fraction:g}%"


def _morphology_table(g: Mapping[str, Any], min_coverage: str) -> list[Block]:
    m = g["metrics"]
    edge, hole, usable, zone = m["edge_zone"], m["hole_area"], m["usable_tissue"], m["cluster_zone"]
    usable_value = _pct(usable["value"])
    if usable["value"] is not None and usable["pct_blurred"] is not None:
        usable_value += f" (out-of-focus {usable['pct_blurred']:.1f}%)"
    rows: list[list[object]] = [
        [
            caveat("Edge-zone burden", edge["verdict"], prose.EDGE_ZONE_CAVEAT),
            edge["verdict"],
            _pct(edge["value"]),
            _advisory_cut(edge["warn"], minimum=False),
        ],
        [
            caveat("Hole-area burden", hole["verdict"], prose.HOLE_AREA_CAVEAT),
            hole["verdict"],
            _pct(hole["value"]),
            _advisory_cut(hole["warn"], minimum=False),
        ],
        [
            caveat("Usable tissue", usable["verdict"], _usable_caveat(usable, min_coverage)),
            usable["verdict"],
            usable_value,
            _advisory_cut(usable["warn"], minimum=True),
        ],
        [
            "Largest contiguous low-quality zone",
            zone["verdict"],
            _pct(zone["value"]),
            f"PASS <= {100 * zone['fail']:.1f}%; FAIL > {100 * zone['fail']:.1f}%",
        ],
    ]
    return [status_table(["Metric", "Status", "Value", "Cutoffs"], rows)]


def _usable_caveat(usable: Mapping[str, Any], min_coverage: str) -> str:
    blurred, value = usable["pct_blurred"], usable["value"]
    note = ""
    if blurred is not None and value is not None:
        failed = (1.0 - value) * 100.0
        if failed > _USABLE_NOTE_MIN_FAILED_PCT:
            note = prose.USABLE_TISSUE_FAILED_NOTE.format(
                failed=failed, blurred=blurred, dapi_floor=_DAPI_FLOOR
            )
    elif blurred is not None and blurred > _USABLE_NOTE_MIN_FAILED_PCT:
        note = prose.USABLE_TISSUE_BLUR_NOTE.format(blurred=blurred)
    return prose.USABLE_TISSUE_CAVEAT.format(
        blur_note=note, min_coverage=min_coverage, dapi_floor=_DAPI_FLOOR
    )


def _section_2(
    roi: Mapping[str, Any], g: Mapping[str, Any], pixel_size_um: float | None, fig: Any
) -> Section:
    morph = roi.get("morphology") or {}

    def band_um(key: str, default: float) -> str:
        # A signed distance in mask pixels; without outputs, the one evaluate applies.
        if pixel_size_um is None:
            return DASH
        return f"{abs(float(morph.get(key, default))) * MASK_DOWNSAMPLE * pixel_size_um:.1f}"

    mask_ok = g["mask"]["ok"]
    m = g["metrics"]
    explanation = prose.S2_EXPLAIN.format(
        edge_band_um=band_um("edge_distance_threshold_px_ds", EDGE_DISTANCE_THRESHOLD_PX_DS),
        hole_band_um=band_um("hole_distance_threshold_px_ds", HOLE_DISTANCE_THRESHOLD_PX_DS),
        usable_warn_pct=f"{100 * m['usable_tissue']['warn']:.0f}",
        cluster_zone_fail=f"{100 * m['cluster_zone']['fail']:g}",
        min_coverage=_cut_pct(_min_coverage(g)),
        dapi_floor=_DAPI_FLOOR,
    )
    return Section(
        "2. Sample-level metrics",
        [
            Text(prose.S2_INTRO),
            explanation_callout(_EXPLAIN, explanation),
            interpretation_callout(_HELP, prose.S2_HELP),
            Section(
                "2.1 Morphology summary",
                _morphology_table(g, _cut_pct(_min_coverage(g))),
                anchor="sec-2-1",
            ),
            Section(
                "2.2 Stainings",
                [Text(prose.S2_2_INTRO), fig("morphology_overview", 95)],
                anchor="sec-2-2",
            ),
            Section(
                "2.3 Masks",
                [
                    Text(prose.S2_3_INTRO),
                    fig("imageqc_masks", 95) if mask_ok else Text(prose.MASKS_NOT_GENERATED),
                ],
                anchor="sec-2-3",
            ),
            Section(
                "2.4 Distance to edge and holes",
                [
                    Text(prose.S2_4_INTRO),
                    fig("distance_maps") if mask_ok else Text(prose.DISTANCE_NOT_AVAILABLE),
                ],
                anchor="sec-2-4",
            ),
        ],
        anchor="sec-2",
    )


# -- Section 3 -------------------------------------------------------------------------


def _tile_tables(
    roi: Mapping[str, Any], g: Mapping[str, Any], pixel_size_um: float | None
) -> list[Block]:
    grid: list[list[object]] = []
    if "roi_size_pixels" in roi:
        size = roi["roi_size_pixels"]
        grid.append(["Tile size (px)", str(size)])
        if isinstance(size, int | float):
            um = f"{float(size) * pixel_size_um:.1f}" if pixel_size_um is not None else DASH
            grid.append(["Tile size (µm)", um])
    if "total_rois" in roi:
        grid.append(["Total tiles", f"{roi['total_rois']:,}"])
    coverage: list[list[object]] = []
    in_tissue = roi.get("rois_in_tissue")
    if isinstance(in_tissue, int | float):
        coverage.append(["Tissue tiles", DASH, f"{int(in_tissue):,}", DASH])
    mask = g["mask"]["status"]
    coverage.append(
        [
            "Tissue mask generation status",
            mask,
            DASH,
            (
                "FAIL → sample unusable; see the mask-independent stain p99 in Section 3.3"
                if mask == FAIL
                else DASH
            ),
        ]
    )
    cov = g["metrics"]["tissue_coverage"]
    if cov["value"] is not None:
        coverage.append(
            [
                caveat("Mean tissue coverage per tile", cov["verdict"], prose.COVERAGE_CAVEAT),
                cov["verdict"],
                _pct(cov["value"]),
                _advisory_cut(cov["warn"], minimum=True),
            ]
        )
    return [
        Heading("Tile grid parameters", level=4),
        status_table(["Metric", "Value"], grid, status_columns=()),
        Heading("Tissue coverage statistics", level=4),
        status_table(["Metric", "Status", "Value", "Cutoffs"], coverage),
    ]


def _focus_caveat(name: str, status: str, value: str, cutoffs: str, notes: str) -> list[str]:
    parts = [f"**{name}** is currently **{status}**."]
    if value and value.lower() not in ("n/a", NOT_AVAILABLE_TEXT):
        parts.append(f"Value: **{value}**.")
    if cutoffs and cutoffs.lower() not in ("n/a", "not configured"):
        parts.append(f"Thresholds: {cutoffs}.")
    if notes:
        parts.append(notes + ".")
    return parts


def _focus_table(g: Mapping[str, Any]) -> list[Block]:
    m, mask_ok = g["metrics"], g["mask"]["ok"]
    tif, med, corr, sep = m["tiles_in_focus"], m["focus_median"], m["lap_corr"], m["separation"]
    rows = []
    tif_value = f"{tif['value']:.1f}%" if tif["value"] is not None else NOT_AVAILABLE_TEXT
    rows.append(
        [
            "Tiles in focus",
            tif["verdict"],
            tif_value,
            f"PASS >= {tif['pass_min']:.1f}%; WARN {tif['warn_min']:.1f}-{tif['pass_min']:.1f}%; "
            f"FAIL < {tif['warn_min']:.1f}%",
            f"Denominator: {tif['denominator']}",
        ]
    )
    rows.append(
        [
            "Focus score median (tissue tiles)",
            med["verdict"],
            f"{med['value']:.3g}" if med["value"] is not None else NOT_AVAILABLE_TEXT,
            f"WARN < {med['warn']:.0f}",
            "Tissue-dependent: brain/small-nucleus tissues score lower. Interpret with the "
            "blurry-tile %.",
        ]
    )
    if corr["uniform"]:
        rows.append(
            [
                "Focus-Laplacian correlation (Spearman)",
                NOT_AVAILABLE,
                "Uniform — N/A",
                f"skipped (both metrics have CV < {UNIFORM_CV:g})",
                "Uniformly sharp slide — correlation is unstable and uninformative",
            ]
        )
    else:
        rows.append(
            [
                "Focus-Laplacian correlation (Spearman)",
                corr["verdict"],
                f"{corr['value']:.3f}" if corr["value"] is not None else NA,
                f"PASS >= {corr['warn']:.2f}; WARN {corr['fail']:.2f}-{corr['warn']:.2f}; "
                f"FAIL < {corr['fail']:.2f}",
                "Low correlation indicates the two sharpness metrics disagree",
            ]
        )
    rows.append(
        [
            "2D GMM Laplacian component separation",
            sep["verdict"],
            f"{sep['value']:.2f}" if sep["value"] is not None else NA,
            f"PASS >= {sep['warn']:.1f}; WARN {sep['fail']:.1f}-{sep['warn']:.1f}; "
            f"FAIL < {sep['fail']:.1f}",
            "Cohen's d between blurry/focused populations on a log(1 + Laplacian variance) scale",
        ]
    )
    excluded = m["boundary_excluded"]
    if isinstance(excluded["value"], int | float) and excluded["value"] > 0:
        rows.append(
            [
                "Boundary tiles excluded",
                "info",
                f"{excluded['value']} excluded, {excluded['used']} used",
                "N/A",
                "Edge tiles excluded from Laplacian normalisation (reflect-padding artefact)",
            ]
        )
    contradiction = None
    if mask_ok and med["verdict"] == PASS and tif["verdict"] in (WARN, FAIL):
        contradiction = prose.MEDIAN_PASS_BLUR_CAVEAT.format(
            status=tif["verdict"], in_focus=tif["value"]
        )
    for row in rows:
        name, status = row[0], row[1]
        if status not in (WARN, FAIL):
            continue
        parts = _focus_caveat(name, status, row[2], row[3], row[4])
        if name == "Tiles in focus":
            bullets = [" ".join(parts), prose.TILES_IN_FOCUS_CAVEAT]
            if contradiction:
                bullets.append(contradiction)
            body = "\n".join(f"- {bullet}" for bullet in bullets)
        else:
            body = " ".join(parts)
        row[0] = caveat(name, status, body)
    return [status_table(["Metric", "Status", "Value", "Cutoffs", "Notes"], rows)]


def _focus_notes(roi: Mapping[str, Any], g: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = []
    if not g["mask"]["ok"]:
        blocks.append(Text(prose.NO_MASK_FOCUS))
    sep = g["metrics"]["separation"]
    if sep["callout"]:
        failing = sep["callout"] == FAIL
        blocks.append(
            Text(
                prose.GMM_SEPARATION.format(
                    level="Low" if failing else "Moderate",
                    status=sep["callout"],
                    separation=sep["value"],
                    consequence=prose.GMM_SEPARATION_FAIL if failing else prose.GMM_SEPARATION_WARN,
                )
            )
        )
        slide = g["metrics"]["slide_focus"]
        review = slide["label"] == "REVIEW"
        lap = slide["lap_var_median_raw"]
        low = slide["low_texture_pct"]
        blocks.append(
            Text(
                prose.SLIDE_FOCUS.format(
                    label=slide["label"],
                    lap=f"{lap:.1f}" if lap is not None else NA,
                    low=f"{low:.1f}%" if low is not None else NA,
                    threshold=slide["ccfs_threshold"],
                    detail=prose.SLIDE_FOCUS_REVIEW if review else prose.SLIDE_FOCUS_INSPECT,
                )
            )
        )
    if not roi.get("laplacian_sharpness"):
        no_mask = g["mask"]["status"] == FAIL
        missing = prose.LAPLACIAN_MISSING.format(min_coverage=_cut_pct(_min_coverage(g)))
        blocks.append(Text(prose.LAPLACIAN_NO_MASK if no_mask else missing))
    return blocks


def _p99(roi: Mapping[str, Any], g: Mapping[str, Any]) -> list[Block]:
    whole = roi.get("stain_percentiles_whole_grid") or {}

    def p99(channel: str) -> str:
        value = (whole.get(channel) or {}).get("p99")
        return f"{float(value):.0f}" if isinstance(value, int | float) else NA

    status = g["mask"]["status"]
    blocks: list[Block] = [
        status_table(
            ["Metric", "Status", "p99 DAPI", "p99 Boundary", "p99 IntRNA"],
            [
                [
                    "Mask-independent stain p99 (whole grid)",
                    status,
                    p99("dapi"),
                    p99("boundary"),
                    p99("intrna"),
                ]
            ],
        )
    ]
    if status == FAIL:
        blocks.append(Text(prose.MASK_FAILED_P99))
    return blocks


def _intensity_table(out: ImageQCOutputs, g: Mapping[str, Any]) -> list[Block]:
    if not out.intensity:
        return [Text(prose.INTENSITY_NOT_AVAILABLE)]
    intensity = g["intensity"]
    rows: list[list[object]] = []
    for key, _, label in CHANNELS:
        if key not in intensity:
            continue
        c = intensity[key]
        name: object = label
        if c["verdict"] == WARN:
            parts = [f"**{label}** intensity is currently **WARN**."]
            if c["pct_below"] is not None:
                parts.append(
                    f"{c['pct_below']:.1f}% of tissue tiles are below the intensity floor."
                )
            if c["mean"] is not None and c["mean"] < c["floor"]:
                parts.append(
                    f"Mean intensity {c['mean']:.1f} is below the floor {int(c['floor'])}."
                )
            parts.append(f"WARN > {c['pct_warn']:g}% (advisory; no FAIL tier).")
            parts.append(_CHANNEL_HINTS[key])
            name = caveat(label, WARN, " ".join(parts))
        rows.append(
            [
                name,
                c["verdict"],
                f"{c['mean']:.1f}" if c["mean"] is not None else NA,
                f"{int(c['floor'])}",
                f"{c['pct_below']:.1f}%" if c["pct_below"] is not None else NA,
            ]
        )
    summary = []
    if rows and "overall" in intensity:
        overall = intensity["overall"]["verdict"]
        body = prose.OVERALL_INTENSITY_CAVEAT.format(status=overall)
        rows.append([caveat("Overall", overall, body), overall, DASH, DASH, DASH])
        summary = [len(rows) - 1]
    blocks: list[Block] = []
    if rows:
        blocks.append(
            status_table(
                [
                    "Channel",
                    "Status",
                    "Mean intensity",
                    "Intensity floor",
                    "Percentage of tissue tiles below threshold",
                ],
                rows,
                summary_rows=summary,
            )
        )
    channels = [intensity[key] for key, _, _ in CHANNELS if key in intensity]
    if rows and all(c["raw"] == "not_available" for c in channels):
        no_mask = g["mask"]["status"] == FAIL
        blocks.append(Text(prose.INTENSITY_ALL_NA_NO_MASK if no_mask else prose.INTENSITY_ALL_NA))
    return blocks


def _intensity_rule(g: Mapping[str, Any]) -> str:
    warns = [g["intensity"].get(key, {}).get("pct_warn") for key, _, _ in CHANNELS]

    def pct(value: float | None) -> str:
        return f"{value:.0f}%" if value is not None else "?"

    if warns[0] == warns[1] == warns[2]:
        return prose.INTENSITY_UNIFORM.format(dapi=pct(warns[0]))
    return prose.INTENSITY_PER_CHANNEL.format(
        dapi=pct(warns[0]), boundary=pct(warns[1]), intrna=pct(warns[2])
    )


def _snr_table(out: ImageQCOutputs, g: Mapping[str, Any]) -> list[Block]:
    if not out.snr:
        return [Text("*No SNR block in roi_qc_metrics.json: SNR was not computed in this run.*")]
    blocks: list[Block] = []
    components = out.snr.get("components")
    if not isinstance(components, dict):
        return blocks
    graded = g["snr"]["components"]
    rows: list[list[object]] = []
    for key in SNR_COMPONENTS:
        payload = components.get(key)
        if not isinstance(payload, dict):
            continue
        verdict = graded[key]["verdict"] or ""
        reason = graded[key]["reason"]
        method, description = _SNR_METHODS.get(
            str(payload.get("method", payload.get("method_primary", ""))), ("", "")
        )
        if not method and key == "SNR_roi_tx":
            method, description = _SNR_METHODS["roi_tx_target_vs_neg"]
        note = (f"{description} ({reason})" if description else reason) if reason else description
        label: object = _SNR_NAMES[key]
        if verdict in (WARN, FAIL):
            parts = [f"**{_SNR_NAMES[key]}** verdict is **{verdict}**."]
            if reason:
                parts.append(f"Reason: {reason}.")
            parts.append(_SNR_HINTS[key])
            label = caveat(_SNR_NAMES[key], verdict, " ".join(parts))
        rows.append([label, verdict, method, note])
    if rows:
        overall = g["snr"]["overall"]
        body = prose.OVERALL_SNR_CAVEAT.format(status=overall)
        rows.append([caveat("Overall", overall, body), overall, DASH, DASH])
        blocks.append(
            status_table(["Metric", "Status", "Method", "Note"], rows, summary_rows=[len(rows) - 1])
        )
    else:
        blocks.append(Text("*No SNR components in JSON (check SNR enabled and inputs).*"))
    quartile = components.get("SNR_image_roi_quartile_db") or {}
    skipped = (
        quartile.get("status") == "skipped" and quartile.get("reason") == "too_few_tissue_rois"
    )
    if skipped and g["mask"]["status"] == FAIL:
        blocks.append(Text(prose.QUARTILE_SKIPPED_NO_MASK))
    note = (components.get("SNR_roi_neg_spatial") or {}).get("report_note")
    if note:
        blocks.append(Text(f"> **Note:** {note}"))
    return blocks


def _slide_snr(g: Mapping[str, Any]) -> list[Block]:
    """The slide-level SNR rows, when the cell-feature matrix gave them."""
    slide = g["snr"]["slide"]
    if not slide:
        return []
    rows: list[list[object]] = []
    plummer = slide.get("SNR_slide_plummer")
    if plummer:
        rows.append(
            [
                "Slide SNR (pooled-mean log ratio)",
                plummer["verdict"],
                f"{plummer['value']:.3f}" if plummer["value"] is not None else NA,
                f"PASS >= {plummer['pass_min']:g}; WARN {plummer['warn_min']:g}-"
                f"{plummer['pass_min']:g}; FAIL < {plummer['warn_min']:g}",
            ]
        )
    spatialqm = slide.get("SNR_slide_spatialqm")
    if spatialqm:
        percent = spatialqm["field"] == "pct_genes_above_neg"
        unit = "%" if percent else ""
        value = spatialqm["value"]
        rows.append(
            [
                "Genes above negative controls (SpatialQM)"
                if percent
                else "Mean per-gene SNR (SpatialQM)",
                spatialqm["verdict"],
                f"{value:.1f}{unit}" if value is not None else NA,
                f"PASS >= {spatialqm['pass_min']:g}{unit}; WARN {spatialqm['warn_min']:g}-"
                f"{spatialqm['pass_min']:g}{unit}; FAIL < {spatialqm['warn_min']:g}{unit}",
            ]
        )
    return [
        Heading("Slide-level SNR", level=4),
        Text(prose.SLIDE_SNR_INTRO),
        status_table(["Metric", "Status", "Value", "Cutoffs"], rows),
    ]


def _section_3(
    out: ImageQCOutputs, g: Mapping[str, Any], pixel_size_um: float | None, fig: Any
) -> Section:
    roi = out.roi
    snr = g["cuts"]
    distribution = fig("roi_focus_distribution_tissue")
    if isinstance(distribution, Text):
        distribution = Text(prose.FOCUS_DISTRIBUTION_MISSING)
    concordance = fig("cross_section_concordance", 65)
    if isinstance(concordance, Text):
        concordance = Text(prose.CONCORDANCE_MISSING)
    snr_explanation = prose.S3_4_EXPLAIN.format(
        qs_warn=f"{float(snr['neg_spatial']['quadrant_spread_warn']):.1f}",
        qs_fail=f"{float(snr['neg_spatial']['quadrant_spread_fail']):.1f}",
        neg_warn=f"{100 * float(snr['roi_tx']['neg_pct_warn']):g}",
        neg_fail=f"{100 * float(snr['roi_tx']['neg_pct_fail']):g}",
        ratio_warn=f"{float(snr['roi_tx']['ratio_warn']):g}",
        ratio_fail=f"{float(snr['roi_tx']['ratio_fail']):g}",
        neg_vmax_pct=f"{100 * SNR_NEG_FRACTION_VMAX:g}",
        ratio_vmin=f"{SNR_RATIO_VMIN:g}",
        ratio_vmax=f"{SNR_RATIO_VMAX:g}",
    )
    intensity_explanation = "\n\n".join(
        [prose.S3_3_EXPLAIN_HEAD, _intensity_rule(g), prose.S3_3_EXPLAIN_TAIL]
    )
    return Section(
        "3. Tile-level metrics",
        [
            Section(
                "3.1 Tile grid summary",
                [
                    Text(prose.S3_1_INTRO),
                    explanation_callout(
                        _EXPLAIN,
                        prose.S3_1_EXPLAIN.format(min_coverage=_cut_pct(_min_coverage(g))),
                    ),
                    interpretation_callout(_HELP, prose.S3_1_HELP),
                    *_tile_tables(roi, g, pixel_size_um),
                ],
                anchor="sec-3-1",
            ),
            Section(
                "3.2 Focus score",
                [
                    explanation_callout(
                        _EXPLAIN,
                        prose.S3_2_EXPLAIN.format(
                            tile_coverage_pct=_cut_pct(MAJORITY_TISSUE_COVERAGE)
                        ),
                    ),
                    interpretation_callout(_HELP, prose.S3_2_HELP),
                    Heading("Summary", level=4),
                    *_focus_table(g),
                    *_focus_notes(roi, g),
                    Heading("Spatial focus-score map across the Xenium region", level=4),
                    Text(prose.S3_2_MAP),
                    fig("grid_roi_focus_heatmap"),
                    Heading("Focus score - DAPI intensity dependence", level=4),
                    Text(prose.S3_2_VS_INTENSITY),
                    fig("roi_focus_vs_intensity"),
                    Heading("Focus score distribution", level=4),
                    Text(
                        prose.S3_2_DISTRIBUTION.format(
                            tile_coverage_pct=_cut_pct(MAJORITY_TISSUE_COVERAGE)
                        )
                    ),
                    distribution,
                ],
                anchor="sec-3-2",
            ),
            Section(
                "3.3 Stain intensity",
                [
                    explanation_callout(_EXPLAIN, intensity_explanation),
                    interpretation_callout(_HELP, prose.S3_3_HELP),
                    Heading("Mask-independent stain p99 (mask-failure diagnostic)", level=4),
                    *_p99(roi, g),
                    Heading("Summary", level=4),
                    *_intensity_table(out, g),
                    Heading("Stain intensity: histograms and spatial heatmaps", level=4),
                    Text(prose.S3_3_FIGURE),
                    fig("intensity_assessment", 95),
                ],
                anchor="sec-3-3",
            ),
            Section(
                "3.4 Signal-to-Noise Ratio",
                [
                    Text(prose.S3_4_INTRO),
                    explanation_callout(_EXPLAIN, snr_explanation),
                    interpretation_callout(_HELP, prose.S3_4_HELP),
                    Heading("Summary", level=4),
                    *_snr_table(out, g),
                    *_slide_snr(g),
                    Heading("SNR Spatial Heatmap", level=4),
                    Text(prose.S3_4_HEATMAP_INTRO),
                    Text(prose.S3_4_HEATMAP_LEGEND),
                    fig("snr_heatmap"),
                    Heading(
                        "Image-derived quality vs transcript-derived quality (per-tile)", level=4
                    ),
                    Text(prose.S3_4_CONCORDANCE_INTRO),
                    Text(prose.S3_4_CONCORDANCE_LEGEND),
                    concordance,
                ],
                anchor="sec-3-4",
            ),
        ],
        anchor="sec-3",
    )


# -- Section 4 -------------------------------------------------------------------------


def _share(metric: Mapping[str, Any]) -> str:
    """``"x.xx% (n/total)"``, or the percentage alone without a count."""
    pct, count, total = metric["value"], metric["count"], metric["total"]
    if pct is None:
        return DASH
    if isinstance(count, int | float) and isinstance(total, int | float) and total > 0:
        return f"{pct:.2f}% ({int(count):,}/{int(total):,})"
    return f"{pct:.2f}%"


def _column(name: str) -> Text:
    return Text(f"`{name}`")


def _cell_tables(cells: Mapping[str, Any], g: Mapping[str, Any]) -> dict[str, list[Block]]:
    m = g["metrics"]
    columns = ["Metric", "Value", "Advisory", "Filtering column"]
    quality: list[list[object]] = [
        [
            "Percentage of cells with low nuclear texture",
            _share(m["low_nuclear_texture"]),
            m["low_nuclear_texture"]["verdict"],
            _column("is_low_nuclear_texture"),
        ]
    ]
    for _, _, label in CHANNELS:
        metric = m[f"low_intensity_{label}"]
        column = "mean_intensity" if label == "DAPI" else f"mean_intensity_{label}"
        quality.append(
            [
                f"Percentage of cells with low {label} intensity",
                _share(metric),
                metric["verdict"],
                _column(column),
            ]
        )
    dense = m["optically_dense"]
    quality.append(
        [
            "Percentage of cells in optically dense regions",
            _share(dense),
            dense["verdict"],
            _column("has_artifacts"),
        ]
    )
    inherited: list[list[object]] = [
        [
            "Blurry cells (GMM)",
            _share(m["blurry"]),
            m["blurry"]["verdict"],
            _column("is_blurred_gmm_2d_roi"),
        ]
    ]
    low_cov, n_low_cov = (
        cells.get("pct_cells_in_low_coverage_tiles"),
        cells.get("cells_in_low_coverage_tiles"),
    )
    if isinstance(low_cov, int | float) or isinstance(n_low_cov, int | float):
        share = {"value": low_cov, "count": n_low_cov, "total": cells["total_cells"]}
        inherited.append(
            ["Cells in low-coverage tiles", _share(share), DASH, _column("roi_tissue_coverage")]
        )
    fallback = (
        " — fallback method (no blurry-(GMM) signal; values equivalent to the low-nuclear "
        "texture row below)"
        if cells.get("cluster_blur_method", "is_blurred_gmm_2d_roi") == "is_low_nuclear_texture"
        else ""
    )
    blur_out, ccfs_out = m["blur_outlier"], m["ccfs_outlier"]
    bias: list[list[object]] = []
    if blur_out["worst"]:
        w = blur_out["worst"]
        value = (
            f"C{w['cluster']} ({float(w['pct_blurred']):.0f}% blurry cells (GMM), "
            f"n={int(w['n_cells']):,})"
        )
        bias.append(
            [
                "Worst tile-blurriness cluster outlier",
                value + fallback,
                WARN,
                _column("Cluster_kmeans10"),
            ]
        )
    else:
        bias.append(["Worst tile-blurriness cluster outlier", "no outliers" + fallback, PASS, DASH])
    if ccfs_out["worst"]:
        w = ccfs_out["worst"]
        value = (
            f"C{w['cluster']} ({float(w['pct_low_texture']):.0f}% low-texture, "
            f"n={int(w['n_cells']):,})"
        )
        bias.append(
            ["Worst low-nuclear texture cluster outlier", value, WARN, _column("Cluster_kmeans10")]
        )
    elif ccfs_out["verdict"] == PASS:
        bias.append(["Worst low-nuclear texture cluster outlier", "no outliers", PASS, DASH])
    return {
        "quality": [status_table(columns, quality, status_columns=("Advisory",))],
        "inherited": [status_table(columns, inherited, status_columns=("Advisory",))],
        "bias": [status_table(columns, bias, status_columns=("Advisory",))],
    }


def _clusters(cells: Mapping[str, Any], g: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = []
    overall = g["metrics"]["blurry"]
    if overall["value"] is not None:
        share = f"{overall['value']:.1f}%"
        body = prose.OVERALL_BLURRINESS_CAVEAT.format(pct=overall["value"], warn=overall["warn"])
        blocks.append(
            status_table(
                ["Overall blurriness (sample-wide)", "Status"],
                [[caveat(share, overall["verdict"], body), overall["verdict"]]],
            )
        )
    blur: Mapping[str, Any] = (
        cells["cluster_blur"] if isinstance(cells.get("cluster_blur"), dict) else {}
    )
    ccfs: Mapping[str, Any] = (
        cells["cluster_ccfs"] if isinstance(cells.get("cluster_ccfs"), dict) else {}
    )
    blur_out = cells.get("cluster_blur_outliers") or {}
    ccfs_out = cells.get("cluster_ccfs_outliers") or {}

    def n_cells(cluster: str) -> Any:
        b, c = blur.get(cluster), ccfs.get(cluster)
        return (b.get("n_cells") if isinstance(b, dict) else None) or (
            c.get("n_cells") if isinstance(c, dict) else None
        )

    def order(cluster: str) -> tuple[int, int, int]:
        n = n_cells(cluster)
        has = isinstance(n, int | float)
        return (0 if has else 1, -int(n) if has else 0, int(cluster))

    rows: list[list[object]] = []
    for cluster in sorted(set(blur) | set(ccfs), key=order):
        b = blur.get(cluster) if isinstance(blur.get(cluster), dict) else None
        c = ccfs.get(cluster) if isinstance(ccfs.get(cluster), dict) else None
        is_blur, is_ccfs = cluster in blur_out, cluster in ccfs_out
        label: object = f"C{cluster}"
        if is_blur or is_ccfs:
            if is_blur and is_ccfs:
                trigger = "high blurriness and low nuclear texture"
            else:
                trigger = "high blurriness" if is_blur else "low nuclear texture"
            label = caveat(
                f"C{cluster}", WARN, prose.CLUSTER_OUTLIER_CAVEAT.format(trigger=trigger)
            )
        n = (b or {}).get("n_cells") if b else (c or {}).get("n_cells")
        rows.append(
            [
                label,
                f"{int(n):,}" if isinstance(n, int | float) else DASH,
                f"{b['n_blurred']:,}" if b and "n_blurred" in b else DASH,
                f"{b['pct_blurred']:.1f}%" if b and "pct_blurred" in b else DASH,
                f"{float(c['pct_low_texture']):.1f}%" if c and "pct_low_texture" in c else DASH,
                f"{b['median_ccfs_dapi']:.3f}" if b and "median_ccfs_dapi" in b else DASH,
                WARN if is_blur or is_ccfs else DASH,
            ]
        )
    if rows:
        blocks.append(
            status_table(
                [
                    "Cluster",
                    "Cells",
                    "Blurry Cells",
                    "Percentage of blurry cells",
                    "Percentage of low-texture cells",
                    "Median nuclear texture",
                    "Status",
                ],
                rows,
            )
        )
    else:
        blocks.append(Text(prose.CLUSTERS_MISSING))
    return blocks


def _outlier_rule() -> str:
    """The cluster outlier explanation, stated from the constants evaluate applies."""
    return prose.S4_3_EXPLAIN.format(
        min_cells=CLUSTER_OUTLIER_MIN_CELLS,
        min_clusters=CLUSTER_OUTLIER_MIN_CLUSTERS,
        floor=f"{CLUSTER_OUTLIER_FLOOR_PCT:g}",
        mad_scale=f"{CLUSTER_OUTLIER_MAD_SCALE:g}",
        mad_z=f"{CLUSTER_OUTLIER_MAD_Z:g}",
    )


def _section_4(out: ImageQCOutputs, g: Mapping[str, Any], fig: Any) -> Section:
    cells = out.cells
    if cells is None:
        body: list[Block] = [
            Text(prose.S4_INTRO),
            Text(
                "*No cell-level image QC metrics for this run "
                "(expected for bundle-only / no cells path).*"
            ),
        ]
        return Section("4. Cell-level metrics", body, anchor="sec-4")
    m, cuts = g["metrics"], g["cuts"]
    floors = cuts["cell_floors"]
    explanation = prose.S4_1_EXPLAIN.format(
        ccfs_thr=cuts["ccfs_threshold"],
        nuc_warn=f"{m['low_nuclear_texture']['warn']:.0f}",
        nuc_fail=f"{m['low_nuclear_texture']['fail']:.0f}",
        int_warn=f"{m['low_intensity_DAPI']['warn']:.0f}",
        art_warn=f"{m['optically_dense']['warn']:.0f}",
        ic_dapi=floors["dapi"],
        ic_boundary=floors["boundary"],
        ic_intrna=floors["intrna"],
        tile_warn=f"{cuts['tile_intensity_warn_pct']:.0f}",
    )
    tables = _cell_tables(cells, g)
    supporting: list[Block] = [interpretation_callout(_HELP, prose.S4_6_HELP)]
    if "clusters_present" in cells:
        supporting.append(Text(f"**Clusters present:** {cells['clusters_present']}"))
    supporting += [
        Text("**Nuclear texture proportions by cluster**"),
        fig("nuclear_texture_proportions"),
        Text("**Tile-blurriness proportions by cluster (GMM)**"),
        fig("tile_blur_proportions_roi"),
        Text("**Per-cluster blurriness breakdown**"),
        *_clusters(cells, g),
    ]
    return Section(
        "4. Cell-level metrics",
        [
            Text(prose.S4_INTRO),
            Section(
                "4.1 Cell quality scores summary",
                [
                    Text(prose.S4_1_INTRO),
                    explanation_callout(_EXPLAIN, explanation),
                    interpretation_callout(_HELP, prose.S4_1_HELP),
                    *tables["quality"],
                ],
                anchor="sec-4-1",
            ),
            Section(
                "4.2 Cell quality (inherited from tile scores summary)",
                [
                    explanation_callout(
                        _EXPLAIN,
                        prose.S4_2_EXPLAIN.format(
                            min_coverage_fraction=f"{_min_coverage(g):g}",
                            tile_coverage_fraction=f"{MAJORITY_TISSUE_COVERAGE:g}",
                        ),
                    ),
                    interpretation_callout(_HELP, prose.S4_2_HELP),
                    *tables["inherited"],
                ],
                anchor="sec-4-2",
            ),
            Section(
                "4.3 Cell quality cluster bias summary",
                [
                    explanation_callout(_EXPLAIN, _outlier_rule()),
                    interpretation_callout(_HELP, prose.S4_3_HELP),
                    *tables["bias"],
                ],
                anchor="sec-4-3",
            ),
            Section(
                "4.4 Technical effects on transcript count",
                [
                    Text("Per-cell scatters of each quality metric against transcript count."),
                    interpretation_callout(_HELP, prose.S4_4_HELP),
                    Section(
                        "4.4.a Per-cell quality metric correlations",
                        [
                            Text(
                                "Spearman correlation matrix across nuclear texture "
                                "(`CCFS_DAPI`), focus score, DAPI / Boundary / IntRNA mean "
                                "intensity, and transcript counts."
                            ),
                            fig("intensity_transcript_correlation", 55),
                        ],
                        anchor="sec-4-4-a",
                    ),
                    Section(
                        "4.4.b Nuclear texture vs transcript count",
                        [
                            Text(
                                "Points are coloured by local 2D cell density (viridis: bright "
                                "yellow = many overlapping cells, dark purple = sparse outliers)."
                            ),
                            fig("nuclear_texture_vs_transcripts_log"),
                        ],
                        anchor="sec-4-4-b",
                    ),
                    Section(
                        "4.4.c Stain intensity vs transcript count",
                        [
                            Text("**DAPI mean intensity vs transcript count**"),
                            fig("dapi_intensity_vs_transcripts_log"),
                            Text("**Boundary mean intensity vs transcript count**"),
                            fig("boundary_intensity_vs_transcripts_log"),
                            Text("**IntRNA mean intensity vs transcript count**"),
                            fig("intrna_intensity_vs_transcripts_log"),
                        ],
                        anchor="sec-4-4-c",
                    ),
                    Section(
                        "4.4.d Focus score vs transcript count",
                        [
                            Text(
                                "Focus score is computed per tile; each cell inherits the focus "
                                "score of its tile. Points are coloured by GMM classification "
                                "(blue = in focus, red = blurry)."
                            ),
                            fig("gmm_focus_vs_transcripts"),
                        ],
                        anchor="sec-4-4-d",
                    ),
                ],
                anchor="sec-4-4",
            ),
            Section(
                "4.5 Spatial distribution of low-quality flagged cells",
                [
                    Text(
                        "Whole-sample maps marking cells flagged by low nuclear texture or tile "
                        "blurriness. Use these to see whether quality loss is spatially "
                        "clustered (physical optical issue) or scattered (baseline noise)."
                    ),
                    fig("cell_flagged_maps"),
                ],
                anchor="sec-4-5",
            ),
            Section("4.6 Cluster bias supporting figures", supporting, anchor="sec-4-6"),
        ],
        anchor="sec-4",
    )


# -- Section 5 and the page ------------------------------------------------------------


def _metadata(
    roi: Mapping[str, Any],
    bundle: str | None,
    outdir: str,
    time: datetime,
    versions: Mapping[str, VersionValue],
) -> Section:
    stamp = time.astimezone(UTC).strftime("%Y-%m-%d %H:%M %Z")
    xoa = roi.get("xoa_version")
    rows: list[list[object]] = [
        ["Report generated", stamp],
        [
            "Xenium bundle",
            Text(f"`{bundle}`") if bundle else "— (not given; pass --xenium-bundle-dir)",
        ],
        [
            "XOA version",
            str(xoa).split("-", 1)[-1] if xoa else "— (not recorded in the bundle)",
        ],
        ["Segmentation software", roi.get("segmentation_software") or DASH],
        ["Image QC output folder path", Text(f"`{outdir}`")],
        ["Software versions", versions_line(versions)],
    ]
    return Section(
        "5. Metadata",
        [
            status_table((), rows, status_columns=()),
            footer(),
        ],
        anchor="sec-5",
    )


def build(
    outputs: ImageQCOutputs,
    figures_dir: Path,
    pixel_size_um: float | None,
    sample_id: str,
    xenium_bundle: str | None,
    outdir: str,
    time: datetime,
    versions: Mapping[str, VersionValue],
    drawn: Set[str],
) -> list[Block]:
    """Return the report blocks for one sample, from the grading in *outputs*.

    *figures_dir* holds the ``figures/`` directory of the run. *pixel_size_um* converts
    tile and band sizes to µm; ``None`` shows them as unknown. *xenium_bundle*, *outdir*
    and the report *time* are shown as given in the metadata section, with the software
    *versions* that ``evaluate`` recorded. *drawn* is the set of files that the run's
    manifest lists; a figure outside it shows as not drawn. A failed analysis without a
    grading block gives the failure note alone.
    """

    def fig(name: str, width: int = FIGURE_WIDTH_PERCENT) -> Block:
        return output_figure(figures_dir, f"figures/{name}.png", width, drawn=drawn)

    blocks: list[Block] = []
    if outputs.failed:
        blocks += [
            Heading(f"⚠ Image QC FAILED — {sample_id}", level=2),
            Callout("fail", prose.ANALYSIS_FAILED.format(exit_code=outputs.exit_code)),
        ]
    grading = outputs.grading
    if grading is None:
        if not outputs.failed:
            raise KeyError(f"{ROI_METRICS_FILE} has no grading block")
        return blocks
    return blocks + [
        Section("1. At-a-glance Sample Health", _at_a_glance(grading), anchor="sec-1"),
        _section_2(outputs.roi, grading, pixel_size_um, fig),
        _section_3(outputs, grading, pixel_size_um, fig),
        _section_4(outputs, grading, fig),
        _metadata(outputs.roi, xenium_bundle, outdir, time, versions),
    ]


def report(
    outdir: str | Path,
    xenium_bundle_dir: str | Path | None = None,
    sample_id: str | None = None,
    full_outputs: bool = False,
) -> Path:
    """Write the HTML report of the image QC outputs in *outdir* there.

    The report shows the verdicts in the ``grading`` block that ``evaluate`` wrote. The
    pixel size comes from the bundle's ``experiment.xenium``. *sample_id* defaults to
    the one in the status file that ``evaluate`` wrote, else to the name of
    *xenium_bundle_dir*. The metadata names the bundle and *outdir*, not their paths. With
    *full_outputs*, the MultiQC files of the grading (:func:`savier.multiqc.write_multiqc_files`)
    are written next to the report, except for a failed analysis. The report embeds the
    figures that the run's manifest lists; a failed run has none. Returns the report path.

    Raises:
        KeyError: If the outputs of a completed analysis have no ``grading`` block.
        SavierError: If there is no sample id (see :func:`savier.report.report_sample_id`),
            or if the grading block has another schema version
            (:func:`savier.report.check_grading_schema`).
        SavierError: If the outputs have no versions file of this analysis
            (:func:`savier.report.versions.read_versions`), if a completed analysis has
            no manifest, or if the manifest lists a figure that is missing.
    """
    outdir = Path(outdir)
    outputs = load_outputs(outdir)
    manifest = read_manifest(outdir, IMAGEQC_MANIFEST_FILE)
    if manifest is None and not outputs.failed:
        raise SavierError(
            f"{outdir / IMAGEQC_MANIFEST_FILE} is missing: the analysis did not finish"
        )
    drawn = manifest.files if manifest is not None else frozenset()
    if outputs.grading is not None:
        source = outdir / (STATUS_FILE if outputs.failed else ROI_METRICS_FILE)
        check_grading_schema(outputs.grading, SCHEMA_VERSION, source)
    sample_id = report_sample_id(sample_id, outputs.sample_id, xenium_bundle_dir)
    bundle = Path(xenium_bundle_dir).name if xenium_bundle_dir is not None else None
    pixel_size = read_xenium_pixel_size_um(xenium_bundle_dir) if xenium_bundle_dir else None
    time = report_time()
    versions = read_versions(outdir, VERSIONS_STEP)
    blocks = build(
        outputs, outdir, pixel_size, sample_id, bundle, outdir.name, time, versions, drawn
    )
    grading = None if outputs.failed or not full_outputs else outputs.grading
    return write_report(
        TITLE,
        blocks,
        outdir / REPORT_FILE,
        sample_id=sample_id,
        time=time,
        multiqc=("imageqc", grading),
    )
