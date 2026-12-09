"""The molecule QC report.

:func:`build` turns the metrics of :func:`savier.moleculeqc.evaluate.evaluate` and their
``grading`` block into report blocks. :func:`report` reads the metrics from an output
directory and writes ``molecule_qc_report.html`` there.

The verdicts, the cut-offs and the codeword lists come from the grading; the report
reads no threshold file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from savier.exceptions import SavierError
from savier.layout import (
    MOLECULEQC_MANIFEST_FILE,
    MOLECULEQC_METRICS_FILE,
    VERSIONS_FILE,
    read_manifest,
)
from savier.moleculeqc.grading import SCHEMA_VERSION
from savier.moleculeqc.layout import (
    VERSIONS_STEP,
)
from savier.report import (
    Block,
    Code,
    Section,
    Table,
    Tabs,
    Text,
    check_grading_schema,
    footer,
    report_sample_id,
    report_time,
    write_report,
)
from savier.report.figures import output_figure
from savier.report.sections import (
    DASH,
    explanation_callout,
    interpretation_callout,
    section_link,
)
from savier.report.status import caveat, status_table
from savier.report.versions import (
    NON_GENE_PREFIXES,
    VersionValue,
    read_versions,
    versions_line,
)
from savier.stats import percent
from savier.verdicts import FAIL, NOT_AVAILABLE, WARN

__all__ = ["REPORT_FILE", "build", "report"]

#: The report file that :func:`report` writes next to the metrics file.
REPORT_FILE = "molecule_qc_report.html"

TITLE = "Xenium Molecule QC Report"


_EXPLAIN = "📖 Metric explanation"
_HELP = "💡 Interpretation help"
_INFORMATIONAL = "metric is informational only"
_S1_EXPLAIN = (
    "QC results consolidated at sample level. One row per granularity (sample / field of view "
    "(FoV) / feature / cell), each carrying the worst sub-verdict from the corresponding "
    "section.\n"
    "\n"
    "- **Sample-level** — molecule yield, sample-wide quality value (QV), decoded gene "
    "fraction, unassigned codewords, negative control probes (see [Section 2](#sec-2)).\n"
    "- **FoV-level** — per-FoV outlier detection within sample (see [Section 3](#sec-3)).\n"
    "- **Feature-level** — gene-vs-control molecule-count separation (see [Section "
    "4](#sec-4)).\n"
    "- **Cell-level** — segmentation quality, nucleus-to-cell area ratio, nucleus RNA "
    "fraction, cell size (see [Section 5](#sec-5)). Most cell-level signals are advisory (PASS "
    "/ WARN only): they flag cells for review rather than driving sample-level filtering. The "
    "exception is cells with no in-plane nucleus, which can reach FAIL at a high enough "
    "fraction.\n"
)

_S2_1_EXPLAIN = (
    "Counts and thresholds for the loaded transcripts and segmented cells.\n"
    "\n"
    "**Total molecules** is the count of decoded transcripts in `transcripts.parquet`.\n"
    "\n"
    "**Total cells** comes from the segmentation in `cells.parquet`.\n"
    "\n"
    "**Min molecules per cell** and **min genes per cell** are noise-derived per-cell filters: "
    "cells below these thresholds are likely segmentation artefacts.\n"
    "\n"
    "**Median molecules / genes per cell** are sample-wide aggregates; the typical cell should "
    "sit well above the corresponding minimum. They carry an advisory PASS/WARN flag (never "
    "FAIL): PASS when the median sits at or above the molecules- and genes-per-cell floor "
    "shown in the Cutoffs column, WARN below. A low median usually reflects panel size or "
    "panel/tissue compatibility; these are the first things to check when the flag reads "
    "WARN.\n"
)

_S2_2_EXPLAIN = (
    "Every decoded molecule is classified into one of several codeword categories.\n"
    "\n"
    "**Decoded gene** molecules are the real gene assignments.\n"
    "\n"
    "**Unassigned codeword** molecules failed to match any feature — typically background, "
    "imperfect tissue permeabilization, or probe leakage.\n"
    "\n"
    "**Negative control probe** and **negative control codeword** are deliberate non-gene "
    "controls used to estimate background.\n"
    "\n"
    "**Deprecated codeword** are panel-version artefacts.\n"
)

_S2_2_HELP = (
    "A high-quality experiment has:\n"
    "\n"
    "- Low percentage of unassigned molecules (≤ {unassigned_max} %)\n"
    "- Minimal negative-control molecules (≤ {negative_probe_max} %)\n"
    "\n"
    "Higher unassigned or negative-control fractions point to imperfect permeabilization, "
    "probe leakage, or low-quality regions.\n"
    "\n"
    "**Missing categories** (e.g. panels without `Negative Control Probe`) render as `N/A` "
    "rows rather than failing the report; the [Section 1](#sec-1) Decoded fraction row "
    "degrades to N/A in that case rather than asserting on a partial taxonomy.\n"
)

_S2_3_EXPLAIN = (
    "Every decoded molecule has a per-molecule **quality value (QV)** — a Phred-style "
    "confidence score from the decoder. QV measures how cleanly the observed optical signal "
    "matches the assigned codeword vs alternatives. QV > 20 is the standard “high confidence” "
    "threshold (~99% probability the call is correct). Modern Xenium chemistry caps QV at 40, "
    "so most high-confidence molecules pile up at the right-hand end (QV = 40). What matters "
    "for QC is the low-QV **left tail**: molecules below QV = 20 are lower-confidence calls, "
    "so a heavier left tail means worse quality.\n"
)

_S2_3_HELP = (
    "**How to read the violin plot:**\n"
    "\n"
    "- One violin per codeword category, stacked top to bottom\n"
    "- Thickness at each QV = density of molecules at that QV in that category\n"
    "- Box plot inside shows median, quartiles, and outliers\n"
    "- Good pattern: gene categories sit well to the right of QV = 20; control categories "
    "typically don’t\n"
    "\n"
    "**Warning signs:** gene-category violins centred to the left of QV = 20, large bulges of "
    "mass left of QV = 20, or unusual bimodality.\n"
)

_S2_4_EXPLAIN = (
    "**Noise bound** — the minimum number of molecules a gene needs to count as real signal "
    "rather than background. Genes at or below it are dropped from downstream analysis.\n"
    "\n"
    "It’s set from the **negative controls**, the features whose names start with "
    "{prefixes} in any case (`savier run` gives image QC the same set). They match "
    "no gene, so their molecules are pure noise: take each control’s molecule count and "
    "put the threshold at "
    "about the 99th percentile of that control distribution (in log10: the mean plus 2.33 "
    "median absolute deviations). A gene must exceed almost all negative-control counts to be "
    "retained.\n"
    "\n"
    "One value per sample, applied to every gene.\n"
)

_S3_1_EXPLAIN = (
    "**Field of view (FoV)** — the rectangular imaging tile the Xenium instrument captures in "
    "one shot. The instrument images the slide as a grid of adjacent tiles, moving the stage "
    "between exposures so the tiles together cover the full slide surface. FoVs divide the "
    "slide across its **surface (the X-Y plane), not through its depth**. Each is addressed by "
    "a row-letter / column-number coordinate (e.g. `AD14`, `AB17`), and a typical sample "
    "carries dozens to hundreds. Because each tile is imaged separately, a problem confined to "
    "one region — a fold or tear, an out-of-focus tile, a patch of high background — shows up "
    "in that FoV’s metrics without dragging down the sample-wide numbers.\n"
    "\n"
    "For each FoV with at least {n_gate} decoded molecules, this table reports:\n"
    "\n"
    "- `n_molecules` — total decoded molecules in this FoV\n"
    "- `mean_qv` — mean quality value of those molecules\n"
    "- `pct_above_qv20` — fraction with QV > 20 (the high-confidence threshold)\n"
    "- `dev_z` — how far this FoV’s `pct_above_qv20` sits from the sample’s median, in "
    "standard deviations of the per-FoV distribution (0 = typical for this sample; more "
    "negative = worse; below −{z_warn} is flagged)\n"
    "- `Status` — PASS if `dev_z ≥ -{z_warn}`; WARN if `-{z_fail} ≤ dev_z < -{z_warn}`; FAIL "
    "if `dev_z < -{z_fail}`; N/A if `n_molecules < {n_gate}`\n"
    "- `% unassigned` — fraction of this FoV’s transcripts that segmentation did not assign to "
    "any cell\n"
    "- `Molecule dev_z` — how far this FoV’s molecule count sits from the sample’s median, "
    "same within-sample standard-deviation scale as `dev_z`\n"
    "- `Density status` — the molecule-count equivalent of `Status`: flags FoVs carrying far "
    "fewer molecules than their neighbours (regional tissue damage, folds, detachment)\n"
    "\n"
    "Only low outliers flag, for both quality and density. FoVs with fewer than {n_gate} "
    "molecules are N/A — small FoVs at slide edges or partial tissue give noisy estimates.\n"
)

_S3_1_HELP = (
    "This table compares each FoV within the same sample. `pct_above_qv20` is tissue-dependent "
    "— typically lower in brain and liver, higher in pancreas — so an absolute floor would "
    "mark normal brain or liver as failing. Flagging FoVs relative to the sample’s own per-FoV "
    "median, rather than a fixed cutoff, removes the tissue dependence: an outlier is defined "
    "by its distance from the other FoVs in the same sample.\n"
    "\n"
    "- The table is sorted by deviation, with the worst FoVs at the top.\n"
    "- Cross-check with the image QC report’s focus score: a blurry tile there often appears "
    "here as a low-`pct_above_qv20` outlier — same physical defect, two different signals.\n"
    "- Cross-check with the QV by FoV boxplot in [Section 3.2](#sec-3-2): the outlier FoV’s QV "
    "distribution should sit visibly below the rest.\n"
    "- An outlier FoV is a region to consider excluding from downstream spatial analysis, not "
    "a reason to discard the whole sample.\n"
    "\n"
    "If the field-of-view row in [Section 1](#sec-1) reads PASS but sample quality still "
    "appears low, check sample-wide molecule quality ([Section 2.3](#sec-2-3)): a uniformly "
    "low `pct_above_qv20` reflects the tissue baseline rather than a single-FoV defect.\n"
)

_S3_2_HELP = (
    "**How to read FoV quality:**\n"
    "\n"
    "- One violin per FoV, showing the QV distribution of its gene molecules only (control "
    "codewords are excluded).\n"
    "- Per-FoV verdicts (PASS / WARN / FAIL) are reported in the [Section 3.1](#sec-3-1) "
    "table, sorted worst-first. The verdict is a within-sample relative flag: it marks FoVs "
    "whose fraction of high-QV molecules is unusually low relative to the rest of the same "
    "sample, so a flagged FoV in an otherwise strong sample is a relative outlier rather than "
    "an absolute failure.\n"
    "- A flagged FoV’s distribution sits to the left (lower QV) of the others. Such FoVs "
    "warrant inspection before exclusion from secondary analysis.\n"
    "\n"
    "**Warning signs:** several FoVs whose distributions sit well left of QV = 20, or a wide "
    "spread in per-FoV QV.\n"
)

_S4_1_EXPLAIN = (
    "For each feature (gene or codeword), the total number of decoded molecules across the "
    "sample. This distinguishes informative genes (above the noise bound from [Section "
    "2.4](#sec-2-4)) from features indistinguishable from background.\n"
    "\n"
    "**Important note:** the noise bound is calculated from negative-control features only, "
    "but the plot shows all features (gene, genomic, negative-control, deprecated).\n"
)

_S4_1_HELP = (
    "**How to read the plot:**\n"
    "\n"
    "- X-axis: number of molecules per feature (log scale)\n"
    "- Y-axis: smoothed density of features at each molecule count (kernel density estimate)\n"
    "- Different colours: gene vs non-gene categories\n"
    "- Gray dashed line: noise bound from [Section 2.4](#sec-2-4)\n"
    "- Good pattern: clear bimodal separation, most genes above the noise bound.\n"
    "\n"
    "**Problem signs:** uniform distribution, unclear separation, or many genes below the "
    "noise line — suggests poor signal-to-noise.\n"
)

_S4_2_EXPLAIN = (
    "For each gene, the fraction of its decoded transcripts that segmentation did not assign "
    'to any cell (`cell_id == "UNASSIGNED"`). The sample-wide rate is the row “Transcripts '
    "not assigned to a cell” in [Section 2](#sec-2); this plot breaks it down across genes. "
    "The dashed line marks the sample-wide rate.\n"
    "\n"
    "This is the segmentation cell-assignment rate, not the decoding “Unassigned codeword” "
    "metric in [Section 2.2](#sec-2-2) — the two measure different stages and differ by orders "
    "of magnitude.\n"
    "\n"
    "The sample-wide rate is **advisory**: PASS up to {pass_max:g}%, WARN above, never FAIL. "
    "It is strongly tissue-driven: tissues with abundant extracellular or low-density "
    "transcript signal sit much higher than dense epithelial tissue, and across the "
    "deduplicated calibration cohort the rate reaches ~39% at the 95th percentile for "
    "biological reasons. A WARN gives context for this tissue; on its own it does not show "
    "a segmentation failure.\n"
    "\n"
    "Genes with fewer than {per_gene_min_count} observed molecules are dropped (too sparse for "
    "a stable fraction).\n"
)

_S4_2_HELP = (
    "- An even spread, with most genes clustered near the sample-wide line, points to a "
    "uniform process (e.g. permeabilisation or diffusion affecting all transcripts).\n"
    "- A long tail of genes far above the line points to specific genes leaking out of cells, "
    "which can be genuine extracellular biology or a probe issue.\n"
    "- Inspect the high-unassigned genes before acting — some will be biologically real.\n"
)

_S5_EXPLAIN = (
    "The summary table above reports one advisory verdict per cell-level metric (PASS / WARN, "
    "plus a FAIL tier for cells with no in-plane nucleus). The metrics:\n"
    "\n"
    "- **Cell yield** — the total number of segmented cells. A small biopsy or partial tissue "
    "section can legitimately fall below the ~{cell_yield_k}k WARN floor, so treat it as "
    "advisory and read it against your tissue area.\n"
    "- **Median cell size (µm²)** — the typical segmented cell area. Too small suggests "
    "under-detection; too large suggests merged cells.\n"
    "- **Nucleus RNA fraction** — the median share of a cell’s assigned transcripts that "
    "overlap its nucleus, and the % of cells above 0.6.\n"
    "- **Nucleus-to-cell area ratio** — the median ratio across cells, and the % of cells "
    "above 0.8. Flags over- or under-segmentation of nuclei relative to whole cells.\n"
    "- **Cells with no in-plane nucleus** — % of cells that carry transcripts but have no "
    "nucleus in this section’s image plane. In thin 2D sections the nucleus often sits in an "
    "adjacent plane, so a nonzero fraction is expected; a high fraction, with those cells "
    "carrying few molecules, points to sectioning geometry rather than a segmentation fault.\n"
    "- **Median molecules per cell** — the typical decoded-molecule count per cell.\n"
    "- **Median genes per cell** — the typical number of distinct genes detected per cell.\n"
    "- **Cells segmented by stain** — % of cells whose boundary was drawn from a "
    "membrane/boundary stain rather than by expanding outward from the nucleus (“nucleus "
    "expansion”). Higher is better; PASS at ≥ {stain_pass_min}% when stain segmentation was "
    "used. A nucleus-expansion run reports 0% and is shown as informational.\n"
    "\n"
    "Cell size, nucleus RNA fraction, nucleus-to-cell ratio, molecules per cell and genes per "
    "cell each have a distribution plot in the subsections below, with its own explanation and "
    "reading guide. Cell yield, cells with no in-plane nucleus, and cells segmented by stain "
    "appear only in the table above.\n"
)

_S5_1_EXPLAIN = (
    "Each cell’s segmented area (µm²), one value per cell. The figure overlays vertical lines "
    "at the sample mean and median.\n"
)

_S5_1_HELP = (
    "The distribution is typically log-normal in shape, with a typical body of 50–500 µm² in "
    "many tissues. Tails on either side carry diagnostic signal:\n"
    "\n"
    "- Very small cells (left tail) may be segmentation artefacts — incomplete cell "
    "boundaries.\n"
    "- Very large cells (right tail) may be merged-cell artefacts — over-segmentation.\n"
    "\n"
    "Cross-check with the image QC report’s Cell-level metrics section if outliers are "
    "abundant — they may indicate upstream segmentation issues.\n"
)

_S5_2_EXPLAIN = (
    "For each cell, the fraction of its assigned transcripts that fall within the nucleus "
    "(over cells with at least one assigned transcript).\n"
)

_S5_2_HELP = (
    "Most mRNA is cytoplasmic, so the nuclear fraction is expected to be relatively low — "
    "typically 0.1–0.4. Deviations from that range have specific meanings:\n"
    "\n"
    "- Very high nuclear fractions (> 0.6) may indicate segmentation issues — nuclei "
    "boundaries too generous, or cytoplasm under-segmented.\n"
    "- Very low nuclear fractions (< {fraction_pass_min:g}) may suggest poor nuclear detection.\n"
    "\n"
    "Tissue-type variation is real: lymphocytes and other small cells have proportionally more "
    "nuclear RNA than large epithelial cells.\n"
)

_S5_3_EXPLAIN = (
    "Each cell’s nucleus area divided by its total cell area. The figure shows the full "
    "per-cell distribution; the summary table above carries the per-sample median.\n"
)

_S5_3_HELP = (
    "A consistent ratio across cells indicates clean separation between nuclei and cytoplasm. "
    "The expected range is roughly 10–40 % of cell area, with the upper end common in tissues "
    "with small cells (brain neurons, lymphocytes, lung epithelium).\n"
    "\n"
    "- Ratios > 0.8 suggest over-segmentation of nuclei or under-segmentation of cells.\n"
    "- Ratios < 0.05 suggest under-segmentation of nuclei or over-segmentation of cells.\n"
    "\n"
    "**Tissue-type caveat** — smaller cells have inherently higher nucleus-to-cell area ratios "
    "for biological reasons, not segmentation artefact. Cross-check with [Section "
    "5.1](#sec-5-1) cell size distribution before flagging this as a quality issue.\n"
)

_S5_4_EXPLAIN = (
    "Total decoded molecules per cell (summed across all genes). The histogram is log-scale.\n"
    "\n"
    "The grey dashed line is the **minimum-molecules-per-cell threshold** (also reported in "
    "[Section 2.1](#sec-2-1)), derived from this sample’s own distribution: in log10 counts, "
    "find the peak (mode) where most cells sit, measure how far the 99th percentile lies above "
    "that peak, and place the threshold the same distance *below* the peak — floored at 10 "
    "molecules. Cells to the left of the line carry far fewer molecules than the healthy-cell "
    "peak and are likely segmentation artefacts or debris.\n"
)

_S5_4_HELP = (
    "Distribution patterns to look for:\n"
    "\n"
    "- **Single peak** (good): one clear peak of healthy cells with hundreds to thousands of "
    "molecules.\n"
    "- **Two peaks** (warning): a main peak of healthy cells plus a left peak of "
    "poorly-segmented “cells” with very few molecules. Indicates segmentation issues requiring "
    "refinement.\n"
    "\n"
    "Concerns:\n"
    "\n"
    "- Broad distributions without clear peaks → poor segmentation.\n"
    "- Many cells with < 10 molecules → likely artefacts dominate the population.\n"
    "- No clear high-confidence cell population.\n"
)

_S5_5_EXPLAIN = (
    "Number of distinct genes with at least one detected molecule in the cell. Log-scale "
    "histogram.\n"
    "\n"
    "The grey dashed line is the **minimum-genes-per-cell threshold** (also reported in "
    "[Section 2.1](#sec-2-1)), derived the same way as the molecules threshold in [Section "
    "5.4](#sec-5-4): from the peak of this sample’s log10 gene-count distribution, reflected "
    "below the peak by the mode-to-99th-percentile distance, floored at 10 genes. Cells to the "
    "left of the line detect very few genes and are likely artefacts.\n"
)

_S5_5_HELP = (
    "This view complements [Section 5.4](#sec-5-4) (molecules per cell): a cell can have many "
    "molecules but few genes (over-expressed transcript on a small panel) or vice versa.\n"
    "\n"
    "- High-quality cells detect hundreds of different genes (50–500+ depending on panel).\n"
    "- Low-quality cells detect very few genes (< 10–20), often segmentation artefacts.\n"
    "- Biological variation is real: different cell types naturally express different numbers "
    "of genes — a small population of cells with low gene counts may be a real biological "
    "signal.\n"
    "\n"
    "Concerns:\n"
    "\n"
    "- Most cells detecting < 20 genes → poor sensitivity.\n"
    "- Very broad distribution without a clear peak → segmentation issues.\n"
    "- Large population of cells with < 5 genes → extensive artefacts.\n"
)


_S3_INTRO = (
    "Metrics partitioned by field of view (imaging tile). Each FoV is imaged and decoded "
    "independently, so a localised defect (out-of-focus tile, dirty optic, illumination "
    "dropout) shows up here without dragging down the sample-wide numbers.\n"
)

_S4_INTRO = (
    "Metrics partitioned by feature (gene or codeword). The noise-bound *threshold* itself is "
    "sample-level and lives in [Section 2.4](#sec-2-4); this section is the *distribution* of "
    "molecule counts across features.\n"
)

_S5_INTRO = (
    "Per-cell metrics derived from the segmentation in `cells.parquet` and the feature-by-cell "
    "count matrix in `cell_feature_matrix.h5`. Most verdicts in this section are **advisory "
    "(PASS / WARN only)** — candidates for review, not sample-level filtering decisions. Cells "
    "with no in-plane nucleus is the exception: a high fraction (above {no_nucleus_fail}%) "
    "reaches FAIL, because it points to a segmentation problem rather than the usual "
    "thin-section z-plane effect.\n"
)


@dataclass(frozen=True)
class _Row:
    """One row of a section summary: the cells of the summary tables and the §1 caveats."""

    metric: str
    status: str
    value: str
    cutoffs: str
    anchor: str

    @property
    def link(self) -> Text:
        return section_link(self.anchor)


def _count(value: Any) -> str:
    """Integers with thousands separators, floats to three places, ``None`` as a dash."""
    if value is None:
        return DASH
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.3f}"
    return str(value)


def _sample_rows(g: Mapping[str, Any]) -> list[_Row]:
    rows = []
    y = g["total_molecules"]
    rows.append(
        _Row(
            "Molecule yield",
            y["verdict"],
            _count(y["value"]),
            f"PASS ≥ {int(y['pass_min']):,}; WARN ≥ {int(y['warn_min']):,}",
            "sec-2-1",
        )
    )
    q = g["pct_molecules_above_qv20"]
    rows.append(
        _Row(
            "Molecule quality",
            q["verdict"],
            f"{q['value']:.1f}% above QV 20" if q["value"] is not None else DASH,
            f"PASS ≥ {q['pass_min']:.0f}%; WARN ≥ {q['warn_min']:.0f}%",
            "sec-2-3",
        )
    )
    combined = g["decoded_gene_combined"]
    if combined["total"] > 0:
        rows.append(
            _Row(
                combined["label"],
                combined["verdict"],
                f"{combined['value']:.2f}%" if combined["value"] is not None else DASH,
                f"PASS ≥ {combined['pass_min']:.0f}%; WARN ≥ {combined['warn_min']:.0f}%",
                "sec-2-2",
            )
        )
    for name in ("unassigned_codeword", "negative_control_probe"):
        c = g[name]
        rows.append(
            _Row(
                c["label"],
                c["verdict"],
                f"{c['value']:.3f}%" if c["value"] is not None else DASH,
                f"PASS ≤ {c['pass_max']:.0f}%; WARN ≤ {c['warn_max']:.0f}%",
                "sec-2-2",
            )
        )
    a = g["pct_unassigned_to_cell"]
    rows.append(
        _Row(
            "Transcripts not assigned to a cell",
            a["verdict"],
            f"{a['value']:.1f}%" if a["value"] is not None else DASH,
            f"PASS ≤ {a['pass_max']:.0f}%; WARN > {a['pass_max']:.0f}% (advisory, no FAIL)",
            "sec-4-1",
        )
    )
    f = g["pct_genes_filtered"]
    rows.append(
        _Row(
            "% genes filtered out (noise)",
            f["verdict"],
            (
                f"{f['value']:.1f}%  ({f['filtered']:,} of {f['total']:,} genes)"
                if f["value"] is not None
                else DASH
            ),
            f"PASS ≤ {f['pass_max']:.0f}%; WARN ≤ {f['warn_max']:.0f}%",
            "sec-2-4",
        )
    )
    d = g["nuclear_transcripts_per_100um2"]
    rows.append(
        _Row(
            "Nuclear transcripts per 100 µm²",
            d["verdict"],
            f"{d['value']:.1f}" if d["value"] is not None else DASH,
            f"PASS ≥ {d['pass_min']:.0f}; WARN ≥ {d['warn_min']:.0f}",
            "sec-2",
        )
    )
    e = g["pct_cells_zero_transcripts"]
    rows.append(
        _Row(
            "Cells with zero transcripts",
            e["verdict"],
            f"{e['value']:.2f}%" if e["value"] is not None else DASH,
            f"PASS ≤ {e['pass_max']:.0f}%; WARN {e['pass_max']:.0f}-{e['warn_max']:.0f}%; "
            f"FAIL > {e['warn_max']:.0f}%",
            "sec-2",
        )
    )
    return rows


def _fov_rows(g: Mapping[str, Any]) -> list[_Row]:
    c = g["fov_consistency"]
    if c["value"] is None:
        value = "Single FoV — consistency not computable" if c["eligible"] == 1 else DASH
    else:
        value = (
            f"{c['fail_count']} FAIL + {c['warn_count']} WARN of {c['eligible']} eligible "
            f"({c['value']:.1f}% / {c['pct_warn']:.1f}%)"
        )
    warn, fail = c["sample_pct_fail_warn"], c["sample_pct_fail_fail"]
    d = g["fov_density_dropouts"]
    density = (
        DASH
        if d["value"] is None
        else f"{d['dropout_count']} of {d['eligible']} eligible FoVs ({d['value']:.1f}%)"
    )
    return [
        _Row(
            "FoV consistency",
            c["verdict"],
            value,
            f"PASS ≤ {warn:.0f} % FAIL; WARN > {warn:.0f} %; FAIL > {fail:.0f} %",
            "sec-3-1",
        ),
        _Row(
            "FoV molecule-density dropouts",
            d["verdict"],
            density,
            f"PASS ≤ {d['pass_max']:.0f}% (provisional)",
            "sec-3-1",
        ),
    ]


def _feature_rows(m: Mapping[str, Any], g: Mapping[str, Any]) -> list[_Row]:
    s = g["gene_vs_control_shift"]
    ratio = s["value"]
    if ratio is None:
        value = DASH
    else:
        close = "" if s["verdict"] != WARN else " — gene/ctrl too close"
        value = f"log2 ratio = {ratio:.2f}  ({2**ratio:.1f}× separation{close})"
    cut = s["pass_min"]
    rows = [
        _Row(
            "Gene vs control molecule-count shift",
            s["verdict"],
            value,
            f"PASS ≥ {cut:.1f}  (genes ≥ {2**cut:.0f}× median count of controls)",
            "sec-4-1",
        )
    ]
    for key, label in (
        ("median_molecules_per_gene_feature", "Median molecules per gene feature"),
        (
            "median_molecules_per_control_feature",
            "Median molecules per control feature",
        ),
    ):
        if m[key] is not None:
            rows.append(_Row(label, DASH, f"{m[key]:,.1f}", _INFORMATIONAL, "sec-4-1"))
    cv = m["transcript_assignment"]["unassigned_per_gene_cv"]
    if cv is not None:
        rows.append(
            _Row(
                "Per-gene unassigned-to-cell spread (CV)",
                DASH,
                f"{cv:.2f}",
                _INFORMATIONAL,
                "sec-4-1",
            )
        )
    return rows


def _cell_rows(m: Mapping[str, Any], g: Mapping[str, Any]) -> list[_Row]:
    y = g["cell_yield"]
    rows = [
        _Row(
            "Cell yield",
            y["verdict"],
            f"{y['value']:,} cells" if y["value"] is not None else DASH,
            f"PASS if ≥ {int(y['warn_below']):,}; WARN below (tissue-area dependent)",
            "sec-5-1",
        )
    ]

    def band(name: str, label: str, digits: int, anchor: str, unit: str = "") -> None:
        b = g[name]
        if b["value"] is not None:
            low, high = (f"{b[k]:.{min(digits, 2)}f}" for k in ("pass_min", "pass_max"))
            value = f"{b['value']:.{digits}f}"
            rows.append(_Row(label, b["verdict"], value, f"PASS [{low}, {high}]{unit}", anchor))

    def tail(name: str, label: str, anchor: str) -> None:
        t = g[name]
        if t["value"] is not None:
            cut = f"PASS ≤ {t['pass_max']:.0f}%"
            rows.append(_Row(label, t["verdict"], f"{t['value']:.2f}%", cut, anchor))

    band("nucleus_to_cell_median", "Median nucleus/cell area ratio", 3, "sec-5-3")
    tail(
        "nucleus_to_cell_pct_above_80",
        "% cells with nucleus/cell ratio > 0.8",
        "sec-5-3",
    )
    band("nucleus_fraction_median", "Median nucleus RNA fraction", 3, "sec-5-2")
    tail(
        "nucleus_fraction_pct_above_60",
        "% cells with nucleus RNA fraction > 0.6",
        "sec-5-2",
    )
    band("median_cell_size", "Median cell size (µm²)", 0, "sec-5-1", " µm²")

    n = g["pct_cells_no_nucleus"]
    if n["value"] is not None:
        cut = (
            f"PASS ≤ {n['pass_max']:.0f}%, WARN {n['pass_max']:.0f}-{n['warn_max']:.0f}%, "
            f"FAIL > {n['warn_max']:.0f}%"
        )
        rows.append(
            _Row(
                "Cells with no in-plane nucleus",
                n["verdict"],
                f"{n['value']:.1f}%",
                cut,
                "sec-5-2",
            )
        )

    for key, floor, label, anchor in (
        (
            "median_molecules_per_cell",
            "min_molecules_per_cell",
            "Median molecules per cell",
            "sec-5-4",
        ),
        (
            "median_genes_per_cell",
            "min_genes_per_cell",
            "Median genes per cell",
            "sec-5-5",
        ),
    ):
        if m[key] is not None:
            vs = f"  (vs noise floor min: {m[floor]:,})" if m[floor] is not None else ""
            rows.append(_Row(label, DASH, f"{m[key]:,}{vs}", _INFORMATIONAL, anchor))

    s = g["segmented_cell_stain_pct"]
    if s["value"] is not None:
        if s["stain_used"]:
            status = s["verdict"]
            cut = f"PASS ≥ {s['pass_min']:.0f}% (advisory; no FAIL)"
        else:
            status = DASH
            cut = "informational (nucleus-expansion segmentation; no stain used)"
        rows.append(_Row("Cells segmented by stain", status, f"{s['value']:.1f}%", cut, "sec-5"))
    return rows


def _summary_table(rows: Sequence[_Row], with_detail: bool = True) -> Table:
    columns = ["Metric", "Status", "Value", "Cutoffs"]
    cells: list[list[object]] = [[r.metric, r.status, r.value, r.cutoffs] for r in rows]
    if with_detail:
        columns.append("Detail")
        for cell, row in zip(cells, rows, strict=True):
            cell.append(row.link)
    return status_table(columns, cells)


def _at_a_glance(categories: Mapping[str, Any], sections: Mapping[str, list[_Row]]) -> list[Block]:
    table_rows = []
    for label, anchor, category in _CATEGORIES:
        rows = sections[category]
        verdict = categories[category]["verdict"]
        bad = [r for r in rows if r.status in (WARN, FAIL)]
        if verdict in (WARN, FAIL):
            detail = ", ".join(r.metric for r in bad) or "see section summary"
        elif verdict == NOT_AVAILABLE:
            detail = "no eligible metrics"
        else:
            detail = "all metrics PASS"
        body = "\n\n".join(f"**{r.status}** — {r.metric}: {r.value}  ({r.cutoffs})" for r in bad)
        name = caveat(label, verdict, body) if body else label
        table_rows.append([name, verdict, detail, section_link(anchor)])
    return [
        explanation_callout(_EXPLAIN, _S1_EXPLAIN),
        status_table(["Category", "Status", "Detail", "Links"], table_rows),
    ]


#: §1 rows: label, section anchor and grading category.
_CATEGORIES = (
    ("Sample-level", "sec-2", "sample"),
    ("FoV-level", "sec-3", "fov"),
    ("Feature-level", "sec-4", "feature"),
    ("Cell-level", "sec-5", "cell"),
)


def _yield_summary(m: Mapping[str, Any], g: Mapping[str, Any]) -> list[Block]:
    counts = [["Total molecules", _count(m["total_molecules"])]]
    if m["selected_molecules"] != m["total_molecules"]:
        counts.append(["Selected after subsampling", _count(m["selected_molecules"])])
    counts.append(["Total features (genes + controls)", _count(m["total_features"])])
    genes = [
        ["Retained genes (above noise bound)", _count(m["retained_genes_count"])],
        ["Total cells (segmented)", _count(m["total_cells"])],
    ]
    per_cell = [
        [
            "Min molecules per cell (noise floor)",
            DASH,
            _count(m["min_molecules_per_cell"]),
            _INFORMATIONAL,
        ],
        [
            "Min genes per cell (noise floor)",
            DASH,
            _count(m["min_genes_per_cell"]),
            _INFORMATIONAL,
        ],
    ]
    for name, label in (
        ("median_molecules_per_cell", "Median molecules per cell"),
        ("median_genes_per_cell", "Median genes per cell"),
    ):
        r = g[name]
        cut = f"PASS ≥ {r['pass_min']:,} (advisory; no FAIL)"
        per_cell.append([label, r["verdict"], _count(r["value"]), cut])
    return [
        explanation_callout(_EXPLAIN, _S2_1_EXPLAIN),
        Text("**Molecule counts**"),
        status_table(["Metric", "Value"], counts, status_columns=()),
        Text("**Gene & cell counts**"),
        status_table(["Metric", "Value"], genes, status_columns=()),
        Text("**Per-cell aggregates**"),
        status_table(["Metric", "Status", "Value", "Cutoffs"], per_cell),
    ]


def _codeword_table(m: Mapping[str, Any], grading: Mapping[str, Any]) -> Table:
    g, codewords = grading["metrics"], grading["codewords"]
    counts = m["codeword_category_counts"]
    total = int(sum(counts.values()))
    labels = codewords["labels"]
    graded = codewords["graded"]
    rows = []

    combined = g["decoded_gene_combined"]
    present = combined["count"] > 0
    rows.append(
        [
            combined["label"],
            f"{combined['count']:,}",
            # No value means no contributor molecules, a share of zero.
            f"{combined['value'] or 0.0:.3f}%",
            combined["verdict"],
            (
                f"PASS ≥ {combined['pass_min']:.0f}%; WARN ≥ {combined['warn_min']:.0f}%; "
                "FAIL otherwise"
                if present
                else "no contributor categories present on this panel"
            ),
        ]
    )
    for name in graded:
        c = g[name]
        cut = (
            f"PASS ≤ {c['pass_max']:.0f}%; WARN ≤ {c['warn_max']:.0f}%; FAIL otherwise"
            if c["present"]
            else "category absent on this panel"
        )
        share = f"{c['value'] or 0.0:.3f}%"
        rows.append([c["label"], f"{c['count']:,}", share, c["verdict"], cut])

    informational = codewords["informational"]
    for name in informational:
        if name in counts:
            share = f"{percent(int(counts[name]), total) if total > 0 else 0.0:.3f}%"
            info = "no thresholds, informational only"
            rows.append([labels.get(name, name), f"{int(counts[name]):,}", share, DASH, info])
    known = {"decoded_gene_combined", *graded, *informational}
    for name in sorted(set(counts) - known):
        share = f"{percent(int(counts[name]), total) if total > 0 else 0.0:.3f}%"
        cut = "no thresholds defined"
        rows.append(
            [
                labels.get(name, name),
                f"{int(counts[name]):,}",
                share,
                NOT_AVAILABLE,
                cut,
            ]
        )
    rows.append(["Overall (sample)", f"{total:,}", "100.000%", "", ""])
    return status_table(
        ["Category", "Count", "% of total", "Status", "Cutoffs"],
        rows,
        summary_rows=[len(rows) - 1],
    )


def _noise_bound(m: Mapping[str, Any]) -> Table:
    total, retained = m["total_genes_count"], m["retained_genes_count"]
    above = f"{percent(retained, total):.1f}%" if total else DASH
    return status_table(
        ["Metric", "Value"],
        [
            [
                "Noise bound (minimum molecule count per gene)",
                _count(m["neg_control_quantile"]),
            ],
            ["Total genes evaluated against threshold", f"{int(total):,}"],
            ["Genes retained (above threshold)", f"{int(retained):,}"],
            [
                "Genes filtered out (at or below threshold)",
                _count(m["filtered_genes_count"]),
            ],
            ["% genes above the noise bound", above],
        ],
        status_columns=(),
    )


def _signed(value: float | None) -> str:
    return f"{value:+.2f}" if value is not None else DASH


def _fov_table(m: Mapping[str, Any], grading: Mapping[str, Any]) -> list[Block]:
    summary = m["fov_summary"]
    consistency = grading["metrics"]["fov_consistency"]
    eligible = consistency["eligible"]
    if not summary:
        return [
            Text(
                f"*Per-FoV summary not available — `fov_summary` key missing from "
                f"`{MOLECULEQC_METRICS_FILE}`. Re-run `savier moleculeqc evaluate` on this "
                "sample to populate the table.*"
            )
        ]
    if eligible < 2:
        return [
            Text(
                f"*Single-FoV sample (`fov_eligible_count = {eligible}`) — consistency table "
                "not rendered. The field-of-view row in [Section 1](#sec-1) reads N/A.*"
            )
        ]
    verdicts = grading["fovs"]
    rows = []
    for r in sorted(summary, key=lambda row: (row["dev_z"] is None, row["dev_z"] or 0.0)):
        v = verdicts[str(r["fov_id"])]
        rows.append(
            [
                r["fov_id"],
                f"{int(r['n_molecules']):,}",
                f"{r['mean_qv']:.2f}",
                f"{r['pct_above_qv20']:.2f}%",
                _signed(r["dev_z"]),
                v["qv"],
                f"{r['pct_unassigned']:.1f}%",
                _signed(r["molecule_dev_z"]),
                v["density"],
            ]
        )
    columns = [
        "FoV",
        "Molecules",
        "Mean QV",
        "% above QV 20",
        "dev_z (within sample)",
        "Status",
        "% unassigned",
        "Molecule dev_z",
        "Density status",
    ]
    return [
        status_table(columns, rows, status_columns=("Status", "Density status")),
        Text(
            f"*Sorted by `dev_z` ascending — most-negative deviation first. Total: "
            f"{len(summary)} FoVs ({eligible} eligible, n_molecules ≥ {consistency['n_gate']}).*"
        ),
    ]


def _metadata(
    m: Mapping[str, Any],
    sample_id: str,
    bundle: str,
    outdir: str,
    versions: Mapping[str, VersionValue],
) -> list[Block]:
    xoa = m["xoa_version"]
    xoa_text = str(xoa).split("-", 1)[-1] if xoa else "— (not recorded in the bundle)"
    rows: list[list[object]] = [
        ["Sample", Text(f"`{sample_id}`")],
        ["Xenium bundle", Text(f"`{bundle}`")],
        ["Xenium Onboard Analysis (XOA) version", xoa_text],
        ["Segmentation software", m["segmentation_software"] or DASH],
        ["Molecule QC output", Text(f"`{outdir}`")],
        ["Software versions", Code(versions_line(versions))],
    ]
    return [status_table((), rows, status_columns=())]


def _prefix_list(prefixes: VersionValue) -> str:
    """The recorded negative-control prefixes as text: ``a``, ``b`` or ``c``."""
    if not isinstance(prefixes, list) or not prefixes:
        raise SavierError(f"{NON_GENE_PREFIXES} must be a non-empty list, got {prefixes!r}")
    names = [f"`{prefix}`" for prefix in prefixes]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def build(
    metrics: Mapping[str, Any],
    grading: Mapping[str, Any],
    figures_dir: Path,
    sample_id: str,
    xenium_bundle: str,
    outdir: str,
    versions: Mapping[str, VersionValue],
    drawn: Set[str],
) -> list[Block]:
    """Return the report blocks for one sample.

    *figures_dir* holds the ``figures/`` directory of the run. *xenium_bundle* and
    *outdir* are shown as given in the metadata section, with the software *versions*
    that ``evaluate`` recorded. *drawn* is the set of files that the run's manifest lists;
    a figure outside it shows as not drawn.
    """
    m, g = metrics, grading["metrics"]
    sections = {
        "sample": _sample_rows(g),
        "fov": _fov_rows(g),
        "feature": _feature_rows(m, g),
        "cell": _cell_rows(m, g),
    }
    fov = g["fov_consistency"]

    def fig(name: str) -> Block:
        return output_figure(figures_dir, f"figures/{name}.png", drawn=drawn)

    return [
        Section(
            "1. At-a-glance Sample Health",
            _at_a_glance(grading["categories"], sections),
            anchor="sec-1",
        ),
        Section(
            "2. Sample-level metrics",
            [
                _summary_table(sections["sample"]),
                Section("2.1 Molecule yield summary", _yield_summary(m, g), anchor="sec-2-1"),
                Section(
                    "2.2 Codeword category breakdown",
                    [
                        explanation_callout(_EXPLAIN, _S2_2_EXPLAIN),
                        interpretation_callout(
                            _HELP,
                            _S2_2_HELP.format(
                                unassigned_max=f"{g['unassigned_codeword']['pass_max']:g}",
                                negative_probe_max=f"{g['negative_control_probe']['pass_max']:g}",
                            ),
                        ),
                        _codeword_table(m, grading),
                    ],
                    anchor="sec-2-2",
                ),
                Section(
                    "2.3 Molecule quality (sample-wide QV)",
                    [
                        explanation_callout(_EXPLAIN, _S2_3_EXPLAIN),
                        interpretation_callout(_HELP, _S2_3_HELP),
                        fig("quality_distributions_comprehensive"),
                    ],
                    anchor="sec-2-3",
                ),
                Section(
                    "2.4 Negative-control noise bound",
                    [
                        explanation_callout(
                            _EXPLAIN,
                            _S2_4_EXPLAIN.format(
                                prefixes=_prefix_list(versions[NON_GENE_PREFIXES])
                            ),
                        ),
                        _noise_bound(m),
                    ],
                    anchor="sec-2-4",
                ),
            ],
            anchor="sec-2",
        ),
        Section(
            "3. FoV-level metrics",
            [
                Text(_S3_INTRO),
                Section(
                    "3.1 FoV summary table",
                    [
                        explanation_callout(
                            _EXPLAIN,
                            _S3_1_EXPLAIN.format(
                                n_gate=fov["n_gate"],
                                z_warn=f"{fov['z_warn']:g}",
                                z_fail=f"{fov['z_fail']:g}",
                            ),
                        ),
                        interpretation_callout(_HELP, _S3_1_HELP),
                        *_fov_table(m, grading),
                    ],
                    anchor="sec-3-1",
                ),
                Section(
                    "3.2 QV by FoV (boxplot)",
                    [interpretation_callout(_HELP, _S3_2_HELP), fig("quality_by_fov")],
                    anchor="sec-3-2",
                ),
            ],
            anchor="sec-3",
        ),
        Section(
            "4. Feature-level metrics",
            [
                Text(_S4_INTRO),
                _summary_table(sections["feature"], with_detail=False),
                Section(
                    "4.1 Molecule count per feature",
                    [
                        explanation_callout(_EXPLAIN, _S4_1_EXPLAIN),
                        interpretation_callout(_HELP, _S4_1_HELP),
                        fig("num_molecules_per_feature"),
                    ],
                    anchor="sec-4-1",
                ),
                Section(
                    "4.2 Transcripts not assigned to a cell, per gene",
                    [
                        explanation_callout(
                            _EXPLAIN,
                            _S4_2_EXPLAIN.format(
                                per_gene_min_count=m["transcript_assignment"]["per_gene_min_count"],
                                pass_max=g["pct_unassigned_to_cell"]["pass_max"],
                            ),
                        ),
                        interpretation_callout(_HELP, _S4_2_HELP),
                        fig("unassigned_per_gene"),
                    ],
                    anchor="sec-4-2",
                ),
            ],
            anchor="sec-4",
        ),
        Section(
            "5. Cell-level metrics",
            [
                Text(
                    _S5_INTRO.format(no_nucleus_fail=f"{g['pct_cells_no_nucleus']['warn_max']:g}")
                ),
                explanation_callout(
                    _EXPLAIN,
                    _S5_EXPLAIN.format(
                        cell_yield_k=f"{g['cell_yield']['warn_below'] / 1000:g}",
                        stain_pass_min=f"{g['segmented_cell_stain_pct']['pass_min']:g}",
                    ),
                ),
                _summary_table(sections["cell"], with_detail=False),
                Section(
                    "5.1 Cell size distribution",
                    [
                        explanation_callout(_EXPLAIN, _S5_1_EXPLAIN),
                        interpretation_callout(_HELP, _S5_1_HELP),
                        Tabs(
                            (
                                ("Linear scale", (fig("cell_size_distribution"),)),
                                ("Log scale", (fig("cell_size_distribution_log"),)),
                            )
                        ),
                    ],
                    anchor="sec-5-1",
                ),
                Section(
                    "5.2 Nucleus RNA fraction per cell",
                    [
                        explanation_callout(_EXPLAIN, _S5_2_EXPLAIN),
                        interpretation_callout(
                            _HELP,
                            _S5_2_HELP.format(
                                fraction_pass_min=g["nucleus_fraction_median"]["pass_min"]
                            ),
                        ),
                        fig("nucleus_molecule_fraction_per_cell_distribution"),
                    ],
                    anchor="sec-5-2",
                ),
                Section(
                    "5.3 Nucleus-to-cell area ratio",
                    [
                        explanation_callout(_EXPLAIN, _S5_3_EXPLAIN),
                        interpretation_callout(_HELP, _S5_3_HELP),
                        fig("nucleus_to_cell_size_fraction_per_cell_distribution"),
                    ],
                    anchor="sec-5-3",
                ),
                Section(
                    "5.4 Molecules per cell",
                    [
                        explanation_callout(_EXPLAIN, _S5_4_EXPLAIN),
                        interpretation_callout(_HELP, _S5_4_HELP),
                        fig("num_molecules_per_cell"),
                    ],
                    anchor="sec-5-4",
                ),
                Section(
                    "5.5 Detected genes per cell",
                    [
                        explanation_callout(_EXPLAIN, _S5_5_EXPLAIN),
                        interpretation_callout(_HELP, _S5_5_HELP),
                        fig("num_genes_per_cell"),
                    ],
                    anchor="sec-5-5",
                ),
            ],
            anchor="sec-5",
        ),
        Section(
            "6. Metadata",
            [
                *_metadata(m, sample_id, xenium_bundle, outdir, versions),
                footer(),
            ],
            anchor="sec-6",
        ),
    ]


def report(
    outdir: str | Path,
    xenium_bundle_dir: str | Path | None = None,
    sample_id: str | None = None,
    full_outputs: bool = False,
) -> Path:
    """Write the HTML report of the molecule QC outputs in *outdir* there.

    The report shows the verdicts in the ``grading`` block that ``evaluate`` wrote and
    the figures that the run's manifest lists. With *full_outputs*, the MultiQC files of
    that grading (:func:`savier.multiqc.write_multiqc_files`) are written next to it.
    *sample_id* defaults to the name of *xenium_bundle_dir*. The
    metadata names the bundle and *outdir*, not their paths. Returns the report path.

    Raises:
        FileNotFoundError: If *outdir* has no :data:`MOLECULEQC_METRICS_FILE`.
        KeyError: If the metrics have no ``grading`` block.
        SavierError: If there is no sample id (see :func:`savier.report.report_sample_id`),
            or if the grading block has another schema version
            (:func:`savier.report.check_grading_schema`).
        SavierError: If the outputs have no versions file of this analysis
            (:func:`savier.report.versions.read_versions`), if it records no
            ``non_gene_prefixes``, if they have no manifest, or if the manifest lists a
            figure that is missing.
    """
    outdir = Path(outdir)
    metrics = json.loads((outdir / MOLECULEQC_METRICS_FILE).read_text(encoding="utf-8"))
    check_grading_schema(metrics["grading"], SCHEMA_VERSION, outdir / MOLECULEQC_METRICS_FILE)
    manifest = read_manifest(outdir, MOLECULEQC_MANIFEST_FILE)
    if manifest is None:
        raise SavierError(
            f"{outdir / MOLECULEQC_MANIFEST_FILE} is missing: the analysis did not finish"
        )
    sample_id = report_sample_id(sample_id, None, xenium_bundle_dir)
    bundle = Path(xenium_bundle_dir).name if xenium_bundle_dir is not None else DASH
    versions = read_versions(outdir, VERSIONS_STEP)
    if NON_GENE_PREFIXES not in versions:
        raise SavierError(
            f"{outdir / VERSIONS_FILE} records no {NON_GENE_PREFIXES}: run evaluate again "
            "with this savier version."
        )
    blocks = build(
        metrics,
        metrics["grading"],
        outdir,
        sample_id,
        bundle,
        outdir.name,
        versions,
        manifest.files,
    )
    return write_report(
        TITLE,
        blocks,
        outdir / REPORT_FILE,
        sample_id=sample_id,
        time=report_time(),
        multiqc=("moleculeqc", metrics["grading"] if full_outputs else None),
    )
