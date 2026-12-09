"""Molecule QC verdicts from the metrics of ``evaluate`` and the threshold mapping.

:func:`grade` takes the ``molecule_qc_metrics.json`` mapping and the ``moleculeqc``
threshold mapping (the ``config`` of :func:`savier.thresholds.read_moleculeqc_thresholds`)
and returns a
JSON-serialisable mapping::

    {
        "schema_version": 1,
        "metrics": {name: {"value": ..., "verdict": ..., <the cuts used>, ...}},
        "fovs": {fov_id: {"qv": verdict, "density": verdict}},
        "categories": {"sample" | "fov" | "feature" | "cell": {"verdict", "metrics", "drivers"}},
        "codewords": {"graded": [...], "informational": [...], "labels": {...}},
    }

``codewords`` names the codeword categories of the threshold file in its order, for
the report's breakdown table.

A category's verdict is the worst verdict of its metrics; ``drivers`` lists its WARN and
FAIL metrics in category order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from savier.stats import percent
from savier.thresholds import Thresholds, grading_record
from savier.verdicts import FAIL, NOT_AVAILABLE, PASS, WARN, at_least, at_most, within, worst

__all__ = [
    "CATEGORY_METRICS",
    "GENE_CONTROL_LOG2_RATIO_PASS",
    "SCHEMA_VERSION",
    "fov_verdicts",
    "grade",
    "grading_block",
]

SCHEMA_VERSION = 1

#: ``log2(median count per gene / median count per control)`` must reach this to PASS.
GENE_CONTROL_LOG2_RATIO_PASS = 2.0

#: Metrics of each category, in display order.
CATEGORY_METRICS: dict[str, tuple[str, ...]] = {
    "sample": (
        "total_molecules",
        "pct_molecules_above_qv20",
        "decoded_gene_combined",
        "unassigned_codeword",
        "negative_control_probe",
        "pct_unassigned_to_cell",
        "pct_genes_filtered",
        "nuclear_transcripts_per_100um2",
        "pct_cells_zero_transcripts",
    ),
    "fov": ("fov_consistency", "fov_density_dropouts"),
    "feature": ("gene_vs_control_shift",),
    "cell": (
        "cell_yield",
        "nucleus_to_cell_median",
        "nucleus_to_cell_pct_above_80",
        "nucleus_fraction_median",
        "nucleus_fraction_pct_above_60",
        "median_cell_size",
        "pct_cells_no_nucleus",
        "segmented_cell_stain_pct",
    ),
}


#: The per-FoV statuses evaluate writes.
_FOV_STATUSES = (PASS, WARN, FAIL, NOT_AVAILABLE)


def fov_verdicts(fov_summary: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """The per-FoV statuses ``evaluate`` gave.

    ``status`` grades QV consistency and ``molecule_status`` grades molecule density.
    """
    out = {}
    for row in fov_summary:
        qv, density = row["status"], row["molecule_status"]
        for status in (qv, density):
            if status not in _FOV_STATUSES:
                raise ValueError(f"Unknown FoV status {status!r} for FoV {row['fov_id']!r}")
        out[str(row["fov_id"])] = {"qv": qv, "density": density}
    return out


def _codeword_metrics(
    metrics: Mapping[str, Any], cfg: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    counts = metrics["codeword_category_counts"]
    total = int(sum(counts.values()))
    combined = cfg["decoded_gene_combined"]
    combined_count = sum(int(counts.get(name, 0)) for name in combined["contributors"])
    combined_pct = percent(combined_count, total) if total > 0 else None
    out = {
        "decoded_gene_combined": {
            "label": combined["display_label"],
            "value": combined_pct,
            "count": combined_count,
            "total": total,
            "pass_min": combined["pass_min"],
            "warn_min": combined["warn_min"],
            "verdict": at_least(combined_pct, combined["pass_min"], combined["warn_min"]),
        }
    }
    for name in ("unassigned_codeword", "negative_control_probe"):
        rule = cfg[name]
        present = name in counts and total > 0
        pct = percent(int(counts[name]), total) if present else None
        out[name] = {
            "label": rule["display_label"],
            "value": pct,
            "count": int(counts.get(name, 0)),
            "total": total,
            "present": name in counts,
            "pass_max": rule["pass_max"],
            "warn_max": rule["warn_max"],
            "verdict": at_most(pct, rule["pass_max"], rule["warn_max"]),
        }
    return out


def _sample_metrics(metrics: Mapping[str, Any], t: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    rules = [
        ("total_molecules", metrics["total_molecules"], t["yield"], "total_molecules"),
        (
            "pct_molecules_above_qv20",
            metrics["pct_molecules_above_qv20"],
            t["qv"],
            "pct_above_qv20",
        ),
    ]
    for name, value, cfg, prefix in rules:
        pass_min, warn_min = cfg[f"{prefix}_pass_min"], cfg[f"{prefix}_warn_min"]
        out[name] = {
            "value": value,
            "pass_min": pass_min,
            "warn_min": warn_min,
            "verdict": at_least(value, pass_min, warn_min),
        }
    out.update(_codeword_metrics(metrics, t["codeword_categories"]))

    assignment = t["transcript_assignment"]
    pct_unassigned = metrics["transcript_assignment"]["pct_transcripts_unassigned_to_cell"]
    out["pct_unassigned_to_cell"] = {
        "value": pct_unassigned,
        "pass_max": assignment["pct_unassigned_pass_max"],
        "warn_max": assignment["pct_unassigned_warn_max"],
        "verdict": at_most(
            pct_unassigned,
            assignment["pct_unassigned_pass_max"],
            assignment["pct_unassigned_warn_max"],
        ),
    }

    noise = t["noise_filter"]
    total_genes = metrics["total_genes_count"]
    filtered = metrics["filtered_genes_count"]
    pct_filtered = (
        percent(filtered, total_genes) if filtered is not None and total_genes > 0 else None
    )
    out["pct_genes_filtered"] = {
        "value": pct_filtered,
        "filtered": filtered,
        "total": total_genes,
        "pass_max": noise["pct_filtered_pass_max"],
        "warn_max": noise["pct_filtered_warn_max"],
        "verdict": at_most(
            pct_filtered, noise["pct_filtered_pass_max"], noise["pct_filtered_warn_max"]
        ),
    }
    if filtered is None:
        out["pct_genes_filtered"]["reason"] = NO_NOISE_THRESHOLD

    density = t["nuclear_density"]
    nuclear = metrics["bundle_metrics"]["nuclear_transcripts_per_100um2"]
    out["nuclear_transcripts_per_100um2"] = {
        "value": nuclear,
        "pass_min": density["per_100um2_pass_min"],
        "warn_min": density["per_100um2_warn_min"],
        "verdict": at_least(
            nuclear, density["per_100um2_pass_min"], density["per_100um2_warn_min"]
        ),
    }

    empty = t["empty_cells"]
    pct_empty = metrics["pct_cells_zero_transcripts"]
    out["pct_cells_zero_transcripts"] = {
        "value": pct_empty,
        "pass_max": empty["pct_pass_max"],
        "warn_max": empty["pct_warn_max"],
        "verdict": at_most(pct_empty, empty["pct_pass_max"], empty["pct_warn_max"]),
    }

    per_cell = t["per_cell_median"]
    for name, key in (
        ("median_molecules_per_cell", "median_molecules_pass_min"),
        ("median_genes_per_cell", "median_genes_pass_min"),
    ):
        out[name] = {
            "value": metrics[name],
            "pass_min": per_cell[key],
            "verdict": at_least(metrics[name], per_cell[key], None),
        }
    return out


#: Why the FoV roll-ups have no value.
NO_FOV_BASELINE = "fewer than 2 FoVs with at least {n_gate} molecules: no within-sample baseline"
#: Why pct_genes_filtered has no value.
NO_NOISE_THRESHOLD = "no sampled negative-control molecule: no noise threshold"


def _fov_metrics(metrics: Mapping[str, Any], t: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The sample-level FoV rules, over the FoV counts and shares ``evaluate`` rolled up."""
    consistency, density = t["fov_consistency"], t["fov_density"]
    eligible = metrics["fov_eligible_count"]
    n_fail, n_warn = metrics["fov_outlier_count"], metrics["fov_warn_count"]
    pct_fail, pct_warn = metrics["fov_pct_fail"], metrics["fov_pct_warn"]
    n_dropout, pct_dropout = (
        metrics["fov_density_dropout_count"],
        metrics["fov_density_pct_dropout"],
    )

    fail_warn, fail_fail = consistency["sample_pct_fail_warn"], consistency["sample_pct_fail_fail"]
    warn_warn = consistency["sample_pct_warn_warn"]
    if pct_fail is None or pct_warn is None:
        verdict = NOT_AVAILABLE
    else:
        verdict = worst([at_most(pct_fail, fail_warn, fail_fail), at_most(pct_warn, warn_warn)])
    rows: dict[str, dict[str, Any]] = {
        "fov_consistency": {
            "value": pct_fail,
            "pct_warn": pct_warn,
            "fail_count": n_fail,
            "warn_count": n_warn,
            "eligible": eligible,
            "n_gate": consistency["n_gate"],
            "sample_pct_fail_warn": fail_warn,
            "sample_pct_fail_fail": fail_fail,
            "sample_pct_warn_warn": warn_warn,
            "z_warn": consistency["z_warn"],
            "z_fail": consistency["z_fail"],
            "verdict": verdict,
        },
        "fov_density_dropouts": {
            "value": pct_dropout,
            "dropout_count": n_dropout,
            "eligible": eligible,
            "pass_max": density["sample_pct_dropout_pass_max"],
            "warn_max": density["sample_pct_dropout_warn_max"],
            "verdict": at_most(
                pct_dropout,
                density["sample_pct_dropout_pass_max"],
                density["sample_pct_dropout_warn_max"],
            ),
        },
    }
    no_baseline = NO_FOV_BASELINE.format(n_gate=consistency["n_gate"])
    if pct_fail is None:
        rows["fov_consistency"]["reason"] = no_baseline
    if pct_dropout is None:
        rows["fov_density_dropouts"]["reason"] = no_baseline
    return rows


def _feature_metrics(metrics: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    ratio = metrics["log2_gene_vs_control_median_ratio"]
    verdict = at_least(ratio, GENE_CONTROL_LOG2_RATIO_PASS)
    return {
        "gene_vs_control_shift": {
            "value": ratio,
            "pass_min": GENE_CONTROL_LOG2_RATIO_PASS,
            "verdict": verdict,
        }
    }


def _cell_metrics(metrics: Mapping[str, Any], t: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    cells = metrics["total_cells"]
    warn_below = t["cell_yield"]["warn_below"]
    yield_verdict = at_least(cells, warn_below)
    out["cell_yield"] = {"value": cells, "warn_below": warn_below, "verdict": yield_verdict}

    seg = t["segmentation"]
    ratio = metrics["nucleus_to_cell_area_ratio"]
    fraction = metrics["nucleus_molecule_fraction_summary"]
    fraction_cfg = t["nucleus_molecule_fraction"]
    size_cfg = t["cell_size"]
    bands = (
        (
            "nucleus_to_cell_median",
            ratio["median"],
            seg["nucleus_to_cell_median_pass_min"],
            seg["nucleus_to_cell_median_pass_max"],
        ),
        (
            "nucleus_fraction_median",
            fraction["median"],
            fraction_cfg["median_pass_min"],
            fraction_cfg["median_pass_max"],
        ),
        (
            "median_cell_size",
            metrics["median_cell_size"],
            size_cfg["median_pass_min"],
            size_cfg["median_pass_max"],
        ),
    )
    for name, value, low, high in bands:
        out[name] = {
            "value": value,
            "pass_min": low,
            "pass_max": high,
            "verdict": within(value, low, high),
        }
    for name, value, pass_max in (
        (
            "nucleus_to_cell_pct_above_80",
            ratio["pct_cells_above_80pct"],
            seg["nucleus_to_cell_pct_above_80_pass_max"],
        ),
        (
            "nucleus_fraction_pct_above_60",
            fraction["pct_cells_above_60pct"],
            fraction_cfg["pct_above_60_pass_max"],
        ),
    ):
        out[name] = {
            "value": value,
            "pass_max": pass_max,
            "verdict": at_most(value, pass_max, None),
        }

    coverage = t["nucleus_coverage"]
    no_nucleus = metrics["cells_without_nucleus"]["pct_cells_no_nucleus"]
    out["pct_cells_no_nucleus"] = {
        "value": no_nucleus,
        "pass_max": coverage["pct_cells_no_nucleus_pass_max"],
        "warn_max": coverage["pct_cells_no_nucleus_warn_max"],
        "verdict": at_most(
            no_nucleus,
            coverage["pct_cells_no_nucleus_pass_max"],
            coverage["pct_cells_no_nucleus_warn_max"],
        ),
    }

    stain = t["segmentation_stain"]
    bundle = metrics["bundle_metrics"]
    frac = bundle["segmented_cell_stain_frac"]
    pct = 100.0 * frac if frac is not None else None
    stain_used = bool(bundle["stain_definition"])
    out["segmented_cell_stain_pct"] = {
        "value": pct,
        "stain_used": stain_used,
        "pass_min": stain["stain_frac_pass_min"],
        "warn_min": stain["stain_frac_warn_min"],
        "verdict": (
            at_least(pct, stain["stain_frac_pass_min"], stain["stain_frac_warn_min"])
            if stain_used
            else NOT_AVAILABLE
        ),
    }
    return out


def grade(metrics: Mapping[str, Any], thresholds: Mapping[str, Any]) -> dict[str, Any]:
    """Grade the molecule QC *metrics* against the ``moleculeqc`` *thresholds*.

    Raises:
        KeyError: If *metrics* or *thresholds* lacks a key a rule reads.
    """
    fovs = fov_verdicts(metrics["fov_summary"])
    graded = {
        **_sample_metrics(metrics, thresholds),
        **_fov_metrics(metrics, thresholds),
        **_feature_metrics(metrics),
        **_cell_metrics(metrics, thresholds),
    }
    categories = {}
    for category, names in CATEGORY_METRICS.items():
        verdicts = [graded[name]["verdict"] for name in names]
        categories[category] = {
            "verdict": worst(verdicts),
            "metrics": list(names),
            "drivers": [n for n, v in zip(names, verdicts, strict=True) if v in (WARN, FAIL)],
        }
    codewords = thresholds["codeword_categories"]
    return {
        "schema_version": SCHEMA_VERSION,
        "metrics": graded,
        "fovs": fovs,
        "categories": categories,
        "codewords": {
            "graded": [name for name in codewords if name != "decoded_gene_combined"],
            "informational": list(thresholds["codeword_informational"]),
            "labels": dict(thresholds["category_display_labels"]),
        },
    }


def grading_block(metrics: Mapping[str, Any], thresholds: Thresholds) -> dict[str, Any]:
    """The ``grading`` block of ``molecule_qc_metrics.json``.

    :func:`savier.thresholds.grading_record` of the :func:`grade` result of *metrics*:
    the schema version, the record of the threshold file and the grades.

    Args:
        metrics: The metrics mapping without its ``grading`` block.
        thresholds: The one read of the ``moleculeqc`` threshold file that the run used.
    """
    return grading_record(grade(metrics, thresholds.config), thresholds)
