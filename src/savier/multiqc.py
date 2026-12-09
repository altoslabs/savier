"""MultiQC custom-content files from the grading of an analysis.

:func:`write_multiqc_files` writes three files next to an analysis's outputs; MultiQC
finds them by their ``_mqc`` suffix:

- ``savier_<analysis>_general_stats_mqc.tsv``: a few headline values for the General
  Statistics table (``plot_type: generalstats``);
- ``savier_<analysis>_verdicts_mqc.yaml``: the verdict of each category
  (``plot_type: table``);
- ``savier_<analysis>_metrics_mqc.tsv``: every graded value with its verdict
  (``plot_type: table``).

The files hold one row, named by the sample id. Their configuration follows the
MultiQC custom-content format: YAML keys, in a TSV as ``#``-prefixed header lines. The
tables share the parent section ``savier``, and each sets its own ``section_anchor``.
This module does not import MultiQC.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from savier.writing import write_text

__all__ = ["ANALYSES", "Column", "file_names", "write_multiqc_files"]

_PARENT = {
    "parent_id": "savier",
    "parent_name": "savier QC",
    "parent_description": "Verdicts and graded values of the savier image and molecule QC.",
}


@dataclass(frozen=True)
class Column:
    """One graded value: its key in ``grading["metrics"]``, title, scale and unit."""

    key: str
    title: str
    scale: float = 1.0
    suffix: str = ""


@dataclass(frozen=True)
class _Analysis:
    label: str
    columns: tuple[Column, ...]
    general: tuple[str, ...]
    categories: tuple[tuple[str, str], ...]


ANALYSES: dict[str, _Analysis] = {
    "imageqc": _Analysis(
        label="Image QC",
        columns=(
            Column("tissue_coverage", "Mean tissue coverage", 100.0, "%"),
            Column("edge_zone", "Edge-zone burden", 100.0, "%"),
            Column("hole_area", "Hole-area burden", 100.0, "%"),
            Column("usable_tissue", "Usable tissue", 100.0, "%"),
            Column("cluster_zone", "Largest low-quality zone", 100.0, "%"),
            Column("tiles_in_focus", "Tiles in focus", 1.0, "%"),
            Column("focus_median", "Focus score median"),
            Column("lap_corr", "Focus-Laplacian correlation"),
            Column("separation", "GMM component separation"),
            Column("low_nuclear_texture", "Cells with low nuclear texture", 1.0, "%"),
            Column("low_intensity_DAPI", "Cells with low DAPI intensity", 1.0, "%"),
            Column("low_intensity_Boundary", "Cells with low Boundary intensity", 1.0, "%"),
            Column("low_intensity_IntRNA", "Cells with low IntRNA intensity", 1.0, "%"),
            Column("optically_dense", "Cells in optically dense regions", 1.0, "%"),
            Column("blurry", "Blurry cells (GMM)", 1.0, "%"),
        ),
        general=("tiles_in_focus", "usable_tissue", "blurry"),
        categories=(
            ("morphology", "Morphology"),
            ("focus", "Focus"),
            ("stain_intensity", "Stain intensity"),
            ("signal_to_noise", "Signal-to-noise"),
            ("cell_quality", "Cell quality"),
        ),
    ),
    "moleculeqc": _Analysis(
        label="Molecule QC",
        columns=(
            Column("total_molecules", "Molecules"),
            Column("pct_molecules_above_qv20", "Molecules above QV 20", 1.0, "%"),
            Column("decoded_gene_combined", "Decoded gene", 1.0, "%"),
            Column("unassigned_codeword", "Unassigned codeword", 1.0, "%"),
            Column("negative_control_probe", "Negative control probe", 1.0, "%"),
            Column("pct_unassigned_to_cell", "Transcripts not assigned to a cell", 1.0, "%"),
            Column("pct_genes_filtered", "Genes filtered out (noise)", 1.0, "%"),
            Column("nuclear_transcripts_per_100um2", "Nuclear transcripts per 100 µm²"),
            Column("pct_cells_zero_transcripts", "Cells with zero transcripts", 1.0, "%"),
            Column("median_molecules_per_cell", "Median molecules per cell"),
            Column("median_genes_per_cell", "Median genes per cell"),
            Column("fov_consistency", "FoVs failing QV consistency", 1.0, "%"),
            Column("fov_density_dropouts", "FoV density dropouts", 1.0, "%"),
            Column("gene_vs_control_shift", "Gene vs control log2 shift"),
            Column("cell_yield", "Cells"),
            Column("nucleus_to_cell_median", "Median nucleus/cell area ratio"),
            Column("nucleus_to_cell_pct_above_80", "Cells with nucleus/cell ratio > 0.8", 1.0, "%"),
            Column("nucleus_fraction_median", "Median nucleus RNA fraction"),
            Column(
                "nucleus_fraction_pct_above_60", "Cells with nucleus RNA fraction > 0.6", 1.0, "%"
            ),
            Column("median_cell_size", "Median cell size", 1.0, " µm²"),
            Column("pct_cells_no_nucleus", "Cells with no in-plane nucleus", 1.0, "%"),
            Column("segmented_cell_stain_pct", "Cells segmented by stain", 1.0, "%"),
        ),
        general=("total_molecules", "pct_molecules_above_qv20", "cell_yield"),
        categories=(
            ("sample", "Sample-level"),
            ("fov", "FoV-level"),
            ("feature", "Feature-level"),
            ("cell", "Cell-level"),
        ),
    ),
}


def file_names(analysis: str) -> tuple[str, str, str]:
    """The general-stats, verdicts and metrics file names of *analysis*."""
    stem = f"savier_{analysis}"
    return (
        f"{stem}_general_stats_mqc.tsv",
        f"{stem}_verdicts_mqc.yaml",
        f"{stem}_metrics_mqc.tsv",
    )


def _value(metric: Mapping[str, Any], column: Column) -> float | int | None:
    value = metric["value"]
    if value is None or column.scale == 1.0:
        return value
    return value * column.scale


def _header(column: Column, title: str, description: str) -> dict[str, Any]:
    header: dict[str, Any] = {"title": title, "description": description}
    if column.suffix:
        header["suffix"] = column.suffix
    return header


#: Characters that a sample id cannot hold: it is one cell of a TSV row.
SAMPLE_ID_FORBIDDEN = "\t\n\r"


def check_sample_id(sample_id: str) -> str:
    """Return *sample_id*.

    Raises:
        ValueError: If *sample_id* holds a tab or a line break.
    """
    if any(c in sample_id for c in SAMPLE_ID_FORBIDDEN):
        raise ValueError(f"the sample id {sample_id!r} holds a tab or a line break")
    return sample_id


def _tsv(config: Mapping[str, Any], sample_id: str, cells: Sequence[tuple[str, Any]]) -> str:
    """A TSV whose ``#`` header lines hold *config* as YAML, then one data row."""
    head = yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True)
    lines = ["# " + line for line in head.splitlines()]
    lines.append("\t".join(["Sample", *(key for key, _ in cells)]))
    lines.append("\t".join([sample_id, *("" if v is None else str(v) for _, v in cells)]))
    return "\n".join(lines) + "\n"


def write_multiqc_files(
    outdir: str | Path, analysis: str, grading: Mapping[str, Any], sample_id: str
) -> list[Path]:
    """Write the MultiQC files of *analysis* (``imageqc`` or ``moleculeqc``) into *outdir*.

    *grading* is the ``grading`` block that ``evaluate`` wrote. Metrics that the run did
    not grade (no cell segmentation, for example) are left out. Returns the paths.

    Raises:
        KeyError: If *analysis* is unknown.
        ValueError: If *sample_id* holds a tab or a line break (:func:`check_sample_id`).
    """
    check_sample_id(sample_id)
    spec = ANALYSES[analysis]
    metrics = grading["metrics"]
    columns = [c for c in spec.columns if c.key in metrics]
    prefix = f"savier_{analysis}"
    general_name, verdicts_name, metrics_name = file_names(analysis)

    by_key = {c.key: c for c in columns}
    general = [by_key[key] for key in spec.general if key in by_key]
    general_config = {
        "id": f"{prefix}_general_stats",
        "plot_type": "generalstats",
        "headers": [{c.key: _header(c, c.title, f"{spec.label}: {c.title}")} for c in general],
    }
    general_tsv = _tsv(
        general_config, sample_id, [(c.key, _value(metrics[c.key], c)) for c in general]
    )

    categories = grading["categories"]
    verdicts = {
        "id": f"{prefix}_verdicts",
        "section_anchor": f"{prefix}_verdicts",
        "section_name": f"{spec.label} verdicts",
        "description": f"The verdict of each {spec.label} category, worst of its metrics.",
        **_PARENT,
        "plot_type": "table",
        "pconfig": {"id": f"{prefix}_verdicts_table", "col1_header": "Sample"},
        "headers": {key: {"title": label} for key, label in spec.categories},
        "data": {sample_id: {key: categories[key]["verdict"] for key, _ in spec.categories}},
    }

    cells: list[tuple[str, Any]] = []
    headers: dict[str, Any] = {}
    for c in columns:
        metric = metrics[c.key]
        cells += [(c.key, _value(metric, c)), (f"{c.key}_verdict", metric["verdict"])]
        headers[c.key] = _header(c, c.title, f"{spec.label}: {c.title}")
        headers[f"{c.key}_verdict"] = {"title": f"{c.title}: verdict"}
    metrics_config = {
        "id": f"{prefix}_metrics",
        "section_anchor": f"{prefix}_metrics",
        "section_name": f"{spec.label} metrics",
        "description": f"Every graded {spec.label} value with its verdict.",
        **_PARENT,
        "plot_type": "table",
        "pconfig": {"id": f"{prefix}_metrics_table", "col1_header": "Sample"},
        "headers": headers,
    }

    outdir = Path(outdir)
    texts = {
        general_name: general_tsv,
        verdicts_name: yaml.safe_dump(verdicts, sort_keys=False, allow_unicode=True),
        metrics_name: _tsv(metrics_config, sample_id, cells),
    }
    paths = []
    for name, text in texts.items():
        path = outdir / name
        write_text(path, text)
        paths.append(path)
    return paths
