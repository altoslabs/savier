"""
Performs the molecule-level QC analysis and generates its figures and metrics.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pyarrow.parquet as pq
import seaborn as sns

from savier.bundle import (
    bundle_dir,
    cell_paths,
    read_bundle_metrics,
    read_xenium_analysis_sw_version,
    require_parquet_columns,
    resolve_segmentation_software,
)
from savier.cpus import size_thread_pools
from savier.exceptions import BundleError
from savier.feature_names import NEG_CONTROL_PREFIXES, prefix_tuple
from savier.jsonfile import write_json
from savier.layout import (
    FIGURES_DIR,
    FIGURES_SOURCE_DIR,
    IMAGEQC_OUTPUT_DIRS,
    IMAGEQC_OUTPUT_FILES,
    MOLECULEQC_MANIFEST_FILE,
    MOLECULEQC_METRICS_FILE,
    MOLECULEQC_OUTPUT_DIRS,
    MOLECULEQC_OUTPUT_FILES,
    RETAINED_GENES_TABLE,
    SPATIAL_QUALITY_TABLE,
    check_no_other_outputs,
    write_manifest,
)
from savier.memory import log_mem, log_mem_summary
from savier.moleculeqc import stream as transcript_stream
from savier.moleculeqc.cell_steps import (
    cell_nucleus_and_transcript_presence,
    cell_size_distribution,
    molecules_and_genes_per_cell,
    nucleus_area_fraction,
    nucleus_rna_fraction,
)
from savier.moleculeqc.cells import cell_summaries
from savier.moleculeqc.features import (
    feature_filter_counts,
    molecules_per_feature_table,
    noise_threshold,
    unassigned_per_gene,
)
from savier.moleculeqc.figures import (
    FIGURE_DPI,
    plot_molecules_per_feature,
    plot_quality_by_category,
    plot_quality_by_fov,
    plot_unassigned_per_gene,
)
from savier.moleculeqc.fov import fov_density_status, fov_quality_status
from savier.moleculeqc.grading import grading_block
from savier.moleculeqc.layout import (
    VERSIONED_DISTRIBUTIONS,
    VERSIONS_STEP,
    clear_outputs,
)
from savier.moleculeqc.metrics import molecule_metrics
from savier.moleculeqc.quality import quality_sample
from savier.report.versions import NON_GENE_PREFIXES, write_versions
from savier.stats import ratio_percent
from savier.thresholds import read_moleculeqc_thresholds
from savier.writing import write_csv

logger = logging.getLogger(__name__)

# Transcript-to-cell assignment sentinel: the cell_id value for transcripts
# that decoding placed but segmentation did not assign to any cell. Distinct
# from the "unassigned" codeword decoding category.
BACKGROUND_CELL_ID = "UNASSIGNED"


def _figure_style(function: Callable[..., Any]) -> Callable[..., Any]:
    """Run ``function`` with the molecule QC figure style: seaborn whitegrid at ``FIGURE_DPI``.

    The matplotlib settings of the caller are restored on return.
    """

    @functools.wraps(function)
    def styled(*args: Any, **kwargs: Any) -> Any:
        with plt.rc_context():
            sns.set_theme(style="whitegrid")
            plt.rcParams["figure.dpi"] = FIGURE_DPI
            return function(*args, **kwargs)

    return styled


@_figure_style
def evaluate(
    xenium_bundle_dir: str | Path,
    outdir: str | Path,
    non_gene_prefix: str | Sequence[str] = NEG_CONTROL_PREFIXES,
    thresholds: str | Path | None = None,
    full_outputs: bool = False,
) -> None:
    """Run the molecule QC analysis.

    By default it writes what the molecule QC report reads: ``versions.yml``,
    ``molecule_qc_metrics.json``, ``molecule_qc_manifest.json`` and the PNG figures.
    With *full_outputs* it also writes
    the PDF figures, the figure source tables under ``figures_source/`` and the tables
    ``retained_genes.csv``, ``num_molecules_per_cell.csv``, ``num_genes_per_cell.csv``
    and ``df_spatial_quality.csv``.

    Args:
        xenium_bundle_dir: Path to the Xenium bundle directory.
        outdir: Output directory.
        non_gene_prefix: Name prefix(es) of the negative-control probes that feed the
            noise model, matched in any case (:mod:`savier.feature_names`); image QC
            takes the same option.
        thresholds: Molecule QC thresholds YAML. ``None`` uses the packaged
            ``moleculeqc_thresholds.yaml``. It sets the FoV gates and grades the
            metrics; the metrics JSON records its path and sha256 in its ``grading``
            block.
        full_outputs: Write every output file, not only those the report reads.

    Raises:
        ThresholdConfigError: the thresholds file is unreadable or incomplete.
    """
    neg_prefixes = prefix_tuple(non_gene_prefix)
    size_thread_pools()
    loaded = read_moleculeqc_thresholds(thresholds)
    mol_thresholds = loaded.config
    fov_consistency = mol_thresholds["fov_consistency"]
    fov_density = mol_thresholds["fov_density"]

    XENIUM_BUNDLE_DIR = bundle_dir(xenium_bundle_dir)
    outdir = Path(outdir)
    check_no_other_outputs(
        outdir,
        (MOLECULEQC_OUTPUT_FILES, MOLECULEQC_OUTPUT_DIRS),
        (IMAGEQC_OUTPUT_FILES, IMAGEQC_OUTPUT_DIRS),
        "image QC",
    )
    for path in clear_outputs(outdir):
        logger.info("Removed %s from an earlier run", path)
    write_versions(
        outdir, VERSIONS_STEP, VERSIONED_DISTRIBUTIONS, {NON_GENE_PREFIXES: list(neg_prefixes)}
    )
    outdir.mkdir(parents=True, exist_ok=True)
    output_fig_dir = outdir / FIGURES_DIR
    output_fig_dir.mkdir(parents=True, exist_ok=True)
    figures_source_dir = outdir / FIGURES_SOURCE_DIR
    if full_outputs:
        figures_source_dir.mkdir(parents=True, exist_ok=True)
    output_metrics_path = outdir / MOLECULEQC_METRICS_FILE

    transcripts_parquet_path = XENIUM_BUNDLE_DIR / "transcripts.parquet"
    morphology_focus_dir = XENIUM_BUNDLE_DIR / "morphology_focus"
    cells_parquet_path = cell_paths(XENIUM_BUNDLE_DIR).parquet
    cell_feature_matrix_h5_path = XENIUM_BUNDLE_DIR / "cell_feature_matrix.h5"

    required_files = [
        transcripts_parquet_path,
        morphology_focus_dir,
        cell_feature_matrix_h5_path,
        cells_parquet_path,
    ]
    for file in required_files:
        if not file.exists():
            raise BundleError(f"Xenium bundle {XENIUM_BUNDLE_DIR} has no {file.name}")

    logger.info("=== Molecule QC Processing ===")
    logger.info(f"Input directory: {XENIUM_BUNDLE_DIR}")
    logger.info(f"Output directory: {outdir}")

    transcripts_parquet = pq.ParquetFile(transcripts_parquet_path)
    num_molecules = transcripts_parquet.metadata.num_rows
    logger.info(f"Total number of molecules: {num_molecules:,}")

    required_columns = [
        "cell_id",
        "qv",
        "fov_name",
        "codeword_category",
        "is_gene",
        "feature_name",
        # Per-transcript nuclear-overlap flag — drives the nucleus RNA fraction
        # (fraction of a cell's transcripts that overlap its nucleus).
        "overlaps_nucleus",
    ]
    require_parquet_columns(transcripts_parquet_path, required_columns)

    # Stream the table into small aggregates.
    tx = transcript_stream.aggregate_transcripts(transcripts_parquet_path, BACKGROUND_CELL_ID)
    log_mem("after streaming aggregation")

    # The gene sample and the non-gene sample hold at most DEFAULT_SAMPLE_ROWS rows each.
    _SAMPLE_COLUMNS = ["qv", "codeword_category", "fov_name", "feature_name"]
    df_spatial_gene, df_spatial_nongene = transcript_stream.sample_rows(
        transcripts_parquet_path,
        _SAMPLE_COLUMNS,
        k=transcript_stream.DEFAULT_SAMPLE_ROWS,
    )
    log_mem("after violin sampling")

    num_selected_molecules = tx.n_rows

    if num_selected_molecules != num_molecules:
        logger.info(
            f"Number of random molecules selected for analysis: {num_selected_molecules:,} "
            f"(out of {num_molecules:,})"
        )

    codeword_category_counts = tx.codeword_counts

    logger.info(f"Features: {tx.n_features:,}")
    logger.info("Feature categories:")
    for cc in codeword_category_counts.sort_values(ascending=False).index:
        count = codeword_category_counts[cc]
        percentage = ratio_percent(count, num_selected_molecules)
        logger.info(f"  {cc:<26} - {count:>12,} molecules ({percentage:>6.3f}%)")

    log_mem("before quality plots")
    logger.info("Generating quality distribution plots...")

    codeword_categories_order, df_spatial_quality = quality_sample(
        codeword_category_counts=codeword_category_counts,
        df_spatial_gene=df_spatial_gene,
        df_spatial_nongene=df_spatial_nongene,
    )

    log_mem("after quality sampling")
    logger.info("molecule per category:")
    logger.info("%s", df_spatial_quality["codeword_category"].value_counts())

    plot_quality_by_category(
        codeword_categories_order, df_spatial_quality, output_fig_dir, pdf=full_outputs
    )
    if full_outputs:
        write_csv(
            df_spatial_quality,
            figures_source_dir / "quality_distributions_comprehensive.csv",
            index=False,
        )
        spatial_quality_csv = outdir / SPATIAL_QUALITY_TABLE
        write_csv(df_spatial_quality, spatial_quality_csv, index=False)
        logger.info(f"Saved df_spatial_quality to: {spatial_quality_csv}")

    fov_quality = fov_quality_status(
        tx=tx,
        n_gate=int(fov_consistency["n_gate"]),
        z_fail=float(fov_consistency["z_fail"]),
        z_warn=float(fov_consistency["z_warn"]),
    )

    plot_quality_by_fov(df_spatial_gene, output_fig_dir, pdf=full_outputs)
    if full_outputs:
        write_csv(df_spatial_gene, figures_source_dir / "quality_by_fov.csv", index=False)

    del df_spatial_quality, df_spatial_gene

    n_mols_threshold, n_mols_per_gene_df, retained_genes = noise_threshold(
        tx, df_spatial_nongene, neg_prefixes
    )
    plot_molecules_per_feature(
        n_mols_per_gene_df, n_mols_threshold, output_fig_dir, pdf=full_outputs
    )
    if full_outputs:
        write_csv(
            molecules_per_feature_table(n_mols_per_gene_df, n_mols_threshold),
            figures_source_dir / "num_molecules_per_feature.csv",
            index=True,
        )
        write_csv(retained_genes, outdir / RETAINED_GENES_TABLE, index=True)

    log_mem("before cell statistics")
    logger.info("Generating cell statistics plots...")

    median_cell_size = cell_size_distribution(
        cells_parquet_path=cells_parquet_path,
        figures_source_dir=figures_source_dir,
        output_fig_dir=output_fig_dir,
        full_outputs=full_outputs,
    )

    pct_cells_no_nucleus, pct_cells_zero_transcripts = cell_nucleus_and_transcript_presence(
        cells_parquet_path=cells_parquet_path
    )

    nucleus_molecule_fraction_summary = nucleus_rna_fraction(
        tx=tx,
        figures_source_dir=figures_source_dir,
        output_fig_dir=output_fig_dir,
        full_outputs=full_outputs,
    )

    nucleus_size_fraction = nucleus_area_fraction(
        cells_parquet_path=cells_parquet_path,
        figures_source_dir=figures_source_dir,
        output_fig_dir=output_fig_dir,
        full_outputs=full_outputs,
    )

    ad, n_genes_per_cell, n_genes_threshold, n_mols_per_cell, n_mols_threshold_cell = (
        molecules_and_genes_per_cell(
            cell_feature_matrix_h5_path=cell_feature_matrix_h5_path,
            figures_source_dir=figures_source_dir,
            outdir=outdir,
            output_fig_dir=output_fig_dir,
            retained_genes=retained_genes,
            full_outputs=full_outputs,
        )
    )

    fov = fov_density_status(
        quality=fov_quality,
        n_gate=int(fov_consistency["n_gate"]),
        z_fail=float(fov_density["z_fail"]),
        z_warn=float(fov_density["z_warn"]),
        tx=tx,
    )

    median_genes_per_cell, median_molecules_per_cell, nucleus_to_cell_area_ratio = cell_summaries(
        n_genes_per_cell=n_genes_per_cell,
        n_mols_per_cell=n_mols_per_cell,
        nucleus_size_fraction=nucleus_size_fraction,
    )

    unassigned = unassigned_per_gene(tx)
    if full_outputs:
        write_csv(unassigned.table(), figures_source_dir / "unassigned_per_gene.csv", index=False)
    plot_unassigned_per_gene(
        unassigned.gated["perc_unassigned"],
        unassigned.pct_unassigned,
        output_fig_dir,
        pdf=full_outputs,
    )

    feature_filter = feature_filter_counts(
        n_mols_per_gene_df=n_mols_per_gene_df, n_mols_threshold=n_mols_threshold
    )

    bundle_metrics = read_bundle_metrics(XENIUM_BUNDLE_DIR)
    xoa_version = read_xenium_analysis_sw_version(XENIUM_BUNDLE_DIR)
    segmentation_software = resolve_segmentation_software(XENIUM_BUNDLE_DIR)
    metrics = molecule_metrics(
        total_molecules=num_molecules,
        selected_molecules=num_selected_molecules,
        total_features=tx.n_features,
        codeword_category_counts=codeword_category_counts,
        feature_filter=feature_filter,
        neg_control_quantile=n_mols_threshold,
        min_molecules_per_cell=n_mols_threshold_cell,
        min_genes_per_cell=n_genes_threshold,
        retained_genes_count=len(retained_genes),
        total_cells=ad.shape[0],
        analyzed_genes=ad.shape[1],
        pct_molecules_above_qv20=tx.pct_qv_above_threshold,
        mean_qv=tx.mean_qv,
        fov=fov,
        median_molecules_per_cell=median_molecules_per_cell,
        median_genes_per_cell=median_genes_per_cell,
        nucleus_to_cell_area_ratio=nucleus_to_cell_area_ratio,
        median_cell_size=median_cell_size,
        nucleus_molecule_fraction_summary=nucleus_molecule_fraction_summary,
        pct_transcripts_unassigned_to_cell=unassigned.pct_unassigned,
        unassigned_per_gene_cv=unassigned.cv,
        pct_cells_no_nucleus=pct_cells_no_nucleus,
        pct_cells_zero_transcripts=pct_cells_zero_transcripts,
        bundle_metrics=bundle_metrics,
        xoa_version=xoa_version,
        segmentation_software=segmentation_software,
    )
    metrics["grading"] = grading_block(metrics, loaded)

    write_json(output_metrics_path, metrics, nan="token")

    log_mem("processing complete")
    log_mem_summary()
    logger.info("=== Processing Complete ===")
    logger.info(f"Generated {len(list(output_fig_dir.glob('*.png')))} figures")
    logger.info(f"Saved metrics to: {output_metrics_path}")
    write_manifest(
        outdir,
        MOLECULEQC_MANIFEST_FILE,
        MOLECULEQC_OUTPUT_FILES,
        MOLECULEQC_OUTPUT_DIRS,
        full_outputs=full_outputs,
    )
    logger.info(f"Output directory: {outdir}")
    logger.info(f"Figures directory: {output_fig_dir}")
    if full_outputs:
        logger.info(f"Generated {len(list(figures_source_dir.glob('*.csv')))} CSV data files")
        logger.info(f"Source data directory: {figures_source_dir}")
