"""
Image QC for Xenium morphology images.

Covers GPU-accelerated tile/pixel-level focus maps, cell-based QC with its
figures, and the mapping of tile results onto cells.
"""

from __future__ import annotations

import inspect
import logging
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from savier.bundle import (
    bundle_dir,
    read_xenium_analysis_sw_version,
    read_xenium_major_version,
    resolve_segmentation_software,
)
from savier.cpus import size_thread_pools
from savier.exceptions import BundleError, OutputDirectoryError, SavierError
from savier.feature_names import NEG_CONTROL_PREFIXES, prefix_tuple
from savier.imageqc import backend
from savier.imageqc.backend import resolve_available_gpus
from savier.imageqc.blur import (
    classify_tile_blur,
)
from savier.imageqc.cell_io import check_cell_data_exists, load_spatial_data, prepare_cell_data
from savier.imageqc.cells import cell_ccfs, merge_cell_data
from savier.imageqc.figures_cells import copy_figures, generate_cell_figures
from savier.imageqc.figures_sample import generate_all_figures
from savier.imageqc.figures_tiles import generate_roi_figures
from savier.imageqc.geometry import (
    EDGE_DISTANCE_THRESHOLD_PX_DS,
    HOLE_DISTANCE_THRESHOLD_PX_DS,
    MASK_DOWNSAMPLE,
)
from savier.imageqc.grading import write_failure_status, write_grading
from savier.imageqc.intensity import assess_intensity
from savier.imageqc.layout import (
    GPU_MODULE,
    MORAN_DISTRIBUTIONS,
    VERSIONED_DISTRIBUTIONS,
    VERSIONS_STEP,
    clear_outputs,
)
from savier.imageqc.morphology_io import (
    load_and_prepare_data,
    load_morphology_channels,
    morphology_image_shape,
)
from savier.imageqc.outputs import (
    save_blur_threshold_config,
    save_cell_qc_metrics,
    save_cell_tables,
    save_image_qc_metrics,
    save_intensity_assessment,
    save_roi_qc_metrics,
)
from savier.imageqc.roi import calculate_roi_focusscore
from savier.imageqc.snr.spatial import require_moran
from savier.imageqc.snr.summary import run_snr
from savier.imageqc.tissue import generate_tissue_mask
from savier.layout import (
    CELL_FIGURES_DIR,
    CELL_METRICS_FILE,
    FIGURES_DIR,
    GRID_ROI_TABLE,
    IMAGEQC_MANIFEST_FILE,
    IMAGEQC_OUTPUT_DIRS,
    IMAGEQC_OUTPUT_FILES,
    MOLECULEQC_OUTPUT_DIRS,
    MOLECULEQC_OUTPUT_FILES,
    ROI_METRICS_FILE,
    check_no_other_outputs,
    write_manifest,
)
from savier.memory import log_mem, log_mem_summary
from savier.report.versions import (
    NON_GENE_PREFIXES,
    VersionValue,
    distributions_of,
    write_versions,
)
from savier.thresholds import Thresholds, read_imageqc_thresholds
from savier.writing import write_csv

logger = logging.getLogger(__name__)


# Exit code of run_cli for a CuPy out-of-memory error.
EXIT_GPU_OOM = 75
# Exit code that the interpreter gives for any other uncaught error.
EXIT_ERROR = 1


def evaluate(
    xenium_bundle_dir: str | Path,
    outdir: str | Path,
    *,
    roi_size: int = 35,
    max_scatter_points: int = 10_000,
    sample_id: str | None = None,
    no_snr: bool = False,
    snr_with_moran: bool = False,
    max_gpus: int = 0,
    thresholds: str | Path | Thresholds | None = None,
    device: str = "auto",
    full_outputs: bool = False,
    non_gene_prefix: str | Sequence[str] = NEG_CONTROL_PREFIXES,
) -> None:
    """Run image QC on a Xenium bundle and write its outputs to ``outdir``.

    Computes per-pixel focus maps of the morphology images, grades the tiles
    (blur, stain intensity, SNR) and, when the bundle has cell segmentation,
    the cells. By default it writes what the image QC report reads: the software
    versions (``versions.yml``), ``roi_qc_metrics.json``, with cells
    ``image_qc_metrics.json``, the PNG figures the report embeds under ``figures/``,
    then the ``grading`` block of ``roi_qc_metrics.json``, ``image_qc_status.json`` and
    last ``image_qc_manifest.json``, the list of the files of the run. With
    *full_outputs* it also writes the tile tables and metrics
    (``grid_roi_focus_scores.csv``, ``roi_blur_threshold.json``, ``roi_count.txt``,
    ``intensity_assessment.json``, ``snr_metrics.json``, ``SNR_roi_tx.parquet``), the
    cell tables (``image_qc_metrics.csv``, ``image_qc_cell_metrics.json`` and ``.csv``,
    ``roi_size.txt``, ``dense_intensity_regions_summary.csv``), the PDF figures, the
    figures the report does not embed, the figure source tables under
    ``figures/figures_source/`` and the cell figures under ``figures_cell_centred/``.

    Args:
        xenium_bundle_dir: Xenium output bundle.
        outdir: Output directory; created when absent.
        roi_size: Tile side in pixels; must be positive.
        max_scatter_points: Points drawn per scatter figure; 0 draws all.
        sample_id: Sample identifier, written to the log and recorded in the outputs.
        no_snr: Skip the SNR metrics.
        snr_with_moran: Add Moran's I to the negative-probe spatial SNR (needs
            the ``spatial-stats`` extra).
        max_gpus: Most CUDA devices to use; 0 uses every device.
        thresholds: Image QC thresholds YAML; None uses the packaged file. A
            :class:`~savier.thresholds.Thresholds` is used as read: the run reads the
            file at most once, and grades and records with that one read.
        device: ``"cpu"``, ``"gpu"`` or ``"auto"`` (the GPU when one is present).
        full_outputs: Write every output file, not only those the report reads.
        non_gene_prefix: Name prefix(es) of the negative-control probes, matched in
            any case (:mod:`savier.feature_names`); molecule QC takes the same option.

    Returns:
        None.

    Raises:
        ValueError: ``roi_size`` is not positive, or a ``non_gene_prefix`` is empty.
        BundleError: the bundle has no morphology image.
        ThresholdConfigError: the thresholds file is unreadable or incomplete.
        RuntimeError: ``device="gpu"`` and no usable CUDA device.
        SavierError: ``snr_with_moran`` and the spatial-stats extra is not installed, or
            the run uses the GPU and no installed distribution provides ``cupy``.
    """
    neg_prefixes = prefix_tuple(non_gene_prefix)
    if roi_size <= 0:
        raise ValueError(f"roi_size must be positive, got {roi_size}")
    if snr_with_moran:
        require_moran()
    size_thread_pools()

    t_total_start = time.time()
    logger.info("=" * 60)
    logger.info("Starting Xenium image QC")
    if sample_id:
        logger.info("Sample ID: %s", sample_id)
    logger.info("=" * 60)
    logger.info(f"Input directory: {xenium_bundle_dir}")
    logger.info(f"Output directory: {outdir}")
    available_gpus = resolve_available_gpus(device, max_gpus)
    if available_gpus:
        logger.info(f"Detected {len(available_gpus)} GPU(s): {available_gpus}")
    else:
        logger.info("No GPUs detected, using CPU backend")

    check_no_other_outputs(
        outdir,
        (IMAGEQC_OUTPUT_FILES, IMAGEQC_OUTPUT_DIRS),
        (MOLECULEQC_OUTPUT_FILES, MOLECULEQC_OUTPUT_DIRS),
        "molecule QC",
    )
    for path in clear_outputs(outdir):
        logger.info(f"Removed {path} from an earlier run")
    distributions = _recorded_distributions(
        gpu=bool(available_gpus), moran=snr_with_moran and not no_snr
    )
    device_path: dict[str, VersionValue] = {
        "device": "gpu" if available_gpus else "cpu",
        "gpus": len(available_gpus),
        NON_GENE_PREFIXES: list(neg_prefixes),
    }
    write_versions(outdir, VERSIONS_STEP, distributions, device_path)

    loaded = (
        thresholds if isinstance(thresholds, Thresholds) else read_imageqc_thresholds(thresholds)
    )
    qc_thresholds = loaded.config
    logger.info("QC thresholds: %s", loaded.record.get("path", loaded.record.get("resource")))
    lap_sigma = float(qc_thresholds["lap_sigma"])
    logger.info(f"LoG sigma: {lap_sigma}")

    roi_intensity_threshold = float(qc_thresholds["roi_intensity_threshold"])
    min_tissue_coverage = float(qc_thresholds["min_tissue_coverage_for_intensity_qc"])
    roi_focus_score_percentile = float(qc_thresholds["roi_focus_score_percentile"])
    blur_prob_threshold = float(qc_thresholds["blur_prob_threshold"])
    ccfs_low_texture_threshold = float(qc_thresholds["focus"]["ccfs_low_texture_threshold"])
    logger.info(
        f"  roi_intensity_threshold={roi_intensity_threshold}, "
        f"min_tissue_cov={min_tissue_coverage}, "
        f"roi_focus_pct={roi_focus_score_percentile}, "
        f"blur_prob_thresh={blur_prob_threshold}, "
        f"ccfs_low_texture_threshold={ccfs_low_texture_threshold}"
    )

    logger.info("\n--- PHASE 1: LOAD ---")

    morphology_focus_dir = bundle_dir(xenium_bundle_dir) / "morphology_focus"
    if (morphology_focus_dir / "morphology_focus_0000.ome.tif").exists():
        xoa_morphology_files = [
            morphology_focus_dir / "morphology_focus_0000.ome.tif",
            morphology_focus_dir / "morphology_focus_0001.ome.tif",
            morphology_focus_dir / "morphology_focus_0002.ome.tif",
            morphology_focus_dir / "morphology_focus_0003.ome.tif",
        ]
    else:
        xoa_morphology_files = sorted(
            morphology_focus_dir.glob("ch000*.ome.tif"),
            key=lambda x: x.stem.split("_")[0],
        )

    if not xoa_morphology_files:
        raise BundleError(f"{morphology_focus_dir} has no morphology images")

    data = load_and_prepare_data(xenium_bundle_dir, outdir)

    logger.info("Loading morphology images...")
    t0 = time.time()
    # None for a missing Boundary or IntRNA channel.
    small0, small1, small2 = load_morphology_channels(xoa_morphology_files, level=3)
    _n_channels_loaded = sum(x is not None for x in (small0, small1, small2))
    _shape_str = f"DAPI={small0.shape}"
    if small1 is not None:
        _shape_str += f", Boundary={small1.shape}"
    if small2 is not None:
        _shape_str += f", IntRNA={small2.shape}"
    logger.info(f"Loaded morphology images ({_n_channels_loaded} channel(s)): {_shape_str}")
    logger.info(f"[TIMING] Loading morphology images: {time.time() - t0:.1f}s")
    log_mem("morphology loaded")

    has_cell_data = check_cell_data_exists(xenium_bundle_dir)
    if has_cell_data:
        logger.info("Cell data detected - will perform cell-level analysis")
    else:
        logger.info("No cell data detected - will skip cell-level analysis")

    logger.info("\n--- PHASE 2: PIXEL-LEVEL FOCUS MAPS ---")

    logger.info("Generating tissue masks and distance maps...")
    t0 = time.time()
    (
        whole_sample,
        holes,
        dense_intensity_regions,
        distance_map,
        distance_map2,
        ms_whole_sample,
        ms_distance_map,
        ms_distance_map2,
    ) = generate_tissue_mask(small0, small1, small2)
    logger.info("Generated tissue masks and distance maps")
    logger.info(f"[TIMING] Tissue mask generation: {time.time() - t0:.1f}s")
    log_mem("tissue mask")

    logger.info(f"Using tile size: {roi_size}px")

    logger.info("Calculating cell-independent grid tile focus scores...")
    t0 = time.time()
    logger.info(f"  Backend: {f'GPU {available_gpus}' if available_gpus else 'CPU'}")
    df_grid_roi, focus_maps, streamed, roi_snr_db = calculate_roi_focusscore(
        xoa_morphology_files,
        roi_size=roi_size,
        tissue_mask=whole_sample,
        gpu_ids=available_gpus,
        lap_sigma=lap_sigma,
        downsample_factor=MASK_DOWNSAMPLE,
        heatmap_factor=MASK_DOWNSAMPLE,
        cell_masks_path=(data["cell_masks_path"] if has_cell_data else None),
    )
    logger.info(f"Calculated grid tile focus scores for {len(df_grid_roi):,} tiles")
    logger.info(f"[TIMING] calculate_roi_focusscore(): {time.time() - t0:.1f}s")
    log_mem("focus maps built")

    logger.info("\n--- PHASE 3: TILE-LEVEL ANALYSIS ---")

    blur_component_idx, blur_component_idx_2d, df_grid_roi, gmm, gmm_2d, roi_threshold = (
        classify_tile_blur(
            blur_prob_threshold=blur_prob_threshold,
            min_tissue_coverage=min_tissue_coverage,
            roi_focus_score_percentile=roi_focus_score_percentile,
            roi_intensity_threshold=roi_intensity_threshold,
            df_grid_roi=df_grid_roi,
        )
    )

    if full_outputs:
        grid_roi_csv = data["outdir"] / GRID_ROI_TABLE
        write_csv(df_grid_roi, grid_roi_csv, index=False)
        logger.info(f"Saved grid tile data to {grid_roi_csv}")

    if full_outputs:
        save_blur_threshold_config(
            blur_prob_threshold=blur_prob_threshold,
            roi_focus_score_percentile=roi_focus_score_percentile,
            roi_intensity_threshold=roi_intensity_threshold,
            blur_component_idx=blur_component_idx,
            blur_component_idx_2d=blur_component_idx_2d,
            data=data,
            df_grid_roi=df_grid_roi,
            gmm=gmm,
            gmm_2d=gmm_2d,
            roi_threshold=roi_threshold,
        )

    df_roi_intensities = df_grid_roi.copy()

    df_roi_intensities, snr_summary = run_snr(
        data=data,
        df_roi_intensities=df_roi_intensities,
        focus_maps=focus_maps,
        no_snr=no_snr,
        qc_thresholds=qc_thresholds,
        roi_size=roi_size,
        full_outputs=full_outputs,
        snr_with_moran=snr_with_moran,
        roi_snr_db=roi_snr_db,
        xenium_bundle_dir=xenium_bundle_dir,
        neg_prefixes=neg_prefixes,
    )
    df_grid_roi = df_roi_intensities

    pick_critical, intensity_stats = assess_intensity(
        min_tissue_coverage=min_tissue_coverage,
        df_roi_intensities=df_roi_intensities,
        qc_thresholds=qc_thresholds,
        xoa_major=read_xenium_major_version(xenium_bundle_dir),
    )
    if full_outputs:
        save_intensity_assessment(intensity_stats, data["outdir"])

    logger.info("Generating tile-level figures...")
    t0 = time.time()
    generate_roi_figures(
        data,
        small0,
        small1,
        small2,
        holes,
        dense_intensity_regions,
        df_grid_roi,
        df_roi_intensities,
        intensity_stats,
        focus_maps=focus_maps,
        focus_heatmap=streamed.focus_heatmap if streamed else None,
        min_tissue_coverage=min_tissue_coverage,
        snr_thresholds=qc_thresholds["snr"]["roi_tx"],
        max_scatter_points=max_scatter_points,
        multistain_whole_sample=ms_whole_sample,
        multistain_distance_map=ms_distance_map,
        multistain_distance_map2=ms_distance_map2,
        full_outputs=full_outputs,
    )
    logger.info(f"[TIMING] generate_roi_figures(): {time.time() - t0:.1f}s")
    log_mem("tile figures")

    logger.info("Saving tile QC metrics...")
    image_shape = morphology_image_shape(xoa_morphology_files)
    save_roi_qc_metrics(
        df_grid_roi,
        intensity_stats,
        data["outdir"],
        roi_size=roi_size,
        snr_summary=snr_summary,
        distance_map=distance_map,
        distance_map2=distance_map2,
        multistain_whole_sample=ms_whole_sample,
        multistain_distance_map=ms_distance_map,
        multistain_distance_map2=ms_distance_map2,
        edge_distance_threshold=EDGE_DISTANCE_THRESHOLD_PX_DS,
        hole_distance_threshold=HOLE_DISTANCE_THRESHOLD_PX_DS,
        image_shape=image_shape,
        min_tissue_coverage_for_qc=min_tissue_coverage,
        lap_sigma=lap_sigma,
        segmentation_software=resolve_segmentation_software(xenium_bundle_dir),
        xoa_version=read_xenium_analysis_sw_version(xenium_bundle_dir),
    )

    if has_cell_data:
        logger.info("\n--- PHASE 4: CELL-LEVEL ANALYSIS ---")

        cell_data = prepare_cell_data(data=data)

        logger.info("Loading spatial data and masks...")
        t0 = time.time()
        df_spatial, cellseg_mask, cell_masks_zarr = load_spatial_data(cell_data, image_shape)
        logger.info(f"Loaded {len(df_spatial):,} cells")
        logger.info(f"[TIMING] Loading spatial data: {time.time() - t0:.1f}s")

    if has_cell_data:
        df_spatial, myData = cell_ccfs(
            cell_masks_zarr=cell_masks_zarr,
            cellseg_mask=cellseg_mask,
            dense_intensity_regions=dense_intensity_regions,
            df_spatial=df_spatial,
            distance_map=distance_map,
            distance_map2=distance_map2,
            focus_maps=focus_maps,
            streamed=streamed,
        )

        focus_maps = None

        new_df = merge_cell_data(
            ccfs_low_texture_threshold=ccfs_low_texture_threshold,
            roi_intensity_threshold=roi_intensity_threshold,
            df_grid_roi=df_grid_roi,
            df_spatial=df_spatial,
            myData=myData,
            roi_threshold=roi_threshold,
        )

        t0 = time.time()
        logger.info("Generating cell figures...")
        generate_all_figures(
            cell_data,
            new_df,
            myData,
            ccfs_low_texture_threshold=ccfs_low_texture_threshold,
            full_outputs=full_outputs,
            max_scatter_points=max_scatter_points,
        )
        logger.info(f"[TIMING] generate_all_figures(): {time.time() - t0:.1f}s")

        # The cell-centred comparison figures (ROI vs CCFS). A full run draws them into
        # figures_cell_centred/, with their source tables, and copies them to figures/;
        # by default they are drawn into figures/ only.
        t0 = time.time()
        if full_outputs:
            cell_figures_dir = data["outdir"] / CELL_FIGURES_DIR
            cell_figures_dir.mkdir(parents=True, exist_ok=True)
            cell_figures_source: Path | None = cell_figures_dir / "figures_source"
        else:
            cell_figures_dir, cell_figures_source = cell_data["figures_dir"], None
        written = generate_cell_figures(
            new_df,
            cell_figures_dir,
            cell_figures_source,
            roi_threshold=float(roi_threshold),
            roi_intensity_threshold=roi_intensity_threshold,
            ccfs_low_texture_threshold=ccfs_low_texture_threshold,
            max_scatter_points=max_scatter_points,
            full_outputs=full_outputs,
        )
        if full_outputs:
            copy_figures(written, cell_figures_dir, cell_data["figures_dir"])
        logger.info(f"[TIMING] generate_cell_figures(): {time.time() - t0:.1f}s")
        log_mem("cell figures")

        if full_outputs:
            logger.info("Saving cell QC metrics...")
            t0 = time.time()
            save_cell_qc_metrics(new_df, data["outdir"], roi_size=roi_size)
            logger.info(f"[TIMING] save_cell_qc_metrics(): {time.time() - t0:.1f}s")

        save_image_qc_metrics(
            ccfs_low_texture_threshold=ccfs_low_texture_threshold,
            min_tissue_coverage=min_tissue_coverage,
            pick_critical=pick_critical,
            data=data,
            new_df=new_df,
        )

        if full_outputs:
            save_cell_tables(data=data, new_df=new_df)
        cell_masks_zarr.store.close()
    else:
        logger.info("\n--- PHASE 4: SKIPPED (no cell data) ---")

    logger.info("\n--- PHASE 5: FINALIZE ---")
    write_grading(
        data["outdir"],
        loaded,
        sample_id or Path(xenium_bundle_dir).name,
        cells=has_cell_data,
    )
    write_manifest(
        data["outdir"],
        IMAGEQC_MANIFEST_FILE,
        IMAGEQC_OUTPUT_FILES,
        IMAGEQC_OUTPUT_DIRS,
        full_outputs=full_outputs,
    )

    logger.info(f"\n[TIMING] Total time: {time.time() - t_total_start:.1f}s")
    log_mem_summary()
    logger.info("=" * 60)
    logger.info("Image QC completed successfully!")
    logger.info(f"  Tile figures: {data['figures_dir']}")
    if has_cell_data:
        logger.info(f"  Cell figures: {data['outdir'] / FIGURES_DIR}")
        logger.info(f"  Cell metrics: {data['outdir'] / CELL_METRICS_FILE}")
    logger.info(f"  Tile metrics: {data['outdir'] / ROI_METRICS_FILE}")
    logger.info("=" * 60)


def _recorded_distributions(*, gpu: bool, moran: bool) -> tuple[str, ...]:
    """The distributions whose versions ``versions.yml`` records.

    A GPU run adds the installed distributions that provide ``cupy``; a run with Moran's I
    adds esda and libpysal.

    Raises:
        SavierError: If *gpu* is set and no installed distribution provides ``cupy``.
    """
    gpu_distributions = distributions_of(GPU_MODULE) if gpu else ()
    if gpu and not gpu_distributions:
        raise SavierError(
            f"The GPU path imports {GPU_MODULE}, but no installed distribution provides it, "
            "so versions.yml cannot record its version. Install CuPy with pip "
            "(the gpu extra: savier[gpu])."
        )
    return VERSIONED_DISTRIBUTIONS + gpu_distributions + (MORAN_DISTRIBUTIONS if moran else ())


def run_cli(*args: Any, **kwargs: Any) -> None:
    """Call :func:`evaluate`; exit with EXIT_GPU_OOM on a CuPy out-of-memory error.

    The threshold file is read once here, and :func:`evaluate` and the failure status
    both get that one read. When the call fails,
    ``image_qc_status.json`` in its output directory records the failure and the exit
    code (EXIT_GPU_OOM, else EXIT_ERROR). Other errors then propagate unchanged. An
    :class:`~savier.exceptions.OutputDirectoryError` writes no status: the directory
    holds the other analysis's outputs.
    """
    call = inspect.signature(evaluate).bind(*args, **kwargs)
    call.apply_defaults()
    call.arguments["thresholds"] = read_imageqc_thresholds(call.arguments["thresholds"])
    try:
        evaluate(*call.args, **call.kwargs)
    except OutputDirectoryError:
        raise
    except Exception as exc:
        oom = backend.HAS_CUPY and isinstance(exc, backend.cp.cuda.memory.OutOfMemoryError)
        bundle, sample_id = call.arguments["xenium_bundle_dir"], call.arguments["sample_id"]
        write_failure_status(
            call.arguments["outdir"],
            call.arguments["thresholds"],
            sample_id or Path(bundle).name,
            EXIT_GPU_OOM if oom else EXIT_ERROR,
        )
        if oom:
            traceback.print_exc()
            logger.error("GPU out of memory; exiting %d", EXIT_GPU_OOM)
            sys.exit(EXIT_GPU_OOM)
        raise
