"""The mapping of tile, distance and focus values to the cells, and the cell table."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from savier.imageqc.accumulators import labeled_sums_chunked
from savier.imageqc.geometry import (
    EDGE_DISTANCE_THRESHOLD_PX_DS,
    HOLE_DISTANCE_THRESHOLD_PX_DS,
    MASK_DOWNSAMPLE,
)
from savier.imageqc.morphology_io import MaskGroup, label_plane
from savier.memory import log_mem

if TYPE_CHECKING:
    import zarr

    from savier.imageqc.morphology_io import LazyLabelPlane
    from savier.imageqc.tiling import StreamedTileResults

logger = logging.getLogger(__name__)


def cell_low_texture(ccfs_dapi: pd.Series, threshold: float) -> pd.Series:
    """The cell tables' rule for ``is_low_nuclear_texture``: ``CCFS_DAPI <= threshold``.

    *threshold* is ``focus.ccfs_low_texture_threshold``. The tile tables have another
    rule under the same column name (``figures_tiles.tile_low_texture``).
    """
    return ccfs_dapi <= threshold


def map_distances_to_cells(
    df_spatial: pd.DataFrame,
    distance_map: NDArray[np.float32],
    distance_map2: NDArray[np.float32],
    dense_intensity_regions: NDArray[Any],
) -> pd.DataFrame:
    """
    Map distance maps and dense intensity region masks to cells based on cell centroid locations.

    Parameters:
    -----------
    df_spatial : pandas DataFrame
        Cell DataFrame with 'x' and 'y' centroid columns
    distance_map : numpy.ndarray
        Distance to edge map (downsampled)
    distance_map2 : numpy.ndarray
        Distance to nearest hole map (downsampled)
    dense_intensity_regions : numpy.ndarray
        Dense intensity region mask (downsampled)

    Returns:
    --------
    pandas DataFrame
        df_spatial with added columns:
        - Distance-to-edge: Distance to sample edge for each cell
        - Distance-to-nearest-hole: Distance to nearest hole for each cell
        - Dense-Intensity-Region-ID: label of the dense intensity region at the cell
          centroid (0 = none)
    """
    # Map indices, clipped to the map bounds.
    X = np.clip(
        (df_spatial["x"].to_numpy() / MASK_DOWNSAMPLE).astype(int),
        0,
        distance_map.shape[1] - 1,
    )
    Y = np.clip(
        (df_spatial["y"].to_numpy() / MASK_DOWNSAMPLE).astype(int),
        0,
        distance_map.shape[0] - 1,
    )

    df_spatial["Distance-to-edge"] = distance_map[Y, X]
    df_spatial["Distance-to-nearest-hole"] = distance_map2[Y, X]
    df_spatial["Dense-Intensity-Region-ID"] = dense_intensity_regions[Y, X].astype(int)

    return df_spatial


def map_grid_roi_to_cells(df_grid_roi: pd.DataFrame, df_cells: pd.DataFrame) -> pd.DataFrame:
    """
    Map cell-independent grid tile focus scores to cells based on cell centroid location.

    For each cell, finds which tile its centroid (x, y) falls into and assigns
    that tile's focus scores to the cell.

    Parameters:
    -----------
    df_grid_roi : pandas DataFrame
        Grid ROI DataFrame with columns: roi_id, x1, x2, y1, y2, dapi_focus_score,
        dapi_focus_score_norm, dapi_intensity, tissue_coverage, and channel-specific columns
    df_cells : pandas DataFrame
        Cell DataFrame with columns: x, y (centroid coordinates)

    Returns:
    --------
    pandas DataFrame
        Cell DataFrame with added columns:
        - roi_id: Integer ID of ROI containing cell centroid (0, 1, 2, ...) or None if cell
          outside all ROIs
        - DAPI_mean_roi: Mean intensity from grid ROI (NaN if cell outside all ROIs)
        - DAPI_RFS_roi: Raw focus score from grid ROI (NaN if cell outside all ROIs)
        - DAPI_RFSnorm_roi: Normalized focus score from grid ROI (NaN if cell outside all ROIs)
        - roi_tissue_coverage: Tissue coverage of assigned ROI (NaN if cell outside all ROIs)
        - Additional channel-specific columns if available (boundary_*, intrna_*)
    """
    df_cells_mapped = df_cells.copy()

    df_cells_mapped["roi_id"] = None
    df_cells_mapped["DAPI_mean_roi"] = np.nan
    df_cells_mapped["DAPI_RFS_roi"] = np.nan
    df_cells_mapped["DAPI_RFSnorm_roi"] = np.nan
    df_cells_mapped["roi_tissue_coverage"] = np.nan

    has_boundary = "boundary_focus_score" in df_grid_roi.columns
    has_intrna = "intrna_focus_score" in df_grid_roi.columns

    if has_boundary:
        df_cells_mapped["boundary_focus_score_roi"] = np.nan
        df_cells_mapped["boundary_focus_score_norm_roi"] = np.nan
        df_cells_mapped["boundary_intensity_roi"] = np.nan

    if has_intrna:
        df_cells_mapped["intrna_focus_score_roi"] = np.nan
        df_cells_mapped["intrna_focus_score_norm_roi"] = np.nan
        df_cells_mapped["intrna_intensity_roi"] = np.nan

    logger.info(f"  Mapping {len(df_cells):,} cells to {len(df_grid_roi):,} tiles...")

    cell_x = df_cells["x"].values
    cell_y = df_cells["y"].values
    n_cells = len(df_cells)

    # Every tile of compute_roi_grid sits on one regular lattice:
    # grid_lookup[row, col] is the tile's index in df_grid_roi.
    roi_size = df_grid_roi.iloc[0]["x2"] - df_grid_roi.iloc[0]["x1"]
    stride = roi_size  # non-overlapping grid

    x_min = df_grid_roi["x1"].min()
    y_min = df_grid_roi["y1"].min()
    x_max = df_grid_roi["x1"].max()
    y_max = df_grid_roi["y1"].max()

    n_cols = int(round((x_max - x_min) / stride)) + 1
    n_rows = int(round((y_max - y_min) / stride)) + 1

    grid_lookup = np.full((n_rows, n_cols), -1, dtype=np.int32)
    gx_arr = np.round((df_grid_roi["x1"].values - x_min) / stride).astype(int)
    gy_arr = np.round((df_grid_roi["y1"].values - y_min) / stride).astype(int)
    grid_lookup[gy_arr, gx_arr] = np.arange(len(df_grid_roi))

    # floor: tile x1/y1 above are exact multiples of stride, and cell centroids
    # fall anywhere inside a tile.
    cell_gx = np.clip(np.floor((cell_x - x_min) / stride).astype(int), 0, n_cols - 1)
    cell_gy = np.clip(np.floor((cell_y - y_min) / stride).astype(int), 0, n_rows - 1)
    cell_roi_idx = grid_lookup[cell_gy, cell_gx]

    cell_roi_matches = np.full(n_cells, -1, dtype=np.int32)  # -1 means no match
    cell_roi_tissue_coverage_arr = np.full(n_cells, np.nan, dtype=np.float64)
    matched_mask = cell_roi_idx >= 0
    cell_roi_matches[matched_mask] = df_grid_roi["roi_id"].values[cell_roi_idx[matched_mask]]
    cell_roi_tissue_coverage_arr[matched_mask] = df_grid_roi["tissue_coverage"].values[
        cell_roi_idx[matched_mask]
    ]
    logger.info(f"  Using fast grid lookup (stride={stride}px, grid={n_cols}x{n_rows})...")

    has_gmm_1d = "is_blurred_gmm" in df_grid_roi.columns
    has_gmm_2d = "is_blurred_gmm_2d" in df_grid_roi.columns
    has_blur_prob_1d = "blur_prob_gmm" in df_grid_roi.columns
    has_blur_prob_2d = "blur_prob_gmm_2d" in df_grid_roi.columns

    if has_gmm_1d:
        df_cells_mapped["is_blurred_gmm_roi"] = False
    if has_blur_prob_1d:
        df_cells_mapped["blur_prob_gmm_roi"] = np.nan
    if has_gmm_2d:
        df_cells_mapped["is_blurred_gmm_2d_roi"] = False
    if has_blur_prob_2d:
        df_cells_mapped["blur_prob_gmm_2d_roi"] = np.nan

    # roi_id -> row index of df_grid_roi.
    roi_id_to_idx = pd.Series(range(len(df_grid_roi)), index=df_grid_roi["roi_id"].values)

    dapi_intensity_arr = df_grid_roi["dapi_intensity"].values
    dapi_focus_arr = df_grid_roi["dapi_focus_score"].values
    dapi_focus_norm_arr = df_grid_roi["dapi_focus_score_norm"].values

    matched_mask = cell_roi_matches >= 0
    matched_roi_ids = cell_roi_matches[matched_mask]

    matched_df_indices = roi_id_to_idx[matched_roi_ids].to_numpy()

    df_cells_mapped.loc[matched_mask, "roi_id"] = matched_roi_ids
    df_cells_mapped.loc[matched_mask, "roi_tissue_coverage"] = cell_roi_tissue_coverage_arr[
        matched_mask
    ]

    df_cells_mapped.loc[matched_mask, "DAPI_mean_roi"] = dapi_intensity_arr[matched_df_indices]
    df_cells_mapped.loc[matched_mask, "DAPI_RFS_roi"] = dapi_focus_arr[matched_df_indices]
    df_cells_mapped.loc[matched_mask, "DAPI_RFSnorm_roi"] = dapi_focus_norm_arr[matched_df_indices]

    if has_gmm_1d:
        df_cells_mapped.loc[matched_mask, "is_blurred_gmm_roi"] = df_grid_roi[
            "is_blurred_gmm"
        ].values[matched_df_indices]
    if has_blur_prob_1d:
        df_cells_mapped.loc[matched_mask, "blur_prob_gmm_roi"] = df_grid_roi[
            "blur_prob_gmm"
        ].values[matched_df_indices]
    if has_gmm_2d:
        df_cells_mapped.loc[matched_mask, "is_blurred_gmm_2d_roi"] = df_grid_roi[
            "is_blurred_gmm_2d"
        ].values[matched_df_indices]
    if has_blur_prob_2d:
        df_cells_mapped.loc[matched_mask, "blur_prob_gmm_2d_roi"] = df_grid_roi[
            "blur_prob_gmm_2d"
        ].values[matched_df_indices]

    if has_boundary:
        df_cells_mapped.loc[matched_mask, "boundary_focus_score_roi"] = df_grid_roi[
            "boundary_focus_score"
        ].values[matched_df_indices]
        df_cells_mapped.loc[matched_mask, "boundary_focus_score_norm_roi"] = df_grid_roi[
            "boundary_focus_score_norm"
        ].values[matched_df_indices]
        df_cells_mapped.loc[matched_mask, "boundary_intensity_roi"] = df_grid_roi[
            "boundary_intensity"
        ].values[matched_df_indices]

    if has_intrna:
        df_cells_mapped.loc[matched_mask, "intrna_focus_score_roi"] = df_grid_roi[
            "intrna_focus_score"
        ].values[matched_df_indices]
        df_cells_mapped.loc[matched_mask, "intrna_focus_score_norm_roi"] = df_grid_roi[
            "intrna_focus_score_norm"
        ].values[matched_df_indices]
        df_cells_mapped.loc[matched_mask, "intrna_intensity_roi"] = df_grid_roi[
            "intrna_intensity"
        ].values[matched_df_indices]

    return df_cells_mapped


def create_final_merged_data(
    df_spatial: pd.DataFrame,
    myData: pd.DataFrame,
    *,
    roi_data: pd.DataFrame,
    roi_threshold: float,
    roi_intensity_threshold: float,
    ccfs_threshold: float,
) -> pd.DataFrame:
    """Create final merged dataset with boolean columns for thresholds.

    Each cell gets the values of one nucleus of *myData*, so the table has one row per
    cell. ``CellID`` 0 is the background of the cell mask, not a cell, so nuclei with
    ``CellID`` 0 are dropped first. A cell with two or more nuclei keeps the nucleus with
    the largest ``area_nucleus``; of equal areas, the smallest ``label``. Cells without a
    nucleus (their centroid on background among them) are left out, and their count is
    logged. The tile values come from the first row of *roi_data* at the cell's centroid
    pixel.

    Raises:
        ValueError: A ``segmentation_method`` of *df_spatial* matches no known
            segmentation category.
    """
    nuclei = (
        myData[myData["CellID"] != 0]
        .sort_values(["CellID", "area_nucleus", "label"], ascending=[True, False, True])
        .drop_duplicates("CellID")
    )
    n_no_ccfs = int((~df_spatial["CellID"].isin(nuclei["CellID"])).sum())
    logger.info(f"  {n_no_ccfs:,} of {len(df_spatial):,} cells have no nucleus and are left out")
    new_df = pd.merge(df_spatial, nuclei, how="inner", on="CellID", validate="many_to_one")

    # Segmentation categories and their plot colours.
    seg = pd.DataFrame(
        {
            "segmentation": [
                "boundary",
                "interior",
                "nucleus",
                "Imported Cell Segmentation",
            ],
            "segPal": ["#FFABC3", "#A9A800", "#A9CEFF", "#7FBFFF"],
            "join": [1, 1, 1, 1],
        }
    )

    unknown = sorted(
        method
        for method in new_df["segmentation_method"].unique()
        if not any(category in method for category in seg["segmentation"])
    )
    if unknown:
        raise ValueError(
            f"cells.parquet has segmentation_method values that match none of "
            f"{list(seg['segmentation'])}: {unknown}"
        )

    # Cross join, then keep the rows whose category is a substring of segmentation_method.
    new_df["join"] = 1
    new_df = new_df.merge(seg, on="join").drop("join", axis=1)
    new_df["match"] = new_df.apply(lambda x: x.segmentation_method.find(x.segmentation), axis=1).ge(
        0
    )
    new_df = new_df[new_df["match"]]

    new_df["is_low_nuclear_texture"] = cell_low_texture(new_df["CCFS_DAPI"], ccfs_threshold)
    new_df["is_high_nuclear_texture"] = new_df["CCFS_DAPI"] > ccfs_threshold
    new_df["is_near_edge"] = new_df["Distance-to-edge"] > EDGE_DISTANCE_THRESHOLD_PX_DS
    new_df["is_far_from_edge"] = new_df["Distance-to-edge"] <= EDGE_DISTANCE_THRESHOLD_PX_DS
    new_df["is_near_hole"] = new_df["Distance-to-nearest-hole"] > HOLE_DISTANCE_THRESHOLD_PX_DS
    new_df["is_far_from_hole"] = new_df["Distance-to-nearest-hole"] <= HOLE_DISTANCE_THRESHOLD_PX_DS
    new_df["has_dense_intensity_regions"] = new_df["Dense-Intensity-Region-ID"] > 0

    # Cells with the same centroid pixel have the same tile values: one row per pixel.
    new_df = pd.merge(
        new_df,
        roi_data.drop_duplicates(["x", "y"]),
        on=["x", "y"],
        how="left",
        suffixes=("", "_roi_merge"),
        validate="many_to_one",
    )

    # Tile-based blur: blurred if (raw focus score <= roi_threshold) OR
    # (tile intensity < roi_intensity_threshold), on raw scores (DAPI_RFS_roi).
    new_df["is_blurred_roi"] = (new_df["DAPI_RFS_roi"] <= roi_threshold) | (
        new_df["DAPI_mean_roi"] < roi_intensity_threshold
    )

    new_df["is_high_focus_roi"] = ~new_df["is_blurred_roi"]

    return new_df


def calculate_ccfs_from_focus_maps(
    focus_maps: dict[str, Any] | None,
    cell_masks_zarr: MaskGroup,
    cellseg_mask: LazyLabelPlane | NDArray[Any],
    streamed: StreamedTileResults | None = None,
) -> pd.DataFrame:
    """
    Derive per-cell CCFS from pixel focus maps.

    DAPI focus scores come from the focus maps.

    Args:
        focus_maps: dict from calculate_roi_focusscore() with at least 'dapi_focus_map' and
            'dapi_mean_map'
        cell_masks_zarr: zarr group with 'masks/0' (nuclear mask) and 'masks/1' (cell mask)
        cellseg_mask: label plane of the cell mask (masks/1)
        streamed: StreamedTileResults with per-cell sums; replaces *focus_maps*

    Returns:
        pandas DataFrame with columns: label, CellID, centroid-0, centroid-1,
        CCFS_DAPI, mean_intensity, area_nucleus, area_cell,
        mean_intensity_Boundary, mean_intensity_IntRNA

    Raises:
        BundleError: Without *streamed*, the mask store has no ``masks/0`` array.
    """
    if streamed is None:
        assert focus_maps is not None
        focus_map = focus_maps.get("dapi_focus_map")
        mean_map = focus_maps.get("dapi_mean_map")
        if focus_map is None or mean_map is None:
            raise ValueError("focus_maps must contain 'dapi_focus_map' and 'dapi_mean_map'")
    elif not streamed.has_per_cell:
        raise ValueError(
            "streamed results carry no per-cell reduction; "
            "cell_masks_path was not passed to calculate_roi_focusscore"
        )

    # The nuclear label plane stays lazy: labeled_sums_chunked slices row
    # blocks straight out of zarr. One blocked pass yields the counts, sums,
    # centroids and areas together.
    if streamed is not None:
        # The tile pass already folded every tile into these.
        # Keys are the accumulator's, mapped onto this function's.
        logger.info("  Per-nucleus sums reduced during the tile pass (streamed)")
        assert streamed.nuclear_counts is not None and streamed.nuclear_sums is not None
        nuc_counts = streamed.nuclear_counts
        nuc_sums = {
            "focus": streamed.nuclear_sums["focus_map"],
            "intensity": streamed.nuclear_sums["mean_map"],
            "centroid_y_sum": streamed.nuclear_sums["centroid_y_sum"],
            "centroid_x_sum": streamed.nuclear_sums["centroid_x_sum"],
        }
    else:
        assert focus_map is not None
        nuclear_mask = label_plane(
            cell_masks_zarr, "0", cell_masks_zarr.store.path, focus_map.shape
        )
        logger.info("  Aggregating focus/intensity over nuclear masks (row-blocked)...")
        t0 = time.time()
        nuc_counts, nuc_sums = labeled_sums_chunked(
            nuclear_mask,
            {"focus": focus_map, "intensity": mean_map},
            include_coords=True,
        )
        logger.info(f"  [TIMING] labeled nuclear aggregation: {time.time() - t0:.1f}s")

    # Labels present, ascending, background excluded.
    labels = np.nonzero(nuc_counts)[0]
    labels = labels[labels > 0]
    if labels.size == 0:
        raise ValueError("nuclear mask contains no labelled pixels")
    counts = nuc_counts[labels].astype(np.float64)

    cell_focus = nuc_sums["focus"][labels] / counts
    cell_intensity = nuc_sums["intensity"][labels] / counts
    centroid_y = nuc_sums["centroid_y_sum"][labels] / counts
    centroid_x = nuc_sums["centroid_x_sum"][labels] / counts

    dapi_norm: np.floating[Any] | float = np.percentile(cell_intensity, 99)
    if dapi_norm == 0:
        dapi_norm = 1.0
    ccfs_dapi = cell_focus / dapi_norm

    # Map each nucleus centroid to a cell ID (point lookups only)
    iy = np.minimum(centroid_y.astype(np.int64), cellseg_mask.shape[0] - 1)
    ix = np.minimum(centroid_x.astype(np.int64), cellseg_mask.shape[1] - 1)
    cell_ids = np.asarray(cellseg_mask[iy, ix]).astype(np.int64)

    nucleus_props = pd.DataFrame(
        {
            "label": labels,
            "centroid-0": centroid_y,
            "centroid-1": centroid_x,
            "area_nucleus": nuc_counts[labels],
            "CCFS_DAPI": ccfs_dapi,
            "mean_intensity": cell_intensity,
            "CellID": cell_ids,
        }
    )
    del nuc_counts, nuc_sums

    # One blocked pass over the cell mask yields cell areas *and* the per-cell
    # boundary/IntRNA means.
    if streamed is not None:
        logger.info("  Per-cell sums reduced during the tile pass (streamed)")
        assert streamed.cell_counts is not None
        cell_counts = streamed.cell_counts
        cell_sums = streamed.cell_sums or {}
    else:
        assert focus_maps is not None
        cell_value_planes: dict[str, Any] = {}
        boundary_mean = focus_maps.get("boundary_mean_map")
        intrna_mean = focus_maps.get("intrna_mean_map")
        if boundary_mean is not None:
            cell_value_planes["boundary"] = boundary_mean
        if intrna_mean is not None:
            cell_value_planes["intrna"] = intrna_mean

        logger.info("  Aggregating cell areas/intensities over cell masks (row-blocked)...")
        t0 = time.time()
        cell_counts, cell_sums = labeled_sums_chunked(cellseg_mask, cell_value_planes)
        logger.info(f"  [TIMING] labeled cell aggregation: {time.time() - t0:.1f}s")

    cids = nucleus_props["CellID"].to_numpy()
    in_range = cids < cell_counts.size

    # area_cell: index by raw CellID, 0 when out of range.  CellID 0 resolves to
    # the background pixel count.
    area_cell = np.zeros(cids.size, dtype=np.int64)
    area_cell[in_range] = cell_counts[cids[in_range]]
    nucleus_props["area_cell"] = area_cell

    # Per-cell channel means.  CellID 0 stays NaN: the lookup is built from the
    # >0 labels only.
    labelled = in_range & (cids > 0)
    for name, column in (
        ("boundary", "mean_intensity_Boundary"),
        ("intrna", "mean_intensity_IntRNA"),
    ):
        if name not in cell_sums:
            nucleus_props[column] = np.nan
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            per_cell = cell_sums[name] / cell_counts
        values = np.full(cids.size, np.nan, dtype=np.float64)
        values[labelled] = per_cell[cids[labelled]]
        nucleus_props[column] = values

    return nucleus_props


def cell_ccfs(
    *,
    cell_masks_zarr: zarr.Group,
    cellseg_mask: LazyLabelPlane | NDArray[Any],
    dense_intensity_regions: NDArray[Any],
    df_spatial: pd.DataFrame,
    distance_map: NDArray[np.float32],
    distance_map2: NDArray[np.float32],
    focus_maps: dict[str, Any] | None,
    streamed: StreamedTileResults | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Distances of the cells to the tissue edge and their CCFS texture values."""
    logger.info("Mapping distances to cells...")
    t0 = time.time()
    df_spatial = map_distances_to_cells(
        df_spatial, distance_map, distance_map2, dense_intensity_regions
    )
    logger.info(f"[TIMING] map_distances_to_cells(): {time.time() - t0:.1f}s")

    logger.info("Calculating CCFS measurements...")
    t0 = time.time()
    if streamed is not None:
        logger.info("  Using per-cell sums reduced during the tile pass")
        myData = calculate_ccfs_from_focus_maps(
            None,
            cell_masks_zarr,
            cellseg_mask,
            streamed=streamed,
        )
    else:
        logger.info("  Using pixel-map aggregation")
        myData = calculate_ccfs_from_focus_maps(focus_maps, cell_masks_zarr, cellseg_mask)
    logger.info(f"Calculated CCFS for {len(myData):,} cells")
    logger.info(f"[TIMING] CCFS calculation: {time.time() - t0:.1f}s")
    log_mem("per-cell CCFS")
    return df_spatial, myData


def merge_cell_data(
    *,
    ccfs_low_texture_threshold: float,
    roi_intensity_threshold: float,
    df_grid_roi: pd.DataFrame,
    df_spatial: pd.DataFrame,
    myData: pd.DataFrame,
    roi_threshold: float,
) -> pd.DataFrame:
    """Texture classes, tile focus values and artefact flags of each cell, merged into one table."""
    ccfs_threshold = ccfs_low_texture_threshold
    myData["is_low_nuclear_texture"] = cell_low_texture(myData["CCFS_DAPI"], ccfs_threshold)
    myData["is_high_nuclear_texture"] = myData["CCFS_DAPI"] > ccfs_threshold

    logger.info("Mapping tile focus scores to cells...")
    t0 = time.time()
    roi_mapped = map_grid_roi_to_cells(df_grid_roi, df_spatial)
    logger.info(
        "Mapped tile focus scores to "
        f"{len(roi_mapped[roi_mapped['DAPI_RFSnorm_roi'].notna()]):,} cells"
    )
    logger.info(f"[TIMING] map_grid_roi_to_cells(): {time.time() - t0:.1f}s")

    logger.info("Creating final merged dataset...")
    t0 = time.time()
    new_df = create_final_merged_data(
        df_spatial,
        myData,
        roi_data=roi_mapped,
        ccfs_threshold=ccfs_low_texture_threshold,
        roi_threshold=float(roi_threshold),
        roi_intensity_threshold=float(roi_intensity_threshold),
    )
    logger.info(f"Created merged dataset with {len(new_df):,} cells")
    logger.info(f"[TIMING] create_final_merged_data(): {time.time() - t0:.1f}s")

    df_spatial["In-Area-with-Artefact"] = df_spatial["Dense-Intensity-Region-ID"]
    new_df["In-Area-with-Artefact"] = new_df["Dense-Intensity-Region-ID"]
    new_df["has_artifacts"] = new_df["has_dense_intensity_regions"]
    return new_df
