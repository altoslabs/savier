"""Readers of the cell data of a bundle, for image QC."""

from __future__ import annotations

import logging
import tarfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from savier.bundle import cell_paths, read_parquet_columns, require_xenium_pixel_size_um
from savier.exceptions import BundleError
from savier.imageqc.morphology_io import label_plane, open_zarr
from savier.layout import (
    FIGURES_DIR,
)

if TYPE_CHECKING:
    import zarr

    from savier.imageqc.morphology_io import LazyLabelPlane

logger = logging.getLogger(__name__)


#: The bundle's analysis output, as a directory or as one archive.
ANALYSIS_ARCHIVE = "analysis.tar.gz"
#: The k-means clusters and the 2-D UMAP projection of the cells, in the analysis output.
CLUSTERS_CSV = "analysis/clustering/gene_expression_kmeans_10_clusters/clusters.csv"
UMAP_CSV = "analysis/umap/gene_expression_2_components/projection.csv"


def read_analysis_tables(bundle_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The clusters and the UMAP projection of the cells in the bundle's analysis output.

    Read from ``analysis.tar.gz`` when the bundle has it (in place, never unpacked),
    else from the ``analysis/`` directory.

    Raises:
        BundleError: ``analysis.tar.gz`` holds no clusters or no UMAP table.
    """
    archive = Path(bundle_dir) / ANALYSIS_ARCHIVE
    if not archive.is_file():
        return pd.read_csv(Path(bundle_dir) / CLUSTERS_CSV), pd.read_csv(
            Path(bundle_dir) / UMAP_CSV
        )
    tables: dict[str, pd.DataFrame] = {}
    with tarfile.open(archive) as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if name in (CLUSTERS_CSV, UMAP_CSV):
                extracted = tar.extractfile(member)
                assert extracted is not None
                tables[name] = pd.read_csv(extracted)
    for name in (CLUSTERS_CSV, UMAP_CSV):
        if name not in tables:
            raise BundleError(f"{archive} has no {name}")
    return tables[CLUSTERS_CSV], tables[UMAP_CSV]


def load_spatial_data(
    data: dict[str, Any], image_shape: tuple[int, int]
) -> tuple[pd.DataFrame, LazyLabelPlane, zarr.Group]:
    """Cell centroids in pixels, the cell label plane and the cell mask store.

    Raises:
        BundleError: ``experiment.xenium`` has no pixel size, or the mask store has
            no ``masks/1`` array of shape *image_shape* (the morphology image).
    """

    cell_masks_zarr = open_zarr(data["cell_masks_path"])
    # Lazily sliced: the full-resolution plane is never built.
    cellseg_mask = label_plane(cell_masks_zarr, "1", data["cell_masks_path"], image_shape)

    df_spatial = read_parquet_columns(
        data["cells_parquet_path"],
        [
            "x_centroid",
            "y_centroid",
            "transcript_counts",
            "cell_area",
            "nucleus_area",
            "nucleus_count",
            "segmentation_method",
            "cell_id",
        ],
    )

    df_spatial = df_spatial.rename(columns={"x_centroid": "x", "y_centroid": "y"})

    pixel_size_um = require_xenium_pixel_size_um(data["xenium_bundle_dir"])
    df_spatial["x"] = (df_spatial.x / pixel_size_um).astype(int)
    df_spatial["y"] = (df_spatial.y / pixel_size_um).astype(int)

    x_coords = np.clip(df_spatial["x"].to_numpy(), 0, cellseg_mask.shape[1] - 1)
    y_coords = np.clip(df_spatial["y"].to_numpy(), 0, cellseg_mask.shape[0] - 1)
    df_spatial["CellID"] = cellseg_mask[y_coords, x_coords]

    df_clusters, df_UMAP = read_analysis_tables(data["xenium_bundle_dir"])
    df_clusters = df_clusters.rename(columns={"Barcode": "cell_id", "Cluster": "Cluster_kmeans10"})
    df_UMAP = df_UMAP.rename(columns={"Barcode": "cell_id"})
    df_spatial = df_spatial.merge(df_clusters, on="cell_id").merge(df_UMAP, on="cell_id")
    return df_spatial, cellseg_mask, cell_masks_zarr


def check_cell_data_exists(xenium_bundle_dir: Path | str) -> bool:
    xenium_bundle_dir = Path(xenium_bundle_dir)
    required_files = cell_paths(xenium_bundle_dir)
    has_analysis = (xenium_bundle_dir / CLUSTERS_CSV).exists() or (
        xenium_bundle_dir / ANALYSIS_ARCHIVE
    ).is_file()

    for f in required_files:
        if not f.exists():
            logger.info(f"  Cell data check: {f.name} not found")
            return False

    if not has_analysis:
        logger.info("  Cell data check: clustering/UMAP data not found")
        return False

    return True


def prepare_cell_data(*, data: dict[str, Any]) -> dict[str, Any]:
    """*data* with the cell figure directory as ``figures_dir``."""
    figures_dir_cell = data["outdir"] / FIGURES_DIR
    figures_dir_cell.mkdir(parents=True, exist_ok=True)

    cell_data = dict(data)
    cell_data["figures_dir"] = figures_dir_cell
    return cell_data
