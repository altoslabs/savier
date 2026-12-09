"""Tests of savier.imageqc.cell_io."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from savier.exceptions import BundleError
from savier.imageqc import cell_io
from tests.helpers_zarr import write_mask_zip


def test_cell_centroids_use_the_pixel_size_of_the_bundle(tmp_path: Path) -> None:
    import json

    (tmp_path / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.5}))
    write_mask_zip(tmp_path / "cells.zarr.zip", {"1": np.ones((40, 40), dtype=np.uint32)})
    pd.DataFrame(
        {
            "x_centroid": [5.0],
            "y_centroid": [2.5],
            "transcript_counts": [3],
            "cell_area": [10.0],
            "nucleus_area": [4.0],
            "nucleus_count": [1],
            "segmentation_method": ["Segmented by nucleus expansion"],
            "cell_id": ["c1"],
        }
    ).to_parquet(tmp_path / "cells.parquet")
    _write_analysis(tmp_path)
    data = {
        "xenium_bundle_dir": tmp_path,
        "cell_masks_path": tmp_path / "cells.zarr.zip",
        "cells_parquet_path": tmp_path / "cells.parquet",
    }
    df, _mask, masks_zarr = cell_io.load_spatial_data(data, (40, 40))
    masks_zarr.store.close()
    assert (int(df["x"].iloc[0]), int(df["y"].iloc[0])) == (10, 5)


def _cells_bundle(tmp_path: Path, mask_keys: list[str]) -> dict[str, Path]:
    import json

    (tmp_path / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.5}))
    write_mask_zip(
        tmp_path / "cells.zarr.zip",
        {key: np.ones((40, 40), dtype=np.uint32) for key in mask_keys},
    )
    return {
        "xenium_bundle_dir": tmp_path,
        "cell_masks_path": tmp_path / "cells.zarr.zip",
        "cells_parquet_path": tmp_path / "cells.parquet",
    }


def test_a_mask_store_without_the_cell_mask_raises(tmp_path: Path) -> None:
    data = _cells_bundle(tmp_path, ["0"])
    with pytest.raises(BundleError, match="has no masks/1 array"):
        cell_io.load_spatial_data(data, (40, 40))


@pytest.mark.parametrize("shape", [(40, 41), (39, 40)])
def test_a_cell_mask_of_another_shape_than_the_image_raises(
    tmp_path: Path, shape: tuple[int, int]
) -> None:
    data = _cells_bundle(tmp_path, ["0", "1"])
    with pytest.raises(BundleError, match=r"masks/1 has shape \(40, 40\), the morphology image"):
        cell_io.load_spatial_data(data, shape)


_CLUSTERS = pd.DataFrame({"Barcode": ["c1", "c2"], "Cluster": [1, 2]})


_UMAP = pd.DataFrame({"Barcode": ["c1", "c2"], "UMAP-1": [0.0, 1.0], "UMAP-2": [0.5, 1.5]})


_CLUSTERS_MEMBER = "analysis/clustering/gene_expression_kmeans_10_clusters/clusters.csv"


_UMAP_MEMBER = "analysis/umap/gene_expression_2_components/projection.csv"


def _write_analysis(root: Path) -> None:
    for frame, member in ((_CLUSTERS, _CLUSTERS_MEMBER), (_UMAP, _UMAP_MEMBER)):
        path = root / member
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)


def _write_analysis_archive(bundle: Path, tmp_path: Path, prefix: str = "") -> None:
    import tarfile

    staging = tmp_path / "staging"
    _write_analysis(staging)
    with tarfile.open(bundle / "analysis.tar.gz", "w:gz") as tar:
        tar.add(staging / "analysis", arcname=f"{prefix}analysis")


@pytest.mark.parametrize("prefix", ["", "./"])
def test_the_analysis_tables_are_read_from_the_archive_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _write_analysis_archive(bundle, tmp_path, prefix)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    clusters, umap = cell_io.read_analysis_tables(bundle)

    pd.testing.assert_frame_equal(clusters, _CLUSTERS)
    pd.testing.assert_frame_equal(umap, _UMAP)
    assert list(cwd.iterdir()) == [], "nothing is unpacked into the working directory"


def test_the_analysis_tables_are_read_from_the_directory(tmp_path: Path) -> None:
    _write_analysis(tmp_path)
    clusters, umap = cell_io.read_analysis_tables(tmp_path)
    pd.testing.assert_frame_equal(clusters, _CLUSTERS)
    pd.testing.assert_frame_equal(umap, _UMAP)


def test_an_archive_without_the_clusters_raises_naming_it(tmp_path: Path) -> None:
    import tarfile

    (tmp_path / "x.txt").write_text("x")
    with tarfile.open(tmp_path / "analysis.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "x.txt", arcname="analysis/x.txt")
    with pytest.raises(BundleError, match="clusters.csv"):
        cell_io.read_analysis_tables(tmp_path)


def test_preparing_the_cell_data_writes_nothing_into_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _write_analysis_archive(bundle, tmp_path)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    cell_io.prepare_cell_data(
        data={"outdir": tmp_path / "out"},
    )
    assert list(cwd.iterdir()) == []
