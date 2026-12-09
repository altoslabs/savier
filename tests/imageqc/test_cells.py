"""Tests of savier.imageqc.cells."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from savier.exceptions import BundleError
from savier.imageqc import cells
from tests.helpers_zarr import write_mask_zip
from tests.imageqc.scenes import MasksGroup, RowSliceOnly, reference_ccfs

map_grid_roi_to_cells = cells.map_grid_roi_to_cells

# The conftest fixture: nuclear and cell labels, then focus, mean, boundary and IntRNA.
LabelledScene = tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]


STRIDE = 35


def _nuclei(cell_ids: list[int], ccfs: list[float], areas: list[int] | None = None) -> pd.DataFrame:
    """A nucleus table: one row per nucleus label, with the cell label it lies in."""
    n = len(cell_ids)
    return pd.DataFrame(
        {
            "label": np.arange(1, n + 1),
            "CellID": cell_ids,
            "CCFS_DAPI": ccfs,
            "area_nucleus": [100] * n if areas is None else areas,
        }
    )


def _grid(n_cols: int, n_rows: int, stride: int = STRIDE) -> pd.DataFrame:
    """A complete non-overlapping tile grid, one row per tile."""
    rows = []
    for r in range(n_rows):
        for c in range(n_cols):
            rows.append(
                {
                    "roi_id": r * n_cols + c,
                    "x1": c * stride,
                    "x2": (c + 1) * stride,
                    "y1": r * stride,
                    "y2": (r + 1) * stride,
                    # columns the function joins onto cells; distinct per tile
                    "dapi_focus_score": float(r * n_cols + c),
                    "dapi_focus_score_norm": float(r * n_cols + c) / 100.0,
                    "dapi_intensity": 1000.0 + (r * n_cols + c),
                    "tissue_coverage": ((r * n_cols + c) % 11) / 10.0,
                }
            )
    return pd.DataFrame(rows)


def _cells(
    n_cols: int, n_rows: int, fracs: tuple[float, ...], stride: int = STRIDE
) -> pd.DataFrame:
    """One cell per (tile, fraction) pair, placed at `frac` of the way into the tile."""
    rows = []
    cid = 0
    for r in range(n_rows):
        for c in range(n_cols):
            for fx in fracs:
                for fy in fracs:
                    rows.append(
                        {
                            "cell_id": f"c{cid}",
                            "x": c * stride + fx * stride,
                            "y": r * stride + fy * stride,
                        }
                    )
                    cid += 1
    return pd.DataFrame(rows)


def _containing_tile(grid: pd.DataFrame, cells: pd.DataFrame) -> list[int]:
    """The roi_id of the tile that contains each cell, from the tile bounds."""
    ids = []
    for _, cell in cells.iterrows():
        hit = grid[
            (grid["x1"] <= cell["x"])
            & (cell["x"] < grid["x2"])
            & (grid["y1"] <= cell["y"])
            & (cell["y"] < grid["y2"])
        ]
        ids.append(hit["roi_id"].iloc[0])
    return ids


# The three fractions: below the halfway point, exactly at it, and above it.
_FRACS = (0.25, 0.5, 0.75)


def test_fast_path_matches_containment_path() -> None:
    grid = _grid(6, 5)
    cells = _cells(6, 5, _FRACS)

    mapped = map_grid_roi_to_cells(grid, cells)

    assert len(mapped) == len(cells)
    assert list(mapped["roi_id"]) == _containing_tile(grid, cells)


@pytest.mark.parametrize("frac", _FRACS)
def test_each_offset_within_a_tile_maps_to_that_tile(frac: float) -> None:
    grid = _grid(4, 4)
    cells = _cells(4, 4, (frac,))

    mapped = map_grid_roi_to_cells(grid, cells)

    assert list(mapped["roi_id"]) == _containing_tile(grid, cells)


def test_joined_tile_attributes_follow_the_correct_tile() -> None:
    grid = _grid(5, 5)
    cells = _cells(5, 5, _FRACS)

    mapped = map_grid_roi_to_cells(grid, cells)

    tile = grid.set_index("roi_id").loc[_containing_tile(grid, cells)]
    np.testing.assert_array_equal(
        mapped["roi_tissue_coverage"].to_numpy(dtype=float), tile["tissue_coverage"].to_numpy()
    )
    np.testing.assert_array_equal(
        mapped["DAPI_RFS_roi"].to_numpy(dtype=float), tile["dapi_focus_score"].to_numpy()
    )


def test_cells_on_the_far_edge_are_not_pushed_off_the_grid() -> None:
    n = 4
    grid = _grid(n, n)
    last = grid["roi_id"].max()
    eps = 0.01
    cells = pd.DataFrame(
        [
            {
                "cell_id": "edge",
                "x": n * STRIDE - eps,
                "y": n * STRIDE - eps,
            }
        ]
    )

    assert map_grid_roi_to_cells(grid, cells)["roi_id"].iloc[0] == last


class TestCalculateCcfsFromFocusMaps:
    """The blocked reduction must reproduce the reference algorithm exactly."""

    def _run(self, labelled_scene: LabelledScene) -> tuple[pd.DataFrame, pd.DataFrame]:
        nuclear, cell, focus, mean, boundary, intrna = labelled_scene
        focus_maps = {
            "dapi_focus_map": focus,
            "dapi_mean_map": mean,
            "boundary_mean_map": boundary,
            "intrna_mean_map": intrna,
        }
        got = cells.calculate_ccfs_from_focus_maps(focus_maps, MasksGroup(nuclear, cell), cell)
        expected = reference_ccfs(focus_maps, nuclear, cell)
        return got, expected

    def test_same_rows_and_labels(self, labelled_scene: LabelledScene) -> None:
        got, expected = self._run(labelled_scene)
        assert len(got) == len(expected)
        np.testing.assert_array_equal(got["label"].to_numpy(), expected["label"].to_numpy())

    @pytest.mark.parametrize(
        "column",
        [
            "centroid-0",
            "centroid-1",
            "CCFS_DAPI",
            "mean_intensity",
            "mean_intensity_Boundary",
            "mean_intensity_IntRNA",
        ],
    )
    def test_float_columns_match_reference(
        self, labelled_scene: LabelledScene, column: str
    ) -> None:
        got, expected = self._run(labelled_scene)
        np.testing.assert_allclose(
            got[column].to_numpy(dtype=np.float64),
            expected[column].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=0,
        )

    @pytest.mark.parametrize("column", ["area_nucleus", "area_cell", "CellID"])
    def test_integer_columns_match_reference(
        self, labelled_scene: LabelledScene, column: str
    ) -> None:
        got, expected = self._run(labelled_scene)
        np.testing.assert_array_equal(
            got[column].to_numpy(dtype=np.int64),
            expected[column].to_numpy(dtype=np.int64),
        )

    def test_missing_optional_channels_give_nan(self, labelled_scene: LabelledScene) -> None:
        nuclear, cell, focus, mean, _, _ = labelled_scene
        got = cells.calculate_ccfs_from_focus_maps(
            {"dapi_focus_map": focus, "dapi_mean_map": mean},
            MasksGroup(nuclear, cell),
            cell,
        )
        assert got["mean_intensity_Boundary"].isna().all()
        assert got["mean_intensity_IntRNA"].isna().all()

    def test_requires_dapi_maps(self, labelled_scene: LabelledScene) -> None:
        nuclear, cell, _, mean, _, _ = labelled_scene
        with pytest.raises(ValueError, match="dapi_focus_map"):
            cells.calculate_ccfs_from_focus_maps(
                {"dapi_mean_map": mean}, MasksGroup(nuclear, cell), cell
            )

    def test_reads_nuclear_mask_lazily(self, labelled_scene: LabelledScene) -> None:
        nuclear, cell, focus, mean, _, _ = labelled_scene

        class _LazyMasks:
            store = types.SimpleNamespace(path="cells.zarr.zip")

            def get(self, name: str) -> RowSliceOnly | None:
                return RowSliceOnly(nuclear) if name == "masks/0" else None

        got = cells.calculate_ccfs_from_focus_maps(
            {"dapi_focus_map": focus, "dapi_mean_map": mean},
            _LazyMasks(),
            cell,
        )
        expected = reference_ccfs({"dapi_focus_map": focus, "dapi_mean_map": mean}, nuclear, cell)
        np.testing.assert_allclose(
            got["CCFS_DAPI"].to_numpy(dtype=np.float64),
            expected["CCFS_DAPI"].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=0,
        )


def test_a_cell_is_blurred_below_either_tile_threshold() -> None:
    spatial = pd.DataFrame(
        {
            "CellID": [1, 2, 3],
            "x": [10, 20, 30],
            "y": [10, 20, 30],
            "segmentation_method": ["Segmented by nucleus expansion"] * 3,
            "Distance-to-edge": [5.0] * 3,
            "Distance-to-nearest-hole": [5.0] * 3,
            "Dense-Intensity-Region-ID": [0] * 3,
        }
    )
    textures = _nuclei([1, 2, 3], [0.4] * 3)
    roi = pd.DataFrame(
        {
            "x": [10, 20, 30],
            "y": [10, 20, 30],
            "DAPI_RFS_roi": [1.0, 5.0, 5.0],
            "DAPI_mean_roi": [500.0, 50.0, 500.0],
        }
    )
    merged = cells.create_final_merged_data(
        spatial,
        textures,
        roi_data=roi,
        ccfs_threshold=0.5,
        roi_threshold=2.0,
        roi_intensity_threshold=100.0,
    ).sort_values("CellID")
    assert merged["is_blurred_roi"].tolist() == [True, True, False]


def test_a_mask_store_without_the_nuclear_mask_raises(tmp_path: Path) -> None:
    from savier.imageqc.morphology_io import open_zarr

    write_mask_zip(tmp_path / "cells.zarr.zip", {"1": np.ones((40, 40), dtype=np.uint32)})
    store = open_zarr(tmp_path / "cells.zarr.zip")
    maps = {"dapi_focus_map": np.ones((40, 40)), "dapi_mean_map": np.ones((40, 40))}
    with pytest.raises(BundleError, match="has no masks/0 array"):
        cells.calculate_ccfs_from_focus_maps(maps, store, np.ones((40, 40), dtype=np.uint32))
    store.store.close()


def test_a_one_tile_grid_maps_every_cell_to_it() -> None:
    grid = _grid(1, 1)
    cells = _cells(1, 1, _FRACS)
    assert set(map_grid_roi_to_cells(grid, cells)["roi_id"]) == {0}


def _merge_inputs(methods: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(methods)
    spatial = pd.DataFrame(
        {
            "CellID": np.arange(1, n + 1),
            "x": np.arange(n) * 10,
            "y": np.arange(n) * 10,
            "segmentation_method": methods,
            "Distance-to-edge": [5.0] * n,
            "Distance-to-nearest-hole": [5.0] * n,
            "Dense-Intensity-Region-ID": [0] * n,
        }
    )
    roi = pd.DataFrame(
        {
            "x": spatial["x"],
            "y": spatial["y"],
            "DAPI_RFS_roi": [5.0] * n,
            "DAPI_mean_roi": [500.0] * n,
        }
    )
    return spatial, roi


def _merge(spatial: pd.DataFrame, textures: pd.DataFrame, roi: pd.DataFrame) -> pd.DataFrame:
    return cells.create_final_merged_data(
        spatial,
        textures,
        roi_data=roi,
        ccfs_threshold=0.5,
        roi_threshold=2.0,
        roi_intensity_threshold=100.0,
    )


def test_an_unknown_segmentation_method_raises_naming_it() -> None:
    spatial, roi = _merge_inputs(["Segmented by nucleus expansion of 5.0µm", "Segmented by magic"])
    textures = _nuclei([1, 2], [0.4, 0.4])
    with pytest.raises(ValueError, match="Segmented by magic"):
        _merge(spatial, textures, roi)


def test_cells_without_a_texture_row_are_counted_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spatial, roi = _merge_inputs(["Segmented by boundary stain (ATP1A1)"] * 3)
    textures = _nuclei([1, 3], [0.4, 0.6])
    with caplog.at_level("INFO"):
        merged = _merge(spatial, textures, roi)
    assert len(merged) == 2
    assert "1 of 3 cells have no nucleus" in caplog.text


def _review_cells() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells a, b, c; b and c have their centroids on background (CellID 0)."""
    spatial, roi = _merge_inputs(["Segmented by nucleus expansion of 5.0um"] * 3)
    spatial["cell_id"] = ["a", "b", "c"]
    spatial["CellID"] = [5, 0, 0]
    return spatial, roi


def test_background_nuclei_join_no_cell_and_each_cell_has_one_row() -> None:
    spatial, roi = _review_cells()
    nuclei = _nuclei([5, 5, 0, 0], [1.0, 2.0, 3.0, 4.0], areas=[80, 120, 50, 50])
    merged = _merge(spatial, nuclei, roi)
    assert merged["cell_id"].tolist() == ["a"]
    assert merged["CCFS_DAPI"].tolist() == [2.0], "the larger nucleus gives the value"


def test_of_two_nuclei_of_equal_area_the_smaller_label_is_kept() -> None:
    spatial, roi = _merge_inputs(["Segmented by nucleus expansion of 5.0um"])
    nuclei = _nuclei([1, 1], [0.3, 0.9], areas=[100, 100])
    merged = _merge(spatial, nuclei, roi)
    assert (len(merged), merged["label"].iloc[0], merged["CCFS_DAPI"].iloc[0]) == (1, 1, 0.3)


def test_cells_with_the_same_centroid_pixel_keep_one_row_each() -> None:
    spatial, roi = _merge_inputs(["Segmented by nucleus expansion of 5.0um"] * 2)
    spatial[["x", "y"]] = 10
    roi[["x", "y"]] = 10
    merged = _merge(spatial, _nuclei([1, 2], [0.4, 0.6]), roi)
    assert sorted(merged["CellID"]) == [1, 2]


def test_a_cell_is_low_texture_at_or_below_the_ccfs_threshold() -> None:
    ccfs = pd.Series([0.01, 0.02, 0.03, np.nan])
    assert cells.cell_low_texture(ccfs, 0.02).tolist() == [True, True, False, False]
