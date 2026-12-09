"""Tests of savier.imageqc.roi."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numpy.typing import NDArray

from savier.imageqc import focus, grid, roi

if TYPE_CHECKING:
    import pandas as pd

    RoiFocusScores = tuple[
        pd.DataFrame,
        dict[str, Any] | None,
        roi.StreamedTileResults | None,
        NDArray[np.float64] | None,
    ]

FocusMaps = dict[str, NDArray[np.float32] | None]

ROI_SIZE = 35


H, W = 150, 190
DOWNSAMPLE = 8
MISSING_PLANES = ["dapi_mean_map", "dapi_lap_var_map", "boundary_mean_map"]


def _cpu_files(tmp_path: Path) -> list[Path]:
    """Three single-channel TIFFs: DAPI, boundary, IntRNA."""
    import tifffile

    rng = np.random.default_rng(5)
    paths: list[Path] = []
    for index in range(3):
        path = tmp_path / f"ch{index}.tif"
        tifffile.imwrite(path, rng.integers(0, 3000, (H, W)).astype(np.uint16))
        paths.append(path)
    return paths


def _tissue_mask() -> NDArray[np.int32]:
    rng = np.random.default_rng(6)
    return rng.integers(0, 2, (-(-H // DOWNSAMPLE), -(-W // DOWNSAMPLE))).astype(np.int32)


def _cpu_focus_maps(paths: list[Path]) -> FocusMaps:
    import tifffile

    images = [tifffile.imread(p) for p in paths]
    maps: FocusMaps = {}
    for name, image in zip(("dapi", "boundary", "intrna"), images, strict=True):
        maps[f"{name}_focus_map"], maps[f"{name}_mean_map"] = focus.compute_ccfs_map(
            image, ROI_SIZE
        )
    maps["dapi_lap_var_map"] = focus.compute_laplacian_variance_map(
        images[0], ROI_SIZE, lap_sigma=1.0
    )
    return maps


class TestCpuPath:
    def _cpu(self, paths: list[Path], tissue_mask: NDArray[np.int32]) -> RoiFocusScores:
        return roi.calculate_roi_focusscore(
            paths,
            roi_size=ROI_SIZE,
            tissue_mask=tissue_mask,
            gpu_ids=[],
            cell_masks_path=None,
            lap_sigma=1.0,
            downsample_factor=DOWNSAMPLE,
            heatmap_factor=DOWNSAMPLE,
        )

    def test_the_cpu_table_equals_the_table_built_from_the_maps(self, tmp_path: Path) -> None:
        import pandas as pd

        paths = _cpu_files(tmp_path)
        mask = _tissue_mask()
        df, maps, streamed, roi_snr_db = self._cpu(paths, mask)
        assert streamed is None and roi_snr_db is None
        assert maps is not None
        expected = roi.downsample_maps_to_roi_dataframe(
            _cpu_focus_maps(paths), mask, ROI_SIZE, downsample_factor=DOWNSAMPLE
        )
        pd.testing.assert_frame_equal(df, expected, check_exact=True)
        assert maps["dapi_focus_map"].shape == (H, W)

    def test_the_alias_columns_copy_the_dapi_columns(self, tmp_path: Path) -> None:
        df, *_ = self._cpu(_cpu_files(tmp_path), _tissue_mask())
        np.testing.assert_array_equal(df["focus_score"], df["dapi_focus_score"])
        np.testing.assert_array_equal(df["focus_score_norm"], df["dapi_focus_score_norm"])
        np.testing.assert_array_equal(df["raw_intensity"], df["dapi_intensity"])

    def test_tissue_coverage_is_the_mask_fraction_under_each_tile(self, tmp_path: Path) -> None:
        mask = _tissue_mask()
        df, *_ = self._cpu(_cpu_files(tmp_path), mask)
        row: Any  # a row's fields are the table's mixed-type column values
        for row in df.itertuples():
            ys = slice(row.y1 // DOWNSAMPLE, (row.y2 - 1) // DOWNSAMPLE + 1)
            xs = slice(row.x1 // DOWNSAMPLE, (row.x2 - 1) // DOWNSAMPLE + 1)
            assert row.tissue_coverage == pytest.approx((mask[ys, xs] > 0).mean())
        assert (df["overlaps_tissue"] == (df["tissue_coverage"] > 0)).all()


class TestDownsampleMapsToRoiDataframe:
    def test_tiles_sample_the_centre_pixel(self) -> None:
        maps = _cpu_focus_maps_from_arrays()
        df = roi.downsample_maps_to_roi_dataframe(maps, None, ROI_SIZE, downsample_factor=8)
        assert maps["dapi_focus_map"] is not None
        row: Any  # a row's fields are the table's mixed-type column values
        for row in df.itertuples():
            cy, cx = (row.y1 + row.y2) // 2, (row.x1 + row.x2) // 2
            assert row.dapi_focus_score == maps["dapi_focus_map"][cy, cx]
        assert (df["tissue_coverage"] == 1.0).all()
        assert df["boundary_focus_score"].isna().all()

    def test_presampled_values_give_the_same_table_as_the_planes(self) -> None:
        import pandas as pd

        maps = _cpu_focus_maps_from_arrays()
        mask = _tissue_mask()
        planes = roi.downsample_maps_to_roi_dataframe(maps, mask, ROI_SIZE, downsample_factor=8)
        *_, cx, cy = grid.compute_roi_grid(H, W, ROI_SIZE)
        presampled = {
            key: plane[cy, cx].astype(np.float64)
            for key, plane in maps.items()
            if plane is not None
        }
        streamed = roi.downsample_maps_to_roi_dataframe(
            {}, mask, ROI_SIZE, downsample_factor=8, image_shape=(H, W), presampled=presampled
        )
        pd.testing.assert_frame_equal(streamed, planes, check_exact=True)

    def test_a_missing_dapi_map_raises(self) -> None:
        with pytest.raises(ValueError, match="dapi_focus_map"):
            roi.downsample_maps_to_roi_dataframe(
                {"dapi_focus_map": None}, None, ROI_SIZE, downsample_factor=8
            )

    @pytest.mark.parametrize("plane", MISSING_PLANES)
    def test_a_missing_plane_raises_and_names_the_plane(self, plane: str) -> None:
        maps = _maps_without(plane)
        with pytest.raises(ValueError, match=f"focus_maps must contain '{plane}'"):
            roi.downsample_maps_to_roi_dataframe(maps, None, ROI_SIZE, downsample_factor=8)

    @pytest.mark.parametrize("plane", MISSING_PLANES)
    def test_a_missing_presampled_plane_raises_and_names_the_plane(self, plane: str) -> None:
        maps = _maps_without(plane)
        *_, cx, cy = grid.compute_roi_grid(H, W, ROI_SIZE)
        presampled = {
            key: plane[cy, cx].astype(np.float64)
            for key, plane in maps.items()
            if plane is not None
        }
        with pytest.raises(ValueError, match=f"presampled must contain '{plane}'"):
            roi.downsample_maps_to_roi_dataframe(
                {}, None, ROI_SIZE, downsample_factor=8, image_shape=(H, W), presampled=presampled
            )


def _maps_without(plane: str) -> FocusMaps:
    """The array maps with a boundary focus plane, and *plane* set to None."""
    maps = _cpu_focus_maps_from_arrays()
    assert maps["dapi_focus_map"] is not None
    maps["boundary_focus_map"] = maps["dapi_focus_map"].copy()
    maps[plane] = None
    return maps


def _cpu_focus_maps_from_arrays() -> FocusMaps:
    rng = np.random.default_rng(9)
    return {
        "dapi_focus_map": rng.random((H, W)).astype(np.float32),
        "dapi_mean_map": rng.random((H, W)).astype(np.float32),
        "dapi_lap_var_map": rng.random((H, W)).astype(np.float32),
        "boundary_focus_map": None,
        "boundary_mean_map": None,
        "intrna_focus_map": None,
        "intrna_mean_map": None,
    }


def test_the_gpu_path_rejects_an_image_smaller_than_the_window(tmp_path: Path) -> None:
    import tifffile

    path = tmp_path / "morphology.ome.tif"
    tifffile.imwrite(path, np.ones((20, 20), dtype=np.uint16))
    with pytest.raises(ValueError, match=f"smaller than window_size {ROI_SIZE}"):
        roi.calculate_roi_focusscore(
            [path],
            roi_size=ROI_SIZE,
            tissue_mask=np.ones((3, 3), dtype=np.int32),
            gpu_ids=[0],
            cell_masks_path=None,
            lap_sigma=1.0,
            downsample_factor=8,
            heatmap_factor=8,
        )
