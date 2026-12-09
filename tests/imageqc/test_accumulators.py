"""Tests of savier.imageqc.accumulators."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.ndimage import mean as ndimage_mean
from skimage.measure import regionprops

from savier.imageqc import accumulators
from tests.imageqc.scenes import RowSliceOnly

# The conftest fixture: nuclear and cell labels, then focus, mean, boundary and IntRNA.
LabelledScene = tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]
# Per-label pixel counts and value sums.
LabelSums = tuple[NDArray[np.int64], dict[str, NDArray[np.float64]]]


class TestLabeledSumsChunked:
    """Row-blocked per-label reduction must equal the whole-image reduction."""

    def test_mean_matches_scipy_ndimage(self, labelled_scene: LabelledScene) -> None:
        nuclear, _, focus, mean, _, _ = labelled_scene
        counts, sums = accumulators.labeled_sums_chunked(
            nuclear, {"focus": focus, "intensity": mean}
        )

        labels = np.nonzero(counts)[0]
        labels = labels[labels > 0]
        got_focus = sums["focus"][labels] / counts[labels]
        got_mean = sums["intensity"][labels] / counts[labels]

        expected_focus = ndimage_mean(focus, nuclear, labels)
        expected_mean = ndimage_mean(mean, nuclear, labels)

        np.testing.assert_allclose(got_focus, expected_focus, rtol=1e-12, atol=0)
        np.testing.assert_allclose(got_mean, expected_mean, rtol=1e-12, atol=0)

    def test_label_set_matches_np_unique(self, labelled_scene: LabelledScene) -> None:
        nuclear = labelled_scene[0]
        counts, _ = accumulators.labeled_sums_chunked(nuclear, {})
        labels = np.nonzero(counts)[0]
        labels = labels[labels > 0]
        expected = np.unique(nuclear)
        np.testing.assert_array_equal(labels, expected[expected > 0])

    def test_counts_match_regionprops_area(self, labelled_scene: LabelledScene) -> None:
        nuclear = labelled_scene[0]
        counts, _ = accumulators.labeled_sums_chunked(nuclear, {})
        for p in regionprops(nuclear):
            assert counts[p.label] == p.area, f"area mismatch for label {p.label}"

    def test_centroids_match_regionprops(self, labelled_scene: LabelledScene) -> None:
        nuclear = labelled_scene[0]
        counts, sums = accumulators.labeled_sums_chunked(nuclear, {}, include_coords=True)
        for p in regionprops(nuclear):
            cy = sums["centroid_y_sum"][p.label] / counts[p.label]
            cx = sums["centroid_x_sum"][p.label] / counts[p.label]
            np.testing.assert_allclose((cy, cx), p.centroid, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("rows_per_chunk", [1, 2, 3, 7, 13, 64, 4096])
    def test_block_size_does_not_change_result(
        self, labelled_scene: LabelledScene, rows_per_chunk: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        nuclear, _, focus, _, _, _ = labelled_scene
        monkeypatch.setattr(accumulators, "label_block_rows", lambda height, width: height)
        single = accumulators.labeled_sums_chunked(nuclear, {"focus": focus}, include_coords=True)
        monkeypatch.setattr(accumulators, "label_block_rows", lambda height, width: rows_per_chunk)
        blocked = accumulators.labeled_sums_chunked(nuclear, {"focus": focus}, include_coords=True)
        np.testing.assert_array_equal(single[0], blocked[0])
        for key in single[1]:
            np.testing.assert_allclose(single[1][key], blocked[1][key], rtol=1e-12, atol=0)

    def test_accepts_row_sliceable_handle(
        self, labelled_scene: LabelledScene, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        nuclear, _, focus, _, _, _ = labelled_scene
        handle = RowSliceOnly(nuclear)
        monkeypatch.setattr(accumulators, "label_block_rows", lambda height, width: 5)
        counts, sums = accumulators.labeled_sums_chunked(handle, {"focus": RowSliceOnly(focus)})
        monkeypatch.undo()
        expected_counts, expected_sums = accumulators.labeled_sums_chunked(
            nuclear, {"focus": focus}
        )
        np.testing.assert_array_equal(counts, expected_counts)
        np.testing.assert_allclose(sums["focus"], expected_sums["focus"], rtol=1e-12, atol=0)

    def test_empty_value_planes_gives_counts_only(self, labelled_scene: LabelledScene) -> None:
        nuclear = labelled_scene[0]
        counts, sums = accumulators.labeled_sums_chunked(nuclear, {})
        assert sums == {}
        assert counts.sum() == nuclear.size


@pytest.mark.gpu
def test_label_sums_fold_the_host_maps_in_pixel_order() -> None:
    import cupy as cp

    rng = np.random.default_rng(3)
    labels = rng.integers(0, 50, (64, 64)).astype(np.uint32)
    host = rng.random((64, 64)).astype(np.float32)
    acc = accumulators.LabeledSumAccumulator(labels, ["focus_map"])
    spec = {"write_y0": 0, "write_y1": 64, "write_x0": 0, "write_x1": 64}
    # a device map that differs from the host one: the fold must not read it
    maps = {"focus_map": host, "focus_map_device": cp.asarray(host) + 1}
    acc.consume(spec, maps)
    _counts, sums = acc.finalize()
    expected = np.bincount(labels.ravel(), weights=host.ravel().astype(np.float64))
    np.testing.assert_array_equal(sums["focus_map"][: expected.size], expected)


class TestLabeledSumAccumulator:
    """The per-label sums must not depend on the tile layout or the worker schedule."""

    # One pixel of label 1 per one-row tile. Summed in tile order the result is
    # ((1e16 + 1) - 1e16) + 1 == 1.0; summed as (t0 + t2) + (t1 + t3) it is 2.0.
    VALUES = np.array([[1e16, 0.0], [1.0, 0.0], [-1e16, 0.0], [1.0, 0.0]])
    LABELS = np.array([[1, 2], [1, 2], [1, 2], [1, 2]], dtype=np.uint32)

    @pytest.fixture(autouse=True)
    def _one_row_blocks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(accumulators, "LABEL_BLOCK_ROWS_MAX", 1)

    def _tiles(
        self, rows: int = 1
    ) -> Iterator[tuple[dict[str, int], dict[str, NDArray[np.float64]]]]:
        for row in range(0, self.LABELS.shape[0], rows):
            spec = {"write_y0": row, "write_y1": row + rows, "write_x0": 0, "write_x1": 2}
            yield spec, {"mean_map": self.VALUES[row : row + rows]}

    def _fold(self, schedule: list[int], rows: int = 1) -> LabelSums:
        """Fold tile i (of *rows* rows) into worker schedule[i]; merge in index order."""
        root = accumulators.LabeledSumAccumulator(self.LABELS, ["mean_map"], include_coords=True)
        workers = [root.spawn() for _ in range(max(schedule) + 1)]
        for worker, (spec, maps) in zip(schedule, self._tiles(rows), strict=True):
            workers[worker].consume(spec, maps)
        for spawned in workers:
            root.merge(spawned)
        return root.finalize()

    def test_sums_are_the_same_for_every_tile_to_worker_schedule(self) -> None:
        one_worker = self._fold([0, 0, 0, 0])
        for schedule in ([0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 2, 3], [3, 2, 1, 0], [0, 0, 1, 1]):
            counts, sums = self._fold(schedule)
            np.testing.assert_array_equal(counts, one_worker[0], err_msg=str(schedule))
            for key, values in sums.items():
                np.testing.assert_array_equal(
                    values, one_worker[1][key], err_msg=f"{key} {schedule}"
                )

    def test_sums_are_the_same_for_every_tile_height(self) -> None:
        one_row = self._fold([0, 0, 0, 0])
        for rows, schedule in ((2, [0, 1]), (2, [0, 0]), (4, [0])):
            counts, sums = self._fold(schedule, rows=rows)
            np.testing.assert_array_equal(counts, one_row[0], err_msg=f"{rows} rows")
            for key, values in sums.items():
                np.testing.assert_array_equal(values, one_row[1][key], err_msg=f"{key} {rows}")

    def test_a_tile_not_cut_on_the_label_blocks_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(accumulators, "LABEL_BLOCK_ROWS_MAX", 2)
        monkeypatch.setattr(accumulators, "LABEL_BLOCKS_MIN", 1)
        acc = accumulators.LabeledSumAccumulator(self.LABELS, ["mean_map"])
        assert acc.write_alignment == 2
        spec = {"write_y0": 1, "write_y1": 3, "write_x0": 0, "write_x1": 2}
        with pytest.raises(RuntimeError, match="not cut on the 2-row label blocks"):
            acc.consume(spec, {"mean_map": self.VALUES[1:3]})

    def test_sums_follow_tile_order(self) -> None:
        counts, sums = self._fold([0, 1, 0, 1])
        assert counts.tolist() == [0, 4, 4]
        assert sums["mean_map"][1] == 1.0
        assert sums["centroid_y_sum"][1] == 6.0

    def test_a_tile_folded_twice_raises(self) -> None:
        acc = accumulators.LabeledSumAccumulator(self.LABELS, ["mean_map"])
        spec, maps = next(self._tiles())
        acc.consume(spec, maps)
        with pytest.raises(RuntimeError, match="folded twice"):
            acc.consume(spec, maps)

    def test_background_is_dropped_only_when_asked(self) -> None:
        labels = np.array([[0, 1], [0, 1]], dtype=np.uint32)
        spec = {"write_y0": 0, "write_y1": 2, "write_x0": 0, "write_x1": 2}
        maps = {"mean_map": np.ones((2, 2))}
        for skip, background in ((False, 2), (True, 0)):
            acc = accumulators.LabeledSumAccumulator(labels, ["mean_map"], skip_background=skip)
            acc.consume(spec, maps)
            counts, sums = acc.finalize()
            assert counts.tolist() == [background, 2]
            assert sums["mean_map"].tolist() == [float(background), 2.0]


class TestTilePathEqualsPlanePath:
    """Streamed per-label sums must be bit-identical to labeled_sums_chunked."""

    HEIGHT, WIDTH = 300, 50

    def _scene(self) -> tuple[NDArray[np.uint32], NDArray[np.float32]]:
        rng = np.random.default_rng(7)
        labels = rng.integers(0, 40, (self.HEIGHT, self.WIDTH)).astype(np.uint32)
        values = (rng.random((self.HEIGHT, self.WIDTH)) * 10.0 ** rng.integers(-8, 9, 1)).astype(
            np.float32
        )
        return labels, values

    def _streamed(
        self,
        labels: NDArray[np.uint32],
        values: NDArray[np.float32],
        strip_rows: int,
        skip_background: bool,
    ) -> LabelSums:
        root = accumulators.LabeledSumAccumulator(
            labels, ["mean_map"], include_coords=True, skip_background=skip_background
        )
        assert strip_rows % root.write_alignment == 0
        workers = [root.spawn(), root.spawn()]
        for index, y0 in enumerate(range(0, self.HEIGHT, strip_rows)):
            y1 = min(y0 + strip_rows, self.HEIGHT)
            spec = {"write_y0": y0, "write_y1": y1, "write_x0": 0, "write_x1": self.WIDTH}
            workers[index % 2].consume(spec, {"mean_map": values[y0:y1]})
        for worker in workers:
            root.merge(worker)
        return root.finalize()

    @pytest.mark.parametrize("strips", [1, 2, 3, 5])
    @pytest.mark.parametrize("skip_background", [False, True])
    def test_streamed_sums_equal_the_plane_sums(self, strips: int, skip_background: bool) -> None:
        labels, values = self._scene()
        block = accumulators.label_block_rows(self.HEIGHT, self.WIDTH)
        counts, sums = accumulators.labeled_sums_chunked(
            labels, {"mean_map": values}, include_coords=True
        )
        got_counts, got_sums = self._streamed(labels, values, strips * block, skip_background)
        first = 1 if skip_background else 0
        np.testing.assert_array_equal(got_counts[first:], counts[first:])
        for key in sums:
            np.testing.assert_array_equal(got_sums[key][first:], sums[key][first:], err_msg=key)

    def test_a_tile_narrower_than_the_plane_raises(self) -> None:
        labels, values = self._scene()
        acc = accumulators.LabeledSumAccumulator(labels, ["mean_map"])
        spec = {"write_y0": 0, "write_y1": 16, "write_x0": 0, "write_x1": 25}
        with pytest.raises(ValueError, match="not the full width 50"):
            acc.consume(spec, {"mean_map": values[0:16, 0:25]})


@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [(20955, 22823, 256), (300, 50, 16), (10, 50, 1), (100_000, 1 << 20, 32)],
)
def test_label_block_rows(height: int, width: int, expected: int) -> None:
    assert accumulators.label_block_rows(height, width) == expected


class TestCentrePixelSampler:
    SPEC = {"write_y0": 0, "write_y1": 4, "write_x0": 0, "write_x1": 4}

    def test_a_requested_key_is_sampled_at_each_centre(self) -> None:
        sampler = accumulators.CentrePixelSampler(np.array([1, 3]), np.array([2, 0]), ["focus_map"])
        focus = np.arange(16, dtype=np.float32).reshape(4, 4)
        sampler.consume(self.SPEC, {"focus_map": focus})
        np.testing.assert_array_equal(sampler.finalize()["focus_map"], [6.0, 12.0])

    def test_a_key_missing_from_the_tile_raises_and_names_it(self) -> None:
        sampler = accumulators.CentrePixelSampler(
            np.array([1]), np.array([1]), ["focus_map", "lap_var_map"]
        )
        with pytest.raises(KeyError, match="lap_var_map"):
            sampler.consume(self.SPEC, {"focus_map": np.zeros((4, 4), dtype=np.float32)})

    def test_merging_two_copies_that_claimed_the_same_roi_raises(self) -> None:
        sampler = accumulators.CentrePixelSampler(np.array([1]), np.array([1]), ["focus_map"])
        copies = [sampler.spawn(), sampler.spawn()]
        for copy in copies:
            copy.consume(self.SPEC, {"focus_map": np.zeros((4, 4), dtype=np.float32)})
        sampler.merge(copies[0])
        with pytest.raises(RuntimeError, match="overlapping ROIs"):
            sampler.merge(copies[1])


def test_merging_two_otsu_copies_that_own_the_same_roi_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from savier.imageqc import backend
    from tests import helpers_numpy_cupy

    helpers_numpy_cupy.install(monkeypatch)
    roi = np.array([0])
    snr = accumulators.RoiOtsuSnrAccumulator(roi, roi + 4, roi, roi + 4, (4, 4))
    spec = {
        f"{kind}_{edge}": value
        for kind in ("read", "write")
        for edge, value in (("y0", 0), ("y1", 4), ("x0", 0), ("x1", 4))
    }
    mean_map = backend.cp.asarray(np.arange(16, dtype=np.float32).reshape(4, 4))
    copies = [snr.spawn(), snr.spawn()]
    for copy in copies:
        copy.consume(spec, {"mean_map_device": mean_map})
    snr.merge(copies[0])
    with pytest.raises(RuntimeError, match="overlapping ROIs"):
        snr.merge(copies[1])


def test_the_otsu_accumulator_equals_the_host_path_on_every_roi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from savier.imageqc import backend
    from savier.imageqc.snr import image as snr_image
    from tests import helpers_numpy_cupy

    helpers_numpy_cupy.install(monkeypatch)
    rng = np.random.default_rng(3)
    mean_map = rng.integers(80, 6000, size=(90, 100)).astype(np.float32)
    mean_map[20:60, 30:80] += 5000.0
    # A 35 px ROI grid; the last row and column of ROIs are clipped at the image edge.
    y1, x1 = (a.ravel() for a in np.meshgrid(np.arange(0, 90, 35), np.arange(0, 100, 35)))
    snr = accumulators.RoiOtsuSnrAccumulator(y1, y1 + 35, x1, x1 + 35, mean_map.shape)
    spec = {"read_y0": 0, "read_y1": 90, "read_x0": 0, "read_x1": 100}
    spec |= {"write_y0": 0, "write_y1": 90, "write_x0": 0, "write_x1": 100}
    snr.consume(spec, {"mean_map_device": backend.cp.asarray(mean_map)})

    table = pd.DataFrame(
        {"y1": y1, "y2": y1 + 35, "x1": x1, "x2": x1 + 35, "overlaps_tissue": True}
    )
    snr_image.compute_image_snr_from_pixel_maps(
        {"dapi_mean_map": mean_map},
        table,
        snr_thresholds={"image_snr_db": {"warn": 15.0, "fail": 10.0}},
    )
    assert not np.isnan(snr.finalize()).any()
    np.testing.assert_array_equal(snr.finalize(), table["snr_image_otsu_db"].to_numpy())
