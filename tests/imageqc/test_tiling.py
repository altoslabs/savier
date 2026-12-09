"""Tests of savier.imageqc.tiling."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest
from numpy.typing import NDArray

from savier.imageqc import tiling
from tests.helpers_zarr import holds_open, write_mask_zip


class TestStripHeight:
    def test_strip_height_respects_the_vram_budget(self) -> None:
        rows = tiling.compute_adaptive_strip_height(53908, 102045, 1, gpu_mem_bytes=48 * 1024**3)
        assert 0 < rows <= 53908
        assert rows * 102045 * tiling.GPU_BYTES_PER_PIXEL <= 0.66 * 48 * 1024**3

    @pytest.mark.parametrize("n_gpus", [1, 2, 4])
    def test_vram_budget_still_respected_after_rounding(self, n_gpus: int) -> None:
        """Rounding the strip count up shrinks strips, so the bound still holds."""
        rows = tiling.compute_adaptive_strip_height(
            102045, 53908, n_gpus, gpu_mem_bytes=48 * 1024**3
        )
        assert rows * 53908 * tiling.GPU_BYTES_PER_PIXEL <= 0.66 * 48 * 1024**3


class TestGpuOomOn24GbGpus:
    """A 34066 x 54034 image on one GPU with 22 GB usable."""

    MEASURED_BYTES_PER_PIXEL = 40
    USABLE_VRAM = 22 * 1024**3

    def test_strips_fit_the_measured_peak_on_one_24gb_gpu(self) -> None:
        rows = tiling.compute_adaptive_strip_height(34066, 54034, 1, gpu_mem_bytes=self.USABLE_VRAM)
        assert rows * 54034 * self.MEASURED_BYTES_PER_PIXEL <= self.USABLE_VRAM

    def test_budget_is_not_below_the_measured_peak(self) -> None:
        assert tiling.GPU_BYTES_PER_PIXEL >= self.MEASURED_BYTES_PER_PIXEL


def _fake_gpu_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the CuPy names the tiled compute touches around its tiles."""
    import contextlib
    import types

    cp = types.SimpleNamespace(
        array=np.array,
        float32=np.float32,
        cuda=types.SimpleNamespace(Device=lambda _gpu: contextlib.nullcontext()),
    )
    ndimage = types.SimpleNamespace(uniform_filter=lambda array, size: array)
    cupyx = types.SimpleNamespace(scipy=types.SimpleNamespace(ndimage=ndimage))
    monkeypatch.setattr(tiling.backend, "cp", cp, raising=False)
    monkeypatch.setattr(tiling.backend, "cupyx", cupyx, raising=False)


class _TileFailed(Exception):
    pass


def _fail(*_args: object, **_kwargs: object) -> NoReturn:
    raise _TileFailed


def test_stream_channels_closes_the_mask_store_when_a_channel_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zarr

    path = write_mask_zip(
        tmp_path / "cells.zarr.zip",
        {key: np.zeros((64, 64), dtype=np.uint32) for key in ("0", "1")},
    )
    opened: list[zarr.Group] = []
    real_open = tiling.open_zarr

    def _open(zarr_path: Path) -> zarr.Group:
        group = real_open(zarr_path)
        opened.append(group)
        return group

    monkeypatch.setattr(tiling, "open_zarr", _open)
    monkeypatch.setattr(tiling, "compute_channel_maps_tiled", _fail)

    with pytest.raises(_TileFailed):
        tiling.stream_channels(
            [np.zeros((64, 64), dtype=np.uint16), None, None],
            (64, 64),
            8,
            None,
            [0],
            lap_sigma=1.0,
            gpu_mem_bytes=1 << 30,
            cell_masks_path=path,
            heatmap_factor=8,
        )
    assert len(opened) == 1
    assert not holds_open(path), "the cells.zarr.zip handle is still open"


class _WarmupFailed(Exception):
    pass


def test_a_failed_cupy_warm_up_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_gpu_backend(monkeypatch)

    def _array(*_args: object, **_kwargs: object) -> NoReturn:
        raise _WarmupFailed

    monkeypatch.setattr(tiling.backend.cp, "array", _array)
    channel = np.zeros((64, 64), dtype=np.uint16)
    with pytest.raises(_WarmupFailed):
        tiling.compute_channel_maps_tiled(
            channel,
            channel.shape,
            5,
            [0],
            gpu_mem_bytes=1 << 30,
            consumers=[],
            plane_prefix="dapi",
            lap_sigma=1.0,
        )


def test_the_tile_pass_writes_no_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys
    import types

    _fake_gpu_backend(monkeypatch)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    (tmp_path / "include").mkdir()
    nvidia = types.ModuleType("nvidia")
    runtime = types.ModuleType("nvidia.cuda_runtime")
    runtime.__path__ = [str(tmp_path)]  # a CUDA runtime wheel with headers
    monkeypatch.setattr(nvidia, "cuda_runtime", runtime, raising=False)
    monkeypatch.setitem(sys.modules, "nvidia", nvidia)
    monkeypatch.setitem(sys.modules, "nvidia.cuda_runtime", runtime)
    monkeypatch.setattr(tiling, "compute_channel_maps_on_gpu", _fail)
    before = dict(os.environ)
    channel = np.zeros((64, 64), dtype=np.uint16)
    with pytest.raises(_TileFailed):
        tiling.compute_channel_maps_tiled(
            channel,
            channel.shape,
            5,
            [0],
            gpu_mem_bytes=1 << 30,
            consumers=[],
            plane_prefix="dapi",
            lap_sigma=1.0,
        )
    assert dict(os.environ) == before


def test_stream_channels_names_a_missing_mask_array(tmp_path: Path) -> None:
    from savier.exceptions import BundleError

    path = write_mask_zip(tmp_path / "cells.zarr.zip", {"0": np.zeros((64, 64), dtype=np.uint32)})
    with pytest.raises(BundleError, match=r"cells\.zarr\.zip has no masks/1 array"):
        tiling.stream_channels(
            [np.zeros((64, 64), dtype=np.uint16), None, None],
            (64, 64),
            8,
            None,
            [0],
            lap_sigma=1.0,
            gpu_mem_bytes=1 << 30,
            cell_masks_path=path,
            heatmap_factor=8,
        )


L4_VRAM = 24 * 1024**3


def _rounds(height: int, rows: int, n_gpus: int) -> int:
    """Strips per GPU, rounded up."""
    return math.ceil(math.ceil(height / rows) / n_gpus)


class TestAlignedStripHeight:
    """Strips cut on the consumer blocks keep to the VRAM budget and add no round."""

    @pytest.mark.parametrize(
        ("height", "width", "n_gpus"),
        [(30000, 25000, 1), (12000, 10000, 2), (50000, 40000, 4), (50000, 40000, 8), (100, 64, 4)],
    )
    def test_aligned_strips_fit_and_take_no_more_rounds(
        self, height: int, width: int, n_gpus: int
    ) -> None:
        free = tiling.compute_adaptive_strip_height(height, width, n_gpus, L4_VRAM)
        rows = tiling.compute_adaptive_strip_height(height, width, n_gpus, L4_VRAM, align=256)
        assert rows % 256 == 0 or rows == height
        assert rows * width * tiling.GPU_BYTES_PER_PIXEL <= 0.65 * L4_VRAM
        assert _rounds(height, rows, n_gpus) <= _rounds(height, free, n_gpus)

    def test_a_block_that_does_not_fit_the_budget_raises(self) -> None:
        with pytest.raises(RuntimeError, match="needs .* GB of GPU memory, more than the budget"):
            tiling.compute_adaptive_strip_height(50000, 40000, 1, 1 << 28, align=256)


class _Aligned:
    """A consumer that only asks for a write alignment."""

    wants_untrimmed = False
    wants_device_mean = False
    wants_device_focus = False
    reads_host_mean = False
    write_alignment = 256

    def spawn(self) -> _Aligned:
        return _Aligned()

    def consume(self, tile_spec: dict[str, int], maps: dict[str, Any]) -> NoReturn:
        raise _TileFailed

    def merge(self, other: _Aligned) -> None:
        pass


def test_the_tile_pass_raises_when_a_consumer_block_does_not_fit_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_gpu_backend(monkeypatch)
    monkeypatch.setattr(tiling, "compute_channel_maps_on_gpu", _fail)
    channel = np.zeros((1024, 64), dtype=np.uint16)
    budget = 100 * 64 * tiling.GPU_BYTES_PER_PIXEL  # ~150 rows at the 0.65 utilisation
    with pytest.raises(RuntimeError, match="more than the budget"):
        tiling.compute_channel_maps_tiled(
            channel,
            channel.shape,
            5,
            [0],
            gpu_mem_bytes=budget,
            consumers=[_Aligned()],
            plane_prefix="dapi",
            lap_sigma=1.0,
        )


def test_the_tile_pass_writes_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import types

    _fake_gpu_backend(monkeypatch)
    monkeypatch.setattr(
        tiling.backend.cp,
        "cuda",
        types.SimpleNamespace(Device=lambda _gpu: contextlib.nullcontext()),
        raising=False,
    )
    monkeypatch.setattr(tiling, "compute_channel_maps_on_gpu", lambda *a, **k: {})
    monkeypatch.chdir(tmp_path)
    channel = np.zeros((64, 64), dtype=np.uint16)
    tiling.compute_channel_maps_tiled(
        channel,
        channel.shape,
        5,
        [0],
        gpu_mem_bytes=1 << 30,
        consumers=[],
        plane_prefix="dapi",
        lap_sigma=1.0,
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("window", "overlap"),
    [
        # window 5, sigma 6: the LoG halo 5 // 2 + 24 + 1 = 27 is wider than the ROI
        # reach 5 - 1 + 5 // 2 = 6, so the LoG halo sets the overlap
        (5, 5 // 2 + 24 + 1),
        # window 35 (the default tile), sigma 6: the ROI reach 35 - 1 + 35 // 2 = 51 is
        # wider than the LoG halo 35 // 2 + 24 + 1 = 42, so the ROI reach sets it
        (35, 35 - 1 + 35 // 2),
    ],
)
def test_the_tiles_carry_the_widest_halo_their_maps_need(
    monkeypatch: pytest.MonkeyPatch, window: int, overlap: int
) -> None:
    _fake_gpu_backend(monkeypatch)
    monkeypatch.setattr(tiling, "compute_channel_maps_on_gpu", _fail)
    overlaps: list[int] = []
    real_grid = tiling.compute_tile_grid

    def _grid(height: int, width: int, tile_size: int, overlap: int) -> list[dict[str, int]]:
        overlaps.append(overlap)
        return real_grid(height, width, tile_size, overlap)

    monkeypatch.setattr(tiling, "compute_tile_grid", _grid)
    channel = np.zeros((256, 64), dtype=np.uint16)
    with pytest.raises(_TileFailed):
        tiling.compute_channel_maps_tiled(
            channel,
            channel.shape,
            window,
            [0],
            include_laplacian=True,
            gpu_mem_bytes=1 << 30,
            consumers=[],
            plane_prefix="dapi",
            lap_sigma=6.0,
        )
    assert overlaps == [overlap]


class TestTilePathsOnANumpyGpu:
    """The GPU tile path, run on a numpy-backed CuPy, samples the whole-image CPU maps."""

    SHAPES = [(300, 280, 35, 60), (129, 513, 25, 40), (517, 409, 35, 45)]
    SIGMA = 1.0

    @staticmethod
    def _image(height: int, width: int) -> NDArray[np.uint16]:
        rng = np.random.default_rng(0)
        return (rng.gamma(2.0, 300.0, size=(height, width)) + 50).astype(np.uint16)

    @staticmethod
    def _budget(width: int, rows: int) -> int:
        # VRAM for strips of about *rows* rows at the 0.65 utilisation
        return 48 * width * rows * 100 // 65

    @pytest.mark.parametrize("n_gpus", [1, 3])
    @pytest.mark.parametrize(("height", "width", "roi", "rows"), SHAPES)
    def test_the_streamed_path_samples_the_cpu_maps(
        self,
        monkeypatch: pytest.MonkeyPatch,
        height: int,
        width: int,
        roi: int,
        rows: int,
        n_gpus: int,
    ) -> None:
        from skimage.transform import downscale_local_mean

        from savier.imageqc.focus import compute_ccfs_map, compute_laplacian_variance_map
        from savier.imageqc.grid import compute_roi_grid
        from tests import helpers_numpy_cupy

        helpers_numpy_cupy.install(monkeypatch)
        img = self._image(height, width)
        out = tiling.stream_channels(
            [img, None, None],
            img.shape,
            roi,
            roi,
            list(range(n_gpus)),
            lap_sigma=self.SIGMA,
            gpu_mem_bytes=self._budget(width, rows),
            cell_masks_path=None,
            heatmap_factor=8,
        )
        focus_map, mean_map = compute_ccfs_map(img, roi)
        lap_var = compute_laplacian_variance_map(img, roi, lap_sigma=self.SIGMA)
        *_, cx, cy = compute_roi_grid(height, width, roi, roi)
        assert np.array_equal(out.presampled["dapi_focus_map"], focus_map[cy, cx])
        assert np.array_equal(out.presampled["dapi_mean_map"], mean_map[cy, cx])
        assert np.array_equal(out.presampled["dapi_lap_var_map"], lap_var[cy, cx])
        assert out.focus_heatmap is not None
        assert np.array_equal(out.focus_heatmap, downscale_local_mean(focus_map, 8))

    def test_a_gpu_runs_one_tile_at_a_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import collections
        import threading
        import time

        from savier.imageqc import focus
        from savier.imageqc.accumulators import CentrePixelSampler
        from tests import helpers_numpy_cupy

        helpers_numpy_cupy.install(monkeypatch)
        active: collections.Counter[int]
        peak: collections.Counter[int]
        active, peak = collections.Counter(), collections.Counter()
        lock = threading.Lock()
        calls = [0]

        def _counted(
            tile: NDArray[np.generic], window: int, gpu_id: int, *args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            with lock:
                first = calls[0] == 0
                calls[0] += 1
                active[gpu_id] += 1
                peak[gpu_id] = max(peak[gpu_id], active[gpu_id])
            time.sleep(0.3 if first else 0.01)  # the first tile of GPU 0 is slow
            try:
                return focus.compute_channel_maps_on_gpu(tile, window, gpu_id, *args, **kwargs)
            finally:
                with lock:
                    active[gpu_id] -= 1

        monkeypatch.setattr(tiling, "compute_channel_maps_on_gpu", _counted)
        img = self._image(400, 100)
        consumers = [CentrePixelSampler(np.array([17]), np.array([17]), ["focus_map"])]
        tiling.compute_channel_maps_tiled(
            img,
            img.shape,
            35,
            [0, 1],
            plane_prefix="dapi",
            lap_sigma=self.SIGMA,
            gpu_mem_bytes=self._budget(100, 50),
            consumers=consumers,
        )
        assert calls[0] > 2 and max(peak.values()) == 1, dict(peak)
