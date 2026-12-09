"""Tests of savier.imageqc.tiling on two or more CUDA devices."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from savier.imageqc import accumulators, backend, tiling

pytestmark = pytest.mark.gpu(devices=2)


WINDOW = 35


TILE_MEM_BYTES = 64 * 1024 * 1024


SIDE = 1024


ROI = 128


# The map keys the tile pass produces.
SAMPLE_KEYS = ["focus_map", "mean_map"]


def _channel(side: int = SIDE, seed: int = 0) -> NDArray[np.uint16]:
    """Nuclei-like DAPI content."""
    rng = np.random.default_rng(seed)
    img = np.zeros((side, side), dtype=np.float32)
    yy, xx = np.mgrid[0:side, 0:side]
    for _ in range(400):
        cy, cx = rng.uniform(0, side), rng.uniform(0, side)
        rad = rng.uniform(3.0, 7.0)
        img += np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad**2)))
    img += rng.normal(0, 0.02, (side, side)).astype(np.float32)
    return (np.clip(img, 0, None) / np.max(img) * 6000).astype(np.uint16)


def _roi_grid(
    side: int = SIDE, roi: int = ROI
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    starts = np.arange(0, side, roi, dtype=np.int64)
    yy, xx = np.meshgrid(starts, starts, indexing="ij")
    y1, x1 = yy.ravel(), xx.ravel()
    return y1, y1 + roi, x1, x1 + roi, y1 + roi // 2, x1 + roi // 2


def _run(
    channel: NDArray[np.uint16], gpu_ids: Sequence[int], spy_on_devices: bool = False
) -> tuple[accumulators.CentrePixelSampler, list[tuple[int, int]]]:
    """Run the tiled consumer path.

    With *spy_on_devices*, wrap ``RoiOtsuSnrAccumulator.consume`` to record the
    array's device against the thread's current device at fold time, then
    restore it. Returns ``(sampler, observations)``.
    """

    shape = channel.shape
    y1, y2, x1, x2, cy, cx = _roi_grid(shape[0])
    sampler = accumulators.CentrePixelSampler(cy, cx, list(SAMPLE_KEYS))
    snr = accumulators.RoiOtsuSnrAccumulator(y1, y2, x1, x2, shape)

    observations: list[tuple[int, int]] = []
    original = accumulators.RoiOtsuSnrAccumulator.consume
    # Typed Any so the spy can replace the method.
    accumulator_class: Any = accumulators.RoiOtsuSnrAccumulator

    if spy_on_devices:
        import cupy as cp

        lock = threading.Lock()

        def spy(
            self: accumulators.RoiOtsuSnrAccumulator,
            tile_spec: dict[str, int],
            maps: dict[str, Any],
        ) -> None:
            array = maps["mean_map_device"]
            if backend.is_device_array(array):
                with lock:
                    observations.append((int(array.device.id), int(cp.cuda.Device().id)))
            return original(self, tile_spec, maps)

        accumulator_class.consume = spy

    try:
        tiling.compute_channel_maps_tiled(
            channel,
            shape,
            WINDOW,
            list(gpu_ids),
            include_laplacian=False,
            gpu_mem_bytes=TILE_MEM_BYTES,
            consumers=[sampler, snr],
            plane_prefix="dapi",
            lap_sigma=1.0,
        )
    finally:
        accumulator_class.consume = original

    return sampler, observations


def test_the_fold_runs_on_the_card_its_arrays_live_on() -> None:
    _, observations = _run(_channel(), backend.detect_gpu_ids()[:2], spy_on_devices=True)

    assert observations, "no device arrays reached the consumer; the test proves nothing"
    mismatched = [(arr, cur) for arr, cur in observations if arr != cur]
    assert not mismatched, (
        f"{len(mismatched)}/{len(observations)} folds ran on the wrong card "
        f"(array device, current device): {mismatched}"
    )
    assert len({arr for arr, _ in observations}) > 1, (
        "every tile landed on one card; raise the tile count so the pool spreads"
    )


def test_every_roi_is_sampled_exactly_once_across_devices() -> None:
    sampler, _ = _run(_channel(), backend.detect_gpu_ids()[:2])

    for key in SAMPLE_KEYS:
        values = sampler.values[key]
        assert values.size > 0, key
        unsampled = int((~np.isfinite(values)).sum())
        assert unsampled == 0, f"{key}: {unsampled} ROIs never sampled"


def test_sharding_across_devices_is_bit_identical_to_one_device() -> None:
    channel = _channel(seed=1)
    ids = backend.detect_gpu_ids()[:2]

    one_sampler, _ = _run(channel, [ids[0]])
    many_sampler, _ = _run(channel, ids)

    for key in SAMPLE_KEYS:
        np.testing.assert_array_equal(
            one_sampler.values[key],
            many_sampler.values[key],
            err_msg=f"{key} differs between 1 GPU and {len(ids)} GPUs",
        )
