"""The tile grid and the streamed, tiled multi-GPU compute."""

from __future__ import annotations

import contextlib
import logging
import math
import queue
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from savier.imageqc import backend
from savier.imageqc.accumulators import (
    BlockMeanAccumulator,
    CentrePixelSampler,
    LabeledSumAccumulator,
    RoiOtsuSnrAccumulator,
)
from savier.imageqc.focus import compute_channel_maps_on_gpu
from savier.imageqc.grid import compute_roi_grid
from savier.imageqc.morphology_io import label_plane, open_zarr
from savier.memory import log_mem
from savier.stats import percent

logger = logging.getLogger(__name__)


# GPU bytes per pixel of compute_channel_maps_on_gpu; it sizes the tiles and strips.
GPU_BYTES_PER_PIXEL = 48
#: Share of one GPU's memory that a strip may use.
GPU_TARGET_UTILIZATION = 0.65
#: Fewest strips per GPU, when the image has enough rows.
MIN_STRIPS_PER_GPU = 2


def compute_adaptive_strip_height(
    height: int,
    width: int,
    n_gpus: int,
    gpu_mem_bytes: int | None = None,
    align: int = 1,
) -> int:
    """Rows per full-width strip that fit the VRAM budget, a multiple of *align*.

    The strips are as few as the budget allows, at least ``n_gpus *
    MIN_STRIPS_PER_GPU`` when the image has that many *align*-row units, and their
    count is rounded up to a multiple of the GPU count. The height is the smallest
    multiple of *align* (or the whole image) that covers the image in that many
    strips, so it never exceeds the budget and the number of rounds per GPU does
    not grow.

    Raises:
        RuntimeError: If one *align*-row strip does not fit the VRAM budget.
    """
    if gpu_mem_bytes is None:
        gpu_mem_bytes = backend.cp.cuda.Device(0).mem_info[1]

    max_pixels = int(gpu_mem_bytes * GPU_TARGET_UTILIZATION / GPU_BYTES_PER_PIXEL)
    budget = max_pixels // max(width, 1)
    unit = min(align, height)
    if budget < unit:
        raise RuntimeError(
            f"a strip of {unit} rows x {width} px needs "
            f"{unit * width * GPU_BYTES_PER_PIXEL / 1024**3:.2f} GB of GPU memory, more than "
            f"the budget of {max_pixels * GPU_BYTES_PER_PIXEL / 1024**3:.2f} GB "
            f"({GPU_TARGET_UTILIZATION:.0%} of {gpu_mem_bytes / 1024**3:.2f} GB)"
        )
    budget = budget // unit * unit
    n_units = -(-height // unit)
    wanted = max(n_gpus * MIN_STRIPS_PER_GPU, 1)
    n_strips = max(-(-height // budget), min(wanted, n_units))
    n_strips = min(-(-n_strips // n_gpus) * n_gpus, n_units)
    rows = -(-height // n_strips)
    rows = -(-rows // unit) * unit
    return int(min(rows, height))


def compute_tile_grid(
    height: int,
    width: int,
    tile_size: int,
    overlap: int,
) -> list[dict[str, int]]:
    """Compute the full-width row strips of tiled convolution.

    Each strip has a "write" region (non-overlapping, covers full image) and a "read"
    region (expanded by overlap on top and bottom, clipped to image bounds). The write
    region of a full-width strip is one contiguous byte range.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        tile_size: Core strip height (before overlap).
        overlap: Border rows to add for convolution safety.

    Returns:
        List of tile spec dicts with keys: read_y0, read_y1, read_x0, read_x1,
        write_y0, write_y1, write_x0, write_x1, trim_top, trim_bottom,
        trim_left, trim_right.
    """
    tiles = []
    for wy0 in range(0, height, tile_size):
        wy1 = min(wy0 + tile_size, height)
        ry0 = max(0, wy0 - overlap)
        ry1 = min(height, wy1 + overlap)
        tiles.append(
            {
                "read_y0": ry0,
                "read_y1": ry1,
                "read_x0": 0,
                "read_x1": width,
                "write_y0": wy0,
                "write_y1": wy1,
                "write_x0": 0,
                "write_x1": width,
                "trim_top": wy0 - ry0,
                "trim_bottom": ry1 - wy1,
                "trim_left": 0,
                "trim_right": 0,
            }
        )
    return tiles


class TileConsumer(Protocol):
    """A reduction that the tile dispatcher folds each computed tile into.

    ``consume`` gets the trimmed maps of a tile (its write region), or the untrimmed
    maps (with the halo) when ``wants_untrimmed``. Each dispatcher thread folds into
    its own ``spawn()`` copy; after the dispatch the copies are ``merge``d into the
    original. The copies hold disjoint parts, so the merge order does not change the
    result. Tile write regions start on a multiple of every consumer's
    ``write_alignment``. ``wants_device_mean`` / ``wants_device_focus`` keep those
    maps on the GPU for the consumer; ``reads_host_mean`` keeps the host mean map when
    a device mean map is kept.
    """

    wants_untrimmed: bool
    wants_device_mean: bool
    wants_device_focus: bool
    reads_host_mean: bool
    write_alignment: int

    def consume(self, tile_spec: dict[str, int], maps: dict[str, Any]) -> None: ...

    def spawn(self) -> Any: ...

    def merge(self, other: Any) -> None: ...


def _log_gpu_balance(timings: list[tuple[int, float]], label: str) -> None:
    """Log per-GPU occupancy: tiles folded and seconds spent per device."""
    if not timings:
        return
    per_gpu: dict[int, list[float]] = {}
    for gpu_id, seconds in timings:
        per_gpu.setdefault(gpu_id, []).append(seconds)
    busiest = max(sum(v) for v in per_gpu.values()) or 1.0
    for gpu_id in sorted(per_gpu):
        secs = per_gpu[gpu_id]
        total = sum(secs)
        logger.info(
            f"  [TIMING] {label} GPU {gpu_id}: {len(secs)} tiles, "
            f"{total:.1f}s busy ({percent(total, busiest):.0f}% of busiest)"
        )


def _compute_tile(
    channel_data: Any,
    tile_spec: dict[str, int],
    window_size: int,
    gpu_id: int,
    include_laplacian: bool,
    lap_sigma: float,
    keep_mean_device: bool,
    keep_focus_device: bool,
    drop_mean_host: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute one tile and return its ``(trimmed, untrimmed)`` maps.

    The trimmed maps cover the write region; the untrimmed maps keep the halo, which
    ``RoiOtsuSnrAccumulator`` reads for ROIs that extend up to ``roi_size - 1`` px
    past the write region. Device maps (``focus_map_device`` / ``mean_map_device``)
    are trimmed the same way. The trimmed maps are views of the untrimmed ones.
    """
    tile = np.asarray(
        channel_data[
            tile_spec["read_y0"] : tile_spec["read_y1"],
            tile_spec["read_x0"] : tile_spec["read_x1"],
        ]
    )
    untrimmed = compute_channel_maps_on_gpu(
        tile,
        window_size,
        gpu_id,
        include_laplacian,
        lap_sigma,
        keep_mean_device=keep_mean_device,
        keep_focus_device=keep_focus_device,
        drop_mean_host=drop_mean_host,
    )
    del tile

    top = tile_spec["trim_top"]
    bottom = tile_spec["trim_bottom"]
    left = tile_spec["trim_left"]
    right = tile_spec["trim_right"]
    trimmed = {}
    for key, arr in untrimmed.items():
        height, width = arr.shape
        y_stop = height - bottom if bottom > 0 else height
        x_stop = width - right if right > 0 else width
        trimmed[key] = arr[top:y_stop, left:x_stop]
    return trimmed, untrimmed


def _dispatch_tiles(
    channel_data: Any,
    tiles: list[dict[str, int]],
    window_size: int,
    gpu_ids: list[int],
    include_laplacian: bool,
    lap_sigma: float,
    consumers: Sequence[TileConsumer],
    label: str,
) -> None:
    """Compute every tile on the GPUs, one tile per GPU at a time, and fold it.

    One worker thread per GPU takes a free GPU from a queue, computes a tile on it and
    folds the tile into the thread's own consumer copies; the GPU goes back to the
    queue after the fold. Then the copies are merged into *consumers*. Which thread
    computes which tile changes from run to run, but no merge depends on that.
    ``RoiOtsuSnrAccumulator`` and ``CentrePixelSampler`` own each ROI in exactly one
    tile (the tile whose write region holds the ROI origin or centre; write regions
    do not overlap), so their copies hold disjoint entries.
    ``BlockMeanAccumulator`` and ``LabeledSumAccumulator`` blocks
    lie wholly in one tile, because write origins are aligned to the block size.
    """
    n_gpus = len(gpu_ids)
    gpu_pool: queue.Queue[int] = queue.Queue()
    for gpu in gpu_ids:
        gpu_pool.put(gpu)

    # Per-thread consumer copies, made on the thread's first tile. threading.local()
    # keys a copy to the OS thread that the executor reuses.
    thread_state = threading.local()
    partials: list[list[Any]] = []
    partials_lock = threading.Lock()
    per_consumer_lock = threading.Lock()

    def _thread_consumers() -> list[Any]:
        local = getattr(thread_state, "consumers", None)
        if local is not None:
            return local
        local = [c.spawn() for c in consumers]
        with partials_lock:
            partials.append(local)
        thread_state.consumers = local
        return local

    keep_mean_device = any(c.wants_device_mean for c in consumers)
    keep_focus_device = any(c.wants_device_focus for c in consumers)
    drop_mean_host = keep_mean_device and not any(c.reads_host_mean for c in consumers)

    timings: list[tuple[int, float]] = []
    fold_seconds = 0.0
    per_consumer: dict[str, float] = {}

    def _run_tile(spec: dict[str, int]) -> tuple[int, float, float]:
        gpu_id = gpu_pool.get()
        try:
            # CuPy dispatches to the device that is current in the calling thread, so
            # the thread binds to its GPU for the compute and the fold.
            with backend.cp.cuda.Device(gpu_id):
                t0 = time.perf_counter()
                trimmed, untrimmed = _compute_tile(
                    channel_data,
                    spec,
                    window_size,
                    gpu_id,
                    include_laplacian,
                    lap_sigma,
                    keep_mean_device,
                    keep_focus_device,
                    drop_mean_host,
                )
                compute_seconds = time.perf_counter() - t0

                t1 = time.perf_counter()
                local_per: dict[str, float] = {}
                for consumer in _thread_consumers():
                    t_c = time.perf_counter()
                    consumer.consume(spec, untrimmed if consumer.wants_untrimmed else trimmed)
                    name = type(consumer).__name__
                    local_per[name] = local_per.get(name, 0.0) + (time.perf_counter() - t_c)
                fold = time.perf_counter() - t1
                del trimmed, untrimmed
            with per_consumer_lock:
                for name, seconds in local_per.items():
                    per_consumer[name] = per_consumer.get(name, 0.0) + seconds
            return gpu_id, compute_seconds, fold
        finally:
            gpu_pool.put(gpu_id)

    t_dispatch = time.perf_counter()
    logger.info(f"    {label}: {len(tiles)} tiles on {n_gpus} GPU(s), one tile per GPU")
    with ThreadPoolExecutor(max_workers=n_gpus) as executor:
        for gpu_id, compute_seconds, fold in executor.map(_run_tile, tiles):
            timings.append((gpu_id, compute_seconds))
            fold_seconds += fold

    for local_consumers in partials:
        for target, part in zip(consumers, local_consumers, strict=True):
            target.merge(part)

    elapsed = time.perf_counter() - t_dispatch
    logger.info(
        f"  [TIMING] {label} tiled compute ({len(tiles)} tiles, {n_gpus} GPU): {elapsed:.1f}s"
    )
    logger.info(
        f"  [TIMING] {label} folding: {fold_seconds:.1f}s "
        f"({percent(fold_seconds, max(elapsed, 1e-9)):.0f}% of wall clock)"
    )
    for name, seconds in sorted(per_consumer.items(), key=lambda kv: -kv[1]):
        logger.info(
            f"  [TIMING] {label} fold {name}: {seconds:.1f}s "
            f"({percent(seconds, max(fold_seconds, 1e-9)):.0f}% of folding)"
        )
    _log_gpu_balance(timings, label)


def compute_channel_maps_tiled(
    channel_data: Any,
    image_shape: tuple[int, int],
    window_size: int,
    gpu_ids: list[int],
    include_laplacian: bool = False,
    gpu_mem_bytes: int | None = None,
    *,
    consumers: Sequence[TileConsumer],
    plane_prefix: str,
    lap_sigma: float,
) -> None:
    """Fold the focus maps of one channel into *consumers*, tile by tile, on the GPUs.

    Tiles the image in full-width row strips with convolution-safe overlap, sized to
    fit GPU memory, and dispatches them with :func:`_dispatch_tiles`, one tile per GPU
    at a time.

    Args:
        channel_data: Array-like (LazyTiffChannel or numpy) with shape matching image_shape.
        image_shape: (height, width).
        window_size: Convolution window size.
        gpu_ids: List of CUDA device IDs.
        include_laplacian: Also compute Laplacian variance.
        lap_sigma: Gaussian sigma for LoG.
        gpu_mem_bytes: Total GPU VRAM in bytes. Auto-detected if None.
        plane_prefix: Log label of this channel.
        consumers: Tile consumers to fold each tile into; each tile is dropped after.
    """
    H, W = image_shape
    n_gpus = len(gpu_ids)
    # The base overlap, window_size, covers the uniform_filter radius
    # (window_size // 2); the two rules below widen it for the streamed ROIs and for
    # the LoG.
    overlap = window_size
    # The consumers need more than the convolution radius. RoiOtsuSnrAccumulator
    # reads ROI windows out of the *untrimmed* tile, and it claims an ROI by its top
    # edge y1, so the window reaches `roi_size - 1` px past write_y1, while
    # uniform_filter's reflect padding corrupts the last `window_size // 2` rows of
    # the read region. The overlap therefore has to cover the ROI side.
    roi_reach = window_size  # ROI side length; grid stride defaults to roi_size
    overlap = max(overlap, roi_reach - 1 + window_size // 2)
    # The LoG needs window_size//2 (uniform_filter) + ~4*lap_sigma+1 (Gaussian+Laplace)
    # of halo, so that the DAPI lap_var map equals the whole-image result at seams.
    if include_laplacian:
        overlap = max(overlap, window_size // 2 + int(math.ceil(4 * lap_sigma)) + 1)

    # Strip boundaries fall on a multiple of every consumer's write_alignment (the
    # heatmap blocks of BlockMeanAccumulator, the label blocks of
    # LabeledSumAccumulator), so no block straddles two strips.
    align_writes_to = 1
    for consumer in consumers:
        align_writes_to = math.lcm(align_writes_to, int(consumer.write_alignment))
    strip_height = compute_adaptive_strip_height(H, W, n_gpus, gpu_mem_bytes, align=align_writes_to)
    tiles = compute_tile_grid(H, W, strip_height, overlap)

    logger.info(
        f"    Tiled processing: {len(tiles)} row strip(s) "
        f"({strip_height}x{W}px), {n_gpus} GPU(s), overlap={overlap}px"
    )

    # Warm up the CuPy kernel cache in the main thread.
    _warmup = backend.cp.array([1.0], dtype=backend.cp.float32)
    backend.cupyx.scipy.ndimage.uniform_filter(_warmup.reshape(1, 1), size=1)
    del _warmup

    args = (channel_data, tiles, window_size, gpu_ids, include_laplacian, lap_sigma)
    _dispatch_tiles(*args, consumers, f"{plane_prefix} streamed")
    read_s = float(getattr(channel_data, "read_seconds", 0.0))
    decode_s = float(getattr(channel_data, "decode_seconds", 0.0))
    read_gb = float(getattr(channel_data, "read_bytes", 0)) / 1024**3
    logger.info(
        f"  [TIMING] {plane_prefix} read: {read_s:.1f}s "
        f"({read_gb:.2f} GB, {read_gb / max(read_s, 1e-9):.2f} GB/s), "
        f"decode: {decode_s:.1f}s"
    )


@dataclass
class StreamedTileResults:
    """The small reductions that the streamed GPU tile pass keeps of each channel.

    Attributes:
        presampled: One centre pixel per ROI, keyed by map name
            (``dapi_focus_map``, ``boundary_mean_map``, ...). Feeds
            :func:`savier.imageqc.roi.downsample_maps_to_roi_dataframe`'s ``presampled`` argument.
        roi_snr_db: Per-ROI Otsu SNR in dB. Aligned with the ROI grid.
        focus_heatmap: DAPI focus map block-averaged by the ``heatmap_factor`` of
            :func:`stream_channels`.
        nuclear_counts / nuclear_sums: Per-nucleus pixel counts and value sums over
            ``masks/0``, including the ``centroid_*_sum`` keys.
        cell_counts / cell_sums: The same over ``masks/1``, giving cell areas and
            per-cell boundary/IntRNA means.
    """

    presampled: dict[str, NDArray[np.float64]]
    roi_snr_db: NDArray[np.float64] | None = None
    focus_heatmap: NDArray[np.floating] | None = None
    nuclear_counts: NDArray[np.int64] | None = None
    nuclear_sums: dict[str, NDArray[np.float64]] | None = None
    cell_counts: NDArray[np.int64] | None = None
    cell_sums: dict[str, NDArray[np.float64]] | None = None

    @property
    def has_per_cell(self) -> bool:
        return self.nuclear_counts is not None


def stream_channels(
    lazy_channels: Sequence[Any],
    image_shape: tuple[int, int],
    roi_size: int,
    stride: int | None,
    gpu_ids: list[int],
    *,
    lap_sigma: float,
    gpu_mem_bytes: int | None,
    cell_masks_path: Path | None = None,
    heatmap_factor: int,
) -> StreamedTileResults:
    """Run the tiled compute per channel, folding each tile into small reductions.

    The consumers are attached to the tile dispatch, so a tile is reduced and
    dropped as soon as it is computed and no plane is ever allocated.

    Which consumers attach depends on the channel:

    * every channel needs one centre pixel per ROI, for the ROI DataFrame;
    * only DAPI feeds the tile focus heatmap, the Otsu SNR and the per-nucleus CCFS;
    * cell areas are taken from DAPI's pass over ``masks/1``, while boundary and
      IntRNA each contribute their own per-cell mean.

    The label planes stay lazy: ``LabeledSumAccumulator`` slices row blocks out of
    zarr per tile, so neither ``masks/0`` nor ``masks/1`` is materialised.
    """
    x1, x2, y1, y2, cx, cy = compute_roi_grid(image_shape[0], image_shape[1], roi_size, stride)
    logger.info(f"  Streaming mode: {len(cx):,} ROIs, no pixel planes materialised")

    with contextlib.ExitStack() as stack:
        nuclear_plane = cell_plane = None
        if cell_masks_path is not None:
            cell_masks = open_zarr(cell_masks_path)
            stack.callback(cell_masks.store.close)
            nuclear_plane = label_plane(cell_masks, "0", cell_masks_path, image_shape)
            cell_plane = label_plane(cell_masks, "1", cell_masks_path, image_shape)
            logger.info("  Per-cell CCFS will be reduced during the tile pass")

        presampled: dict[str, NDArray[np.float64]] = {}
        nuclear_counts: NDArray[np.int64] | None = None
        nuclear_sums: dict[str, NDArray[np.float64]] | None = None
        cell_counts: NDArray[np.int64] | None = None
        cell_sums: dict[str, NDArray[np.float64]] = {}
        roi_snr_db: NDArray[np.float64] | None = None
        focus_heatmap: NDArray[np.floating] | None = None

        for name, channel_data in (
            ("dapi", lazy_channels[0]),
            ("boundary", lazy_channels[1]),
            ("intrna", lazy_channels[2]),
        ):
            if channel_data is None:
                continue
            is_dapi = name == "dapi"

            sampler = CentrePixelSampler(
                cy, cx, ["focus_map", "mean_map"] + (["lap_var_map"] if is_dapi else [])
            )
            consumers: list[Any] = [sampler]
            nuc: LabeledSumAccumulator | None = None
            cells: LabeledSumAccumulator | None = None
            if is_dapi:
                heat = BlockMeanAccumulator(image_shape, factor=heatmap_factor)
                snr = RoiOtsuSnrAccumulator(y1, y2, x1, x2, image_shape)
                consumers += [heat, snr]
                if nuclear_plane is not None:
                    # CCFS reads only labels > 0 from the nuclear sums.
                    nuc = LabeledSumAccumulator(
                        nuclear_plane,
                        ["focus_map", "mean_map"],
                        include_coords=True,
                        skip_background=True,
                    )
                    cells = LabeledSumAccumulator(cell_plane, [])
                    consumers += [nuc, cells]
            elif cell_plane is not None:
                cells = LabeledSumAccumulator(cell_plane, ["mean_map"])
                consumers.append(cells)

            t_ch = time.perf_counter()
            compute_channel_maps_tiled(
                channel_data,
                image_shape,
                roi_size,
                gpu_ids,
                include_laplacian=is_dapi,
                lap_sigma=lap_sigma,
                gpu_mem_bytes=gpu_mem_bytes,
                plane_prefix=name,
                consumers=consumers,
            )
            logger.info(f"  [TIMING] {name} channel streamed: {time.perf_counter() - t_ch:.1f}s")
            log_mem(f"{name} channel streamed")

            # CentrePixelSampler keys are per-channel ("focus_map"); the ROI DataFrame
            # wants them qualified ("dapi_focus_map").
            for key, values in sampler.finalize().items():
                presampled[f"{name}_{key}"] = values

            if is_dapi:
                focus_heatmap = heat.finalize()
                roi_snr_db = snr.finalize()
            if nuc is not None:
                nuclear_counts, nuclear_sums = nuc.finalize()
            if cells is not None:
                counts, sums = cells.finalize()
                if is_dapi:
                    cell_counts = counts
                else:
                    cell_sums[name] = sums["mean_map"]

        # No index alignment needed: every channel's pass covers the whole image, so each
        # per-label array grows to the same largest label.

    return StreamedTileResults(
        presampled=presampled,
        roi_snr_db=roi_snr_db,
        focus_heatmap=focus_heatmap,
        nuclear_counts=nuclear_counts,
        nuclear_sums=nuclear_sums,
        cell_counts=cell_counts,
        cell_sums=cell_sums or None,
    )
