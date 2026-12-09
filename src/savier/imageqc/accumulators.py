"""Tile consumers that fold each computed tile into per-ROI or per-cell state."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from savier.imageqc import backend
from savier.imageqc.backend import device_or_host, is_device_array
from savier.imageqc.morphology_io import LABEL_CHUNK_PIXELS
from savier.imageqc.snr.image import roi_snr_db_windows

#: Upper bound on the rows of a label block.
LABEL_BLOCK_ROWS_MAX = 256
#: An image with at least this many rows holds at least this many label blocks.
LABEL_BLOCKS_MIN = 16


def label_block_rows(height: int, width: int) -> int:
    """Rows of one block of the per-label reduction grid of a ``height x width`` image.

    The largest power of two that is at most ``LABEL_BLOCK_ROWS_MAX``, at most
    ``height // LABEL_BLOCKS_MIN`` and at most ``LABEL_CHUNK_PIXELS`` pixels, and at
    least 1. It depends on the image shape only.
    """
    rows = min(
        LABEL_BLOCK_ROWS_MAX,
        max(1, LABEL_CHUNK_PIXELS // max(width, 1)),
        max(1, height // LABEL_BLOCKS_MIN),
    )
    return 1 << (rows.bit_length() - 1)


class CentrePixelSampler:
    """Sample one pixel per ROI from tiles as they are produced.

    A tile's *trimmed* arrays cover exactly its write region, so an ROI whose
    centre lies in ``[write_y0, write_y1) x [write_x0, write_x1)`` is sampled at
    local offset ``(cy - write_y0, cx - write_x0)``. Write regions are disjoint
    and cover the image (``compute_tile_grid``), so every ROI is sampled exactly once.
    """

    wants_untrimmed = False
    #: This consumer does NOT read the host-side mean map, so the tile pass
    #: may drop that D2H copy. A consumer that needs it must set this True.
    reads_host_mean = False
    #: Row/col multiple this consumer needs its tile write origins to fall on.
    #: 1 means any split is fine.
    write_alignment = 1
    #: Take the focus / mean maps from the GPU (``*_device``) when the tile pass
    #: kept them resident, so the one-pixel-per-ROI gather runs on-device.
    wants_device_focus = True
    wants_device_mean = True

    def __init__(
        self, cy: NDArray[np.integer], cx: NDArray[np.integer], keys: Iterable[str]
    ) -> None:
        self.cy = np.asarray(cy)
        self.cx = np.asarray(cx)
        self.values: dict[str, NDArray[np.float64]] = {
            key: np.full(self.cy.size, np.nan, dtype=np.float64) for key in keys
        }
        # Sanity: every ROI must be claimed by exactly one tile.
        self._claimed = np.zeros(self.cy.size, dtype=np.int8)

    def consume(self, tile_spec: dict[str, int], maps: dict[str, Any]) -> None:
        """Fold one tile's trimmed maps into the per-ROI arrays.

        Each value map is taken device-first (``device_or_host``): the gather runs on
        the resident ``focus_map_device`` / ``mean_map_device`` and only the sampled
        pixels come back to host; a map without a device variant (``lap_var_map``) is
        gathered on the host.
        """
        wy0, wy1 = tile_spec["write_y0"], tile_spec["write_y1"]
        wx0, wx1 = tile_spec["write_x0"], tile_spec["write_x1"]
        inside = (self.cy >= wy0) & (self.cy < wy1) & (self.cx >= wx0) & (self.cx < wx1)
        if not inside.any():
            return
        local_y = self.cy[inside] - wy0
        local_x = self.cx[inside] - wx0
        self._claimed[inside] += 1
        for key in self.values:
            array = device_or_host(maps, key)
            if array is None:
                raise KeyError(f"tile maps have no {key!r} (host) or {key + '_device'!r} map")
            if is_device_array(array):
                # Gather on the device that holds the array.
                with array.device:
                    ly = backend.cp.asarray(local_y)
                    lx = backend.cp.asarray(local_x)
                    sampled = backend.cp.asnumpy(array[ly, lx]).astype(np.float64)
            else:
                sampled = np.asarray(array)[local_y, local_x].astype(np.float64)
            self.values[key][inside] = sampled

    def finalize(self) -> dict[str, NDArray[np.float64]]:
        """Return the per-ROI arrays, checking every ROI was covered once."""
        unclaimed = int((self._claimed == 0).sum())
        duplicated = int((self._claimed > 1).sum())
        if unclaimed or duplicated:
            raise RuntimeError(
                f"ROI coverage is wrong: {unclaimed} ROI(s) claimed by no tile, "
                f"{duplicated} by more than one. Tile write regions must be "
                "disjoint and cover the image."
            )
        return dict(self.values)

    def spawn(self) -> CentrePixelSampler:
        """A fresh, empty sampler sharing this one's ROI grid and keys.

        Used by the tile pass to give each worker thread its own accumulator so
        folds run without a lock; the partials are then reduced with ``merge``.
        """
        return CentrePixelSampler(self.cy, self.cx, list(self.values))

    def merge(self, other: CentrePixelSampler) -> None:
        """Fold a per-worker partial into this one.

        Each ROI is claimed by exactly one tile, hence by exactly one worker, so the
        partials hold DISJOINT per-ROI entries: the merge is a pure overlay of the
        ROIs *other* claimed. The claim counts add so ``finalize`` still verifies
        global coverage.

        Raises:
            RuntimeError: If both partials claimed the same ROI.
        """
        overlap = (self._claimed > 0) & (other._claimed > 0)
        if overlap.any():
            raise RuntimeError(
                f"CentrePixelSampler partials claim overlapping ROIs "
                f"{np.flatnonzero(overlap).tolist()}; tile write regions must be disjoint "
                "(each ROI centre lands in exactly one write region)."
            )
        claimed = other._claimed > 0
        self._claimed += other._claimed
        for key in self.values:
            self.values[key][claimed] = other.values[key][claimed]


class LabeledSumAccumulator:
    """Accumulate per-label ``(count, sum)`` from tiles as they are produced.

    The same per-label reduction as :func:`labeled_sums_chunked`, with the same
    block grid (:func:`label_block_rows`). Each block is reduced with
    ``np.bincount`` on the host maps, and its partial counts and sums are kept, for
    the labels it holds, keyed by the block row. ``finalize`` adds the partials in
    block order. The sums are bit-identical to :func:`labeled_sums_chunked` and do
    not depend on the strip height, the GPU
    count, the device, the thread that folded a tile, or the order of ``merge``.

    State is one partial per block, sized to the labels in that block. The label
    plane is sliced per block, so it is never materialised.
    """

    wants_untrimmed = False
    #: The fold reads the host maps, so the tile pass keeps the host mean map.
    reads_host_mean = True
    wants_device_focus = False
    wants_device_mean = False

    def __init__(
        self,
        label_plane: Any,
        value_keys: Iterable[str],
        include_coords: bool = False,
        skip_background: bool = False,
    ) -> None:
        self.label_plane = label_plane
        self.height, self.width = int(label_plane.shape[0]), int(label_plane.shape[1])
        self.block_rows = label_block_rows(self.height, self.width)
        #: Row multiple tile write origins must fall on: blocks never straddle tiles.
        self.write_alignment = self.block_rows
        self.value_keys = list(value_keys)
        self.include_coords = include_coords
        # Drop label-0 pixels before reducing. Only valid where the caller never reads
        # index 0: the nuclear reduction does `labels[labels > 0]`, but the *cell*
        # reduction reads `cell_counts[0]` as the background pixel count
        # for CellID 0, so it must keep them.
        self.skip_background = skip_background
        self._sum_keys = self.value_keys + (list(_CENTROID_KEYS) if include_coords else [])
        self._blocks: dict[tuple[int, int], _BlockPartial] = {}

    def consume(self, tile_spec: dict[str, int], maps: dict[str, Any]) -> None:
        """Reduce one tile's trimmed host maps into one partial per row block.

        Raises:
            ValueError: If the tile is not a full-width strip of the label plane.
            RuntimeError: If the tile's rows do not start and end on block
                boundaries (or the image's last row), or a block was folded before.
        """
        wy0, wy1 = tile_spec["write_y0"], tile_spec["write_y1"]
        wx0, wx1 = tile_spec["write_x0"], tile_spec["write_x1"]
        if (wx0, wx1) != (0, self.width):
            raise ValueError(
                f"tile columns [{wx0}, {wx1}) are not the full width {self.width} of the "
                "label plane"
            )
        tile_width = wx1 - wx0
        if wy1 <= wy0:
            return
        if wy0 % self.block_rows or (wy1 % self.block_rows and wy1 != self.height):
            raise RuntimeError(
                f"tile rows [{wy0}, {wy1}) are not cut on the {self.block_rows}-row label "
                "blocks; the tile pass aligns writes to write_alignment."
            )
        value_maps = {key: maps[key] for key in self.value_keys}
        for y0 in range(wy0, wy1, self.block_rows):
            y1 = min(y0 + self.block_rows, wy1)
            origin = (y0, wx0)
            if origin in self._blocks:
                raise RuntimeError(f"label block at {origin} folded twice")
            labels: NDArray[Any] = np.asarray(self.label_plane[y0:y1, wx0:wx1]).ravel()
            selected = np.flatnonzero(labels) if self.skip_background else None
            if selected is not None:
                labels = labels[selected]
            totals = _LabelTotals(self._sum_keys)
            # value_maps rows are trimmed to the write region: map row `y0 - wy0` is
            # global row `y0`.
            totals.add_block(
                labels,
                _block_weights(
                    value_maps,
                    slice(y0 - wy0, y1 - wy0),
                    (y0, y1, wx0, tile_width) if self.include_coords else None,
                    selected,
                ),
            )
            present = np.flatnonzero(totals.counts)
            self._blocks[origin] = _BlockPartial(
                present,
                totals.counts[present],
                {key: values[present] for key, values in totals.sums.items()},
            )

    def finalize(self) -> tuple[NDArray[np.int64], dict[str, NDArray[np.float64]]]:
        """Return ``(counts, sums)`` indexed by raw label value, 0 = background.

        Both are sized to the largest label seen, plus one.
        """
        size = 1 + max(
            (int(part.labels[-1]) for part in self._blocks.values() if part.labels.size),
            default=0,
        )
        counts: NDArray[np.int64] = np.zeros(size, dtype=np.int64)
        sums: dict[str, NDArray[np.float64]] = {
            key: np.zeros(size, dtype=np.float64) for key in self._sum_keys
        }
        for origin in sorted(self._blocks):
            part = self._blocks[origin]
            counts[part.labels] += part.counts
            for key, values in part.sums.items():
                sums[key][part.labels] += values
        return counts, sums

    def spawn(self) -> LabeledSumAccumulator:
        """A fresh, empty accumulator sharing this one's label plane and keys.

        Used by the tile pass to give each worker thread its own accumulator so
        folds run without a lock; the partials are then reduced with ``merge``. The
        label plane is shared by reference (read-only, per-tile slices), not copied.
        """
        return LabeledSumAccumulator(
            self.label_plane,
            self.value_keys,
            include_coords=self.include_coords,
            skip_background=self.skip_background,
        )

    def merge(self, other: LabeledSumAccumulator) -> None:
        """Take over the block partials of *other*.

        Raises:
            RuntimeError: If both hold a partial for the same block.
        """
        twice = self._blocks.keys() & other._blocks.keys()
        if twice:
            raise RuntimeError(f"label blocks at {sorted(twice)} folded twice")
        self._blocks.update(other._blocks)


class BlockMeanAccumulator:
    """Build a factor-``f`` down-sampled canvas from tiles, matching skimage.

    ``downscale_local_mean`` zero-pads incomplete blocks and divides by the
    *full* block size, so accumulating per-block sums and dividing by
    ``factor**2`` reproduces it **bit-exactly**, including the partial final block.

    Bit-exactness has two requirements:

    * The same precision. This class reduces in whatever dtype it is handed and
      must not widen it.
    * The same *grouping*: every block reduced by one addition chain, never as two
      partials summed across a tile seam. The dispatcher arranges that by aligning
      write boundaries to ``factor``, which it reads from ``write_alignment``, and
      ``consume`` refuses an unaligned write.

    State is the ``(H/f, W/f)`` canvas.
    """

    wants_untrimmed = False
    #: This consumer does NOT read the host-side mean map, so the tile pass
    #: may drop that D2H copy. A consumer that needs it must set this True.
    reads_host_mean = False
    #: It reduces the host focus map, so no map stays on the GPU for it.
    wants_device_focus = False
    wants_device_mean = False

    def __init__(
        self,
        shape: tuple[int, int],
        factor: int,
    ) -> None:
        self.factor = int(factor)
        # Blocks must not straddle tiles, so the dispatcher must land write origins on
        # multiples of the factor.
        self.write_alignment = self.factor
        #: dtype of the first array consumed; the canvas is returned in it.
        self._out_dtype: np.dtype | None = None
        self.shape = (int(shape[0]), int(shape[1]))
        rows = -(-self.shape[0] // self.factor)  # ceil
        cols = -(-self.shape[1] // self.factor)
        self.sums = np.zeros((rows, cols), dtype=np.float64)

    def consume(self, tile_spec: dict[str, int], maps: dict[str, Any]) -> None:
        """Fold this tile's trimmed host ``focus_map`` into the block canvas.

        Reduces each block with a single reshape, matching ``downscale_local_mean``'s own
        grouping and summation order. That requires every block to lie wholly inside
        one tile, which the dispatcher guarantees by aligning write boundaries to
        ``factor``; the check below is that contract, and it raises.

        The image's own trailing rows and columns may still form a partial block; those
        are zero-padded exactly as skimage pads.

        Raises:
            KeyError: If *maps* holds no ``"focus_map"``.
            RuntimeError: If the tile's write origin is not on the block grid.
        """
        array = maps["focus_map"]
        # Reduce in the input's dtype, never a wider one.
        values = np.asarray(array)
        if self._out_dtype is None:
            # The canvas must come out in the dtype downscale_local_mean would have
            # produced.
            self._out_dtype = (
                values.dtype
                if np.issubdtype(values.dtype, np.floating)
                else np.dtype(np.float64)  # skimage's np.mean promotes integers
            )
        wy0, wx0 = tile_spec["write_y0"], tile_spec["write_x0"]
        f = self.factor
        if wy0 % f or wx0 % f:
            raise RuntimeError(
                f"tile write origin ({wy0}, {wx0}) is not aligned to the heatmap block "
                f"size {f}: blocks would straddle tiles and the canvas would stop "
                "matching downscale_local_mean exactly. compute_channel_maps_tiled "
                "aligns tile writes to each consumer's write_alignment."
            )
        pad_y = (-values.shape[0]) % f
        pad_x = (-values.shape[1]) % f
        if pad_y or pad_x:
            values = np.pad(values, ((0, pad_y), (0, pad_x)), mode="constant")
        blocks = values.reshape(values.shape[0] // f, f, values.shape[1] // f, f).sum(axis=(1, 3))
        r0, c0 = wy0 // f, wx0 // f
        self.sums[r0 : r0 + blocks.shape[0], c0 : c0 + blocks.shape[1]] += blocks

    def finalize(self) -> NDArray[np.floating]:
        """Return the block means, identical to ``downscale_local_mean`` in value *and*
        dtype.
        """
        means = self.sums / float(self.factor * self.factor)
        if self._out_dtype is not None and means.dtype != self._out_dtype:
            means = means.astype(self._out_dtype)
        return means

    def spawn(self) -> BlockMeanAccumulator:
        """A fresh, empty canvas of the same shape and factor.

        Used by the tile pass to give each worker thread its own accumulator so
        folds run without a lock; the partials are then reduced with ``merge``.
        """
        return BlockMeanAccumulator(self.shape, factor=self.factor)

    def merge(self, other: BlockMeanAccumulator) -> None:
        """Fold a per-worker partial canvas into this one.

        Write origins are aligned to ``factor`` (the dispatcher enforces it via
        ``write_alignment``), so every block lies wholly inside one tile and hence
        one worker. The per-worker canvases are therefore DISJOINT -- each block is
        non-zero in exactly one partial -- so the element-wise add is a pure overlay
        (``0.0 + x == x``).
        """
        self.sums += other.sums
        if other._out_dtype is not None:
            if self._out_dtype is not None and self._out_dtype != other._out_dtype:
                raise RuntimeError(
                    f"BlockMeanAccumulator partials disagree on output dtype "
                    f"({self._out_dtype} vs {other._out_dtype}); every tile's map "
                    "must have the same dtype."
                )
            self._out_dtype = other._out_dtype


class RoiOtsuSnrAccumulator:
    """Per-ROI Otsu SNR in dB, computed on the GPU from tiles as they are produced.

    The tile pass hands over the tile's device mean map (a CuPy array under
    ``"mean_map_device"``, with non-finite pixels set to 0). The windows go through
    :func:`savier.imageqc.snr.image.roi_snr_db_windows` (``xp=cp``), and only the
    per-ROI dB vector comes back to the host.

    Unlike the other consumers this one needs the **untrimmed** tile: an ROI is
    owned by the tile whose write region contains its top-left corner, and its
    window then extends up to ``roi_size - 1`` px beyond that write region. The
    read region extends by ``overlap``, so the window is covered only when
    ``overlap >= roi_size - 1``; a violation raises.
    """

    #: Tells the tile dispatcher to hand this consumer the haloed tile.
    wants_untrimmed = True
    #: This consumer does NOT read the host-side mean map, so the tile pass
    #: may drop that D2H copy. A consumer that needs it must set this True.
    reads_host_mean = False
    #: Tells the tile dispatcher to keep the tile's mean map on the GPU and pass
    #: the device array (``"mean_map_device"``) so the Otsu SNR folds on-device.
    wants_device_mean = True
    wants_device_focus = False
    write_alignment = 1

    def __init__(
        self,
        y1: NDArray[np.integer],
        y2: NDArray[np.integer],
        x1: NDArray[np.integer],
        x2: NDArray[np.integer],
        image_shape: tuple[int, int],
    ) -> None:
        self.y1 = np.asarray(y1, dtype=np.int64)
        self.y2 = np.asarray(y2, dtype=np.int64)
        self.x1 = np.asarray(x1, dtype=np.int64)
        self.x2 = np.asarray(x2, dtype=np.int64)
        self.height, self.width = int(image_shape[0]), int(image_shape[1])
        self.db = np.full(self.y1.size, np.nan, dtype=np.float64)
        self._claimed = np.zeros(self.y1.size, dtype=np.int8)

    def consume(self, tile_spec: dict[str, int], maps: dict[str, Any]) -> None:
        """Fold this tile's *untrimmed* (haloed) device mean map into the dB array.

        Raises:
            KeyError: If *maps* holds no ``"mean_map_device"``.
            RuntimeError: If an owned ROI window is not inside the read region.
        """
        array = maps["mean_map_device"]

        ry0, ry1 = tile_spec["read_y0"], tile_spec["read_y1"]
        rx0, rx1 = tile_spec["read_x0"], tile_spec["read_x1"]
        wy0, wy1 = tile_spec["write_y0"], tile_spec["write_y1"]
        wx0, wx1 = tile_spec["write_x0"], tile_spec["write_x1"]

        owned = (self.y1 >= wy0) & (self.y1 < wy1) & (self.x1 >= wx0) & (self.x1 < wx1)
        owned_idx = np.flatnonzero(owned)
        if owned_idx.size == 0:
            return

        # Clip each owned window to the image.
        y_start = np.maximum(0, self.y1[owned_idx])
        x_start = np.maximum(0, self.x1[owned_idx])
        y_stop = np.minimum(self.height, self.y2[owned_idx])
        x_stop = np.minimum(self.width, self.x2[owned_idx])
        self._claimed[owned_idx] += 1

        valid = (y_stop > y_start) & (x_stop > x_start)
        # The read region must cover every non-empty window.
        covered = (ry0 <= y_start) & (y_stop <= ry1) & (rx0 <= x_start) & (x_stop <= rx1)
        bad = np.flatnonzero(valid & ~covered)
        if bad.size:
            b = int(bad[0])
            raise RuntimeError(
                f"ROI window [{int(y_start[b])}:{int(y_stop[b])}, "
                f"{int(x_start[b])}:{int(x_stop[b])}] is not covered by its tile's "
                f"read region [{ry0}:{ry1}, {rx0}:{rx1}]. The tile overlap must be "
                "at least the ROI size minus 1."
            )

        # Window bounds relative to the read region.
        pos = np.flatnonzero(valid)
        y0r = y_start[pos] - ry0
        x0r = x_start[pos] - rx0
        y1r = y_stop[pos] - ry0
        x1r = x_stop[pos] - rx0

        # Every CuPy op runs on the device that holds the array.
        with array.device:
            self.db[owned_idx[pos]] = roi_snr_db_windows(array, y0r, y1r, x0r, x1r, xp=backend.cp)

    def finalize(self) -> NDArray[np.float64]:
        """Return the per-ROI dB array, checking each ROI was claimed once."""
        unclaimed = int((self._claimed == 0).sum())
        duplicated = int((self._claimed > 1).sum())
        if unclaimed or duplicated:
            raise RuntimeError(
                f"ROI coverage is wrong: {unclaimed} claimed by no tile, "
                f"{duplicated} by more than one."
            )
        return self.db

    def spawn(self) -> RoiOtsuSnrAccumulator:
        """A fresh, empty accumulator sharing this one's ROI geometry.

        Used by the tile pass to give each worker thread its own accumulator so
        folds run without a lock; the partials are then reduced with ``merge``.
        """
        return RoiOtsuSnrAccumulator(self.y1, self.y2, self.x1, self.x2, (self.height, self.width))

    def merge(self, other: RoiOtsuSnrAccumulator) -> None:
        """Fold a per-worker partial into this one.

        An ROI is owned by the single tile whose write region holds its top-left
        corner, so partials hold DISJOINT per-ROI dB entries: the merge overlays the
        ROIs *other* computed. The claim counts add so ``finalize`` still verifies global coverage.

        Raises:
            RuntimeError: If both partials own the same ROI.
        """
        overlap = (self._claimed > 0) & (other._claimed > 0)
        if overlap.any():
            raise RuntimeError(
                f"RoiOtsuSnrAccumulator partials claim overlapping ROIs "
                f"{np.flatnonzero(overlap).tolist()}; each ROI must be owned by exactly one "
                "tile (its top-left corner lands in one write region)."
            )
        claimed = other._claimed > 0
        self._claimed += other._claimed
        self.db[claimed] = other.db[claimed]


#: Sum keys of the coordinate sums; ``sum / count`` is the label's centroid.
_CENTROID_KEYS = ("centroid_y_sum", "centroid_x_sum")


class _BlockPartial(NamedTuple):
    """One block's counts and sums for the labels it holds (``labels`` ascending)."""

    labels: NDArray[np.intp]
    counts: NDArray[np.int64]
    sums: dict[str, NDArray[np.float64]]


def _grow_to(arr: NDArray[Any], n: int) -> NDArray[Any]:
    """Zero-extend *arr* to length *n*; no-op when it is already long enough."""
    if arr.size >= n:
        return arr
    out = np.zeros(n, dtype=arr.dtype)
    out[: arr.size] = arr
    return out


class _LabelTotals:
    """Per-label pixel counts and value sums, added one row block at a time."""

    def __init__(self, keys: Iterable[str]) -> None:
        self.counts: NDArray[np.int64] = np.zeros(1, dtype=np.int64)
        self.sums: dict[str, NDArray[np.float64]] = {
            key: np.zeros(1, dtype=np.float64) for key in keys
        }

    def add_block(
        self,
        labels: NDArray[np.integer],
        weights: Iterator[tuple[str, NDArray[np.float64]]],
    ) -> None:
        """Add one block: *labels* is flat; *weights* yields each sum's flat values.

        ``np.bincount`` adds each label's values in pixel order. *weights* is
        consumed one array at a time, so one value array is alive at once.
        """
        block_counts = np.bincount(labels)
        n = block_counts.size
        self.counts = _grow_to(self.counts, n)
        self.counts[:n] += block_counts
        for key, values in weights:
            block = np.bincount(labels, weights=values, minlength=n).astype(np.float64, copy=False)
            del values
            self.sums[key] = _grow_to(self.sums[key], n)
            self.sums[key][:n] += block
            del block


def _flat_float(array: Any, rows: slice, selected: NDArray[np.intp] | None) -> NDArray[np.float64]:
    """Rows *rows* of a 2-D map as flat float64, restricted to *selected* pixels."""
    values = np.asarray(array[rows], dtype=np.float64).ravel()
    return values if selected is None else values[selected]


def _block_weights(
    value_maps: dict[str, Any],
    rows: slice,
    coords: tuple[int, int, int, int] | None,
    selected: NDArray[np.intp] | None,
) -> Iterator[tuple[str, NDArray[np.float64]]]:
    """The weights of one row block: each value map, then the global coordinates.

    *coords* is ``(y0, y1, x0, width)`` of the block in image space, or None for no
    coordinate sums. *selected* holds the flat indices of the kept pixels, or None
    for all of them.
    """
    for key, array in value_maps.items():
        yield key, _flat_float(array, rows, selected)
    if coords is None:
        return
    y0, y1, x0, width = coords
    if selected is None:
        yield "centroid_y_sum", np.repeat(np.arange(y0, y1, dtype=np.float64), width)
        yield "centroid_x_sum", np.tile(np.arange(x0, x0 + width, dtype=np.float64), y1 - y0)
    else:
        yield "centroid_y_sum", (y0 + selected // width).astype(np.float64)
        yield "centroid_x_sum", (x0 + selected % width).astype(np.float64)


def labeled_sums_chunked(
    labels_img: Any,
    value_planes: dict[str, Any],
    include_coords: bool = False,
) -> tuple[NDArray[np.int64], dict[str, NDArray[np.float64]]]:
    """Per-label pixel counts and value sums, accumulated in row blocks.

    Equivalent to ``scipy.ndimage.sum`` over every label.

    Counts and sums are additive, so a label straddling a block boundary
    accumulates partial contributions from each block and its final
    ``sum / count`` is exact.

    Args:
        labels_img: 2-D integer label plane.  May be a lazily-sliced handle
            (zarr array, memmap); only one row block is materialised at a time.
        value_planes: Named 2-D value planes aligned with *labels_img*.  May be
            empty to collect counts only.
        include_coords: Also accumulate coordinate sums, returned under the
            ``centroid_y_sum`` / ``centroid_x_sum`` keys.  ``sum / count`` of
            these is exactly ``skimage.measure.regionprops`` ``centroid``.

    Returns:
        ``(counts, sums)`` indexed by raw label value, index 0 = background.
        ``counts[i]`` is the pixel count for label ``i``; ``sums[name][i]`` the
        summed value.  Both are sized to the largest label seen, plus one.
    """
    height, width = labels_img.shape
    rows_per_chunk = label_block_rows(height, width)
    totals = _LabelTotals([*value_planes, *(_CENTROID_KEYS if include_coords else ())])
    for y0 in range(0, height, rows_per_chunk):
        y1 = min(y0 + rows_per_chunk, height)
        totals.add_block(
            np.asarray(labels_img[y0:y1]).ravel(),
            _block_weights(
                value_planes,
                slice(y0, y1),
                (y0, y1, 0, width) if include_coords else None,
                None,
            ),
        )
    return totals.counts, totals.sums
