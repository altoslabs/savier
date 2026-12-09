"""Readers for the morphology TIFFs, the zarr stores and their lazy views."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import tifffile
import zarr
from numpy.typing import NDArray
from zarr.storage import ZipStore

from savier.bundle import cell_paths
from savier.cpus import usable_cpus
from savier.exceptions import BundleError
from savier.layout import (
    FIGURES_DIR,
)

#: ``(dapi, boundary, intrna)`` planes; boundary and IntRNA are None when absent.
Channels = tuple[NDArray[Any], NDArray[Any] | None, NDArray[Any] | None]


def open_zarr(path: Path) -> zarr.Group:
    """Open the zarr group of a ``.zip`` store, such as ``cells.zarr.zip``, read-only.

    Works with zarr 2 and zarr 3.
    """
    return zarr.open_group(ZipStore(path, mode="r"), mode="r")


def load_and_prepare_data(xenium_bundle_dir: Path | str, outdir: Path | str) -> dict[str, Path]:
    """The bundle paths and output directories of an image QC run.

    Creates ``<outdir>/figures``.

    Returns:
        ``xenium_bundle_dir``, ``outdir`` (resolved), ``figures_dir``,
        ``cells_parquet_path`` and ``cell_masks_path``.
    """
    xenium_bundle_dir = Path(xenium_bundle_dir)
    cells = cell_paths(xenium_bundle_dir)
    outdir = Path(outdir).resolve()
    figures_dir = outdir / FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    return {
        "xenium_bundle_dir": xenium_bundle_dir,
        "outdir": outdir,
        "figures_dir": figures_dir,
        "cells_parquet_path": cells.parquet,
        "cell_masks_path": cells.masks,
    }


#: Largest channel count of a multi-channel morphology array; each side of its
#: image axes must be larger than ``_MIN_IMAGE_SIDE``.
_MAX_CHANNELS = 4
_MIN_IMAGE_SIDE = 16


def channel_axis(shape: tuple[int, ...]) -> int:
    """The channel axis of a 3-D morphology array: 0 for ``(C, Y, X)``, 2 for ``(Y, X, C)``.

    Raises:
        BundleError: If *shape* matches neither layout (at most
            ``_MAX_CHANNELS`` channels, image sides above ``_MIN_IMAGE_SIDE``).
    """
    if shape[0] <= _MAX_CHANNELS and shape[1] > _MIN_IMAGE_SIDE and shape[2] > _MIN_IMAGE_SIDE:
        return 0
    if shape[2] <= _MAX_CHANNELS and shape[0] > _MIN_IMAGE_SIDE and shape[1] > _MIN_IMAGE_SIDE:
        return 2
    raise BundleError(
        f"morphology array of shape {shape} is neither (C, Y, X) nor (Y, X, C) with at "
        f"most {_MAX_CHANNELS} channels and image sides above {_MIN_IMAGE_SIDE}"
    )


def load_morphology_channels(
    xoa_morphology_files: Sequence[Path | str],
    *,
    level: int = 0,
) -> Channels:
    """
    Load DAPI/Boundary/IntRNA channels robustly from either:
    - a single multi-channel OME-TIFF, or
    - separate single-channel files (e.g. *_0000, *_0001, *_0002).
    """

    def _split_channels(arr: NDArray[Any]) -> Channels:
        if arr.ndim == 2:
            return arr, None, None
        if arr.ndim != 3:
            raise ValueError(f"Unexpected morphology array shape: {arr.shape}")
        axis = channel_axis(arr.shape)
        n_ch = arr.shape[axis]
        d = np.take(arr, 0, axis=axis)
        b = np.take(arr, 1, axis=axis) if n_ch > 1 else None
        r = np.take(arr, 2, axis=axis) if n_ch > 2 else None
        return d, b, r

    primary = tifffile.imread(xoa_morphology_files[0], is_ome=False, level=level, aszarr=False)

    if primary.ndim == 3:
        dapi, boundary, intrna = _split_channels(primary)
        return dapi, boundary, intrna

    dapi = primary
    boundary = None
    intrna = None

    if len(xoa_morphology_files) > 1 and Path(xoa_morphology_files[1]).exists():
        b = tifffile.imread(xoa_morphology_files[1], is_ome=False, level=level, aszarr=False)
        boundary = _split_channels(b)[0] if getattr(b, "ndim", 0) == 3 else b
    if len(xoa_morphology_files) > 2 and Path(xoa_morphology_files[2]).exists():
        r = tifffile.imread(xoa_morphology_files[2], is_ome=False, level=level, aszarr=False)
        intrna = _split_channels(r)[0] if getattr(r, "ndim", 0) == 3 else r

    return dapi, boundary, intrna


# Shared TIFF-tile decode pool. page.decode (imagecodecs) releases the GIL, so the
# compressed blobs decode concurrently across the pool. Sized to ``usable_cpus()``.
# Created on first use and shut down by close_morphology.
_DECODE_POOL: ThreadPoolExecutor | None = None

_DECODE_POOL_LOCK = threading.Lock()


def _get_decode_pool() -> ThreadPoolExecutor:
    global _DECODE_POOL
    if _DECODE_POOL is None:
        with _DECODE_POOL_LOCK:
            if _DECODE_POOL is None:
                _DECODE_POOL = ThreadPoolExecutor(
                    max_workers=usable_cpus(),
                    thread_name_prefix="tiff-decode",
                )
    return _DECODE_POOL


def _shutdown_decode_pool() -> None:
    global _DECODE_POOL
    with _DECODE_POOL_LOCK:
        if _DECODE_POOL is not None:
            _DECODE_POOL.shutdown(wait=True)
            _DECODE_POOL = None


class LazyTiffChannel:
    """Lazy 2-D view into one channel page of a TIFF file.

    Supports ``[y0:y1, x0:x1]`` slicing.  For tiled TIFFs (Xenium
    images) only the overlapping tiles are decoded.
    For non-tiled TIFFs (e.g. test images written by
    ``tifffile.imwrite``) the full page is cached on first access.

    Thread-safe: a lock serialises the file-handle reads, so several threads
    can slice one channel.

    Attributes:
        read_seconds, decode_seconds, read_bytes: Time spent reading and decoding
            tiles, and the bytes read, summed over every slice.
    """

    #: The open TIFF files of a channel set, on its DAPI channel (``close_morphology``).
    _tiff_handles: list[tifffile.TiffFile]

    def __init__(self, page: Any) -> None:
        """Accept a ``TiffPage`` or ``TiffFrame``.

        ``TiffFrame`` (non-first pages in a multi-page TIFF) lacks
        ``imagelength`` / ``is_tiled`` — we fall back to ``.shape`` and
        always use the cached-full-read path for frames.

        Args:
            page: The ``TiffPage`` / ``TiffFrame`` to wrap.
        """
        self._page = page
        # .shape works on both TiffPage and TiffFrame
        self.shape: tuple[int, int] = (page.shape[0], page.shape[1])
        self._lock = threading.Lock()
        self._cached_data: NDArray | None = None
        # TiffFrame has no is_tiled; treat as non-tiled (fallback path)
        self._is_tiled: bool = getattr(page, "is_tiled", False)
        # Profiling accumulators (guarded by _lock).
        self.read_seconds: float = 0.0
        self.decode_seconds: float = 0.0
        self.read_bytes: int = 0
        self._decoder_warmed: bool = False

    @classmethod
    def from_cached_plane(cls, page: Any, plane: NDArray[Any]) -> LazyTiffChannel:
        """A channel served from *plane*, one 2-D channel already read from *page*."""
        channel = cls(page)
        channel.shape = (plane.shape[0], plane.shape[1])
        channel._is_tiled = False
        channel._cached_data = plane
        return channel

    def __getitem__(self, key: tuple[slice, slice]) -> NDArray[Any]:
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("LazyTiffChannel supports only [y0:y1, x0:x1] slicing")
        yslice, xslice = key
        y0, y1, _ = yslice.indices(self.shape[0])
        x0, x1, _ = xslice.indices(self.shape[1])
        height = y1 - y0
        width = x1 - x0
        if height <= 0 or width <= 0:
            return np.empty((0, 0), dtype=self._page.dtype)
        if self._is_tiled:
            return self._read_region_tiled(y0, x0, height, width)
        return self._read_region_fallback(y0, x0, height, width)

    # tiled path — decode only the tiles that overlap the request
    def _read_region_tiled(self, y0: int, x0: int, height: int, width: int) -> NDArray:
        page = self._page
        tw, th = page.tilewidth, page.tilelength
        im_w, im_h = page.imagewidth, page.imagelength

        y1 = min(y0 + height, im_h)
        x1 = min(x0 + width, im_w)

        tile_y0 = y0 // th
        tile_x0 = x0 // tw
        tile_y1 = int(np.ceil(y1 / th))
        tile_x1 = int(np.ceil(x1 / tw))
        tiles_per_row = int(np.ceil(im_w / tw))

        buf_h = (tile_y1 - tile_y0) * th
        buf_w = (tile_x1 - tile_x0) * tw
        out = np.empty((buf_h, buf_w), dtype=page.dtype)

        fh = page.parent.filehandle
        jpegtables = page.jpegtables

        def _decode_blob(blob: tuple[int, int, int, bytes]) -> None:
            index, oi, oj, data = blob
            tile_arr, _indices, _shape = page.decode(data, index, jpegtables=jpegtables)
            out[oi : oi + th, oj : oj + tw] = tile_arr.squeeze()

        # Phase 1: read the compressed tile blobs under the lock. Only seek+read touch
        # the shared file handle, so the critical section is just the IO. Decoding runs
        # outside the lock.
        blobs: list[tuple[int, int, int, bytes]] = []  # (index, oi, oj, data)
        read_s = 0.0
        read_bytes = 0
        warm_decode_s = 0.0
        with self._lock:
            for ti in range(tile_y0, tile_y1):
                for tj in range(tile_x0, tile_x1):
                    index = ti * tiles_per_row + tj
                    offset = page.dataoffsets[index]
                    bytecount = page.databytecounts[index]
                    _t_io = time.perf_counter()
                    fh.seek(offset)
                    data = fh.read(bytecount)
                    read_s += time.perf_counter() - _t_io
                    read_bytes += bytecount
                    blobs.append((index, (ti - tile_y0) * th, (tj - tile_x0) * tw, data))
            self.read_seconds += read_s
            self.read_bytes += read_bytes
            # Warm tifffile's (possibly lazily-initialised) decoder ONCE, single-
            # threaded under the lock, so the concurrent off-lock decodes below cannot
            # race on a first-use init. Assembles the first tile of the first call.
            if not self._decoder_warmed and blobs:
                _t_warm = time.perf_counter()
                _decode_blob(blobs[0])
                warm_decode_s = time.perf_counter() - _t_warm
                blobs = blobs[1:]
                self._decoder_warmed = True

        # Phase 2: decode + assemble OFF the lock. page.decode is a pure function of the
        # read bytes and releases the GIL (imagecodecs).
        # Each tile writes a disjoint region of `out`, so the assembly is race-free.
        _t_dec = time.perf_counter()
        if len(blobs) > 1:
            # Exhaust the map generator so writes complete and errors propagate.
            for _ in _get_decode_pool().map(_decode_blob, blobs):
                pass
        else:
            for blob in blobs:
                _decode_blob(blob)
        decode_s = warm_decode_s + (time.perf_counter() - _t_dec)
        with self._lock:
            self.decode_seconds += decode_s

        ry0 = y0 - tile_y0 * th
        rx0 = x0 - tile_x0 * tw
        return out[ry0 : ry0 + (y1 - y0), rx0 : rx0 + (x1 - x0)]

    # fallback path — cache full page (non-tiled / test images)
    def _read_region_fallback(self, y0: int, x0: int, height: int, width: int) -> NDArray:
        with self._lock:
            if self._cached_data is None:
                self._cached_data = self._page.asarray()
        return self._cached_data[y0 : y0 + height, x0 : x0 + width]


def open_morphology_lazy(
    xoa_morphology_files: Sequence[Path | str],
) -> tuple[list[LazyTiffChannel | None], tuple[int, int]]:
    """Open the full-resolution morphology channels as lazy TIFF page wrappers.

    No pixel data is loaded, except for a page that packs several channels,
    which is read whole.

    Args:
        xoa_morphology_files: List of OME-TIFF file paths.

    Returns:
        (channels, image_shape) where channels is [dapi, boundary, intrna]
        (None for missing channels) and image_shape is (height, width).
        :func:`close_morphology` closes the files.

    Raises:
        BundleError: If a page that packs several channels has a shape that
            :func:`channel_axis` rejects.
    """
    tiff_handles: list[tifffile.TiffFile] = []

    primary_path = str(xoa_morphology_files[0])
    primary_tif = tifffile.TiffFile(primary_path)
    tiff_handles.append(primary_tif)

    # The PHYSICAL pages of the file, not the OME series pages: Xenium multi-file
    # OME-TIFFs report series.shape=(4,H,W) over all files, but each file has
    # only 1 physical page.
    pages = list(primary_tif.pages)
    n_pages = len(pages)
    boundary: LazyTiffChannel | None = None
    intrna: LazyTiffChannel | None = None

    if n_pages >= 2:
        # One channel per page.
        dapi = LazyTiffChannel(pages[0])
        shape = dapi.shape
        boundary = LazyTiffChannel(pages[1])
        intrna = LazyTiffChannel(pages[2]) if n_pages > 2 else None
        dapi._tiff_handles = tiff_handles
        return [dapi, boundary, intrna], shape

    page0 = pages[0]
    assert page0 is not None
    if len(page0.shape) == 3:
        full = page0.asarray()
        axis = channel_axis(page0.shape)
        n_ch = page0.shape[axis]

        def _plane(ch: int) -> LazyTiffChannel:
            return LazyTiffChannel.from_cached_plane(page0, np.take(full, ch, axis=axis))

        dapi = _plane(0)
        boundary = _plane(1) if n_ch > 1 else None
        intrna = _plane(2) if n_ch > 2 else None
        dapi._tiff_handles = tiff_handles
        return [dapi, boundary, intrna], dapi.shape

    dapi = LazyTiffChannel(page0)
    shape = dapi.shape

    if len(xoa_morphology_files) > 1 and Path(xoa_morphology_files[1]).exists():
        t = tifffile.TiffFile(str(xoa_morphology_files[1]))
        tiff_handles.append(t)
        boundary = LazyTiffChannel(t.pages[0])

    if len(xoa_morphology_files) > 2 and Path(xoa_morphology_files[2]).exists():
        t = tifffile.TiffFile(str(xoa_morphology_files[2]))
        tiff_handles.append(t)
        intrna = LazyTiffChannel(t.pages[0])

    # dapi holds the TiffFile handles, which stay open while it exists.
    dapi._tiff_handles = tiff_handles
    return [dapi, boundary, intrna], shape


def close_morphology(channels: list[Any]) -> None:
    """Close the TIFF files that :func:`open_morphology_lazy` opened for ``channels``.

    Also shuts down the tile decode pool and joins its threads.
    """
    for handle in channels[0]._tiff_handles:
        handle.close()
    _shutdown_decode_pool()


def morphology_image_shape(xoa_morphology_files: Sequence[Path | str]) -> tuple[int, int]:
    """``(height, width)`` of the full-resolution morphology image."""
    channels, shape = open_morphology_lazy(xoa_morphology_files)
    close_morphology(channels)
    return shape


class LazyLabelPlane:
    """Lazily-sliced view over a full-resolution label plane in zarr.

    Serves slices and point lookups from zarr on demand, so the full-resolution
    plane is never read whole.

    Supports the three access patterns the callers actually use:

    * ``plane[y0:y1]`` and ``plane[y0:y1, x0:x1]`` — row/rect slices, passed
      straight through to zarr.
    * ``plane[iy, ix]`` with integer arrays — coordinate lookup, served by reading
      only the row blocks the points fall in.
    """

    def __init__(self, source: Any) -> None:
        self._source = source
        self.shape: tuple[int, int] = (int(source.shape[0]), int(source.shape[1]))
        self.dtype = getattr(source, "dtype", None)
        width = max(self.shape[1], 1)
        self.rows_per_chunk = max(1, LABEL_CHUNK_PIXELS // width)

    def __getitem__(self, key: Any) -> NDArray[Any]:
        # Coordinate lookup: two integer arrays.
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(part, (np.ndarray, list)) or np.isscalar(part) for part in key)
            and not any(isinstance(part, slice) for part in key)
        ):
            return self._gather(np.asarray(key[0]), np.asarray(key[1]))
        return np.asarray(self._source[key])

    def _gather(self, rows: NDArray[np.integer], cols: NDArray[np.integer]) -> NDArray[Any]:
        """Point lookup, reading only the row blocks the points land in.

        Raises:
            ValueError: If *rows* and *cols* differ in length.
            IndexError: If a point is outside the plane.
        """
        rows = np.asarray(rows, dtype=np.int64).ravel()
        cols = np.asarray(cols, dtype=np.int64).ravel()
        if rows.size != cols.size:
            raise ValueError("row and column index arrays must be the same length")
        outside = (rows < 0) | (rows >= self.shape[0]) | (cols < 0) | (cols >= self.shape[1])
        if outside.any():
            i = int(np.flatnonzero(outside)[0])
            raise IndexError(
                f"point ({int(rows[i])}, {int(cols[i])}) is outside the label plane "
                f"of shape {self.shape} ({int(outside.sum())} point(s) outside)"
            )
        out = None
        for start in range(0, self.shape[0], self.rows_per_chunk):
            stop = min(start + self.rows_per_chunk, self.shape[0])
            inside = (rows >= start) & (rows < stop)
            if not inside.any():
                continue
            block = np.asarray(self._source[start:stop])
            if out is None:
                out = np.zeros(rows.size, dtype=block.dtype)
            out[inside] = block[rows[inside] - start, cols[inside]]
            del block
        if out is None:
            out = np.zeros(rows.size, dtype=self.dtype or np.int64)
        return out


class MaskGroup(Protocol):
    """What the label planes read from an opened ``cells.zarr.zip`` group."""

    @property
    def store(self) -> Any: ...

    def get(self, name: str, /) -> Any: ...


def label_plane(
    cell_masks: MaskGroup, key: str, path: Path, image_shape: tuple[int, int]
) -> LazyLabelPlane:
    """The lazy label plane ``masks/<key>`` of an opened ``cells.zarr.zip``.

    Raises:
        BundleError: If the store at *path* has no ``masks/<key>`` array, or its
            shape is not *image_shape*, the shape of the morphology image.
    """
    array = cell_masks.get(f"masks/{key}")
    if array is None:
        raise BundleError(f"{path} has no masks/{key} array")
    plane = LazyLabelPlane(array)
    if plane.shape != tuple(image_shape):
        raise BundleError(
            f"{path}: masks/{key} has shape {plane.shape}, the morphology image "
            f"{tuple(image_shape)}"
        )
    return plane


# Pixels per row block for labeled reductions.
LABEL_CHUNK_PIXELS = 32 * 1024 * 1024
