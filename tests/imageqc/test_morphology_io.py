"""Tests of savier.imageqc.morphology_io."""

from __future__ import annotations

import re
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from savier.exceptions import BundleError
from savier.imageqc import morphology_io
from tests.helpers_zarr import write_mask_zip

IMAGE = np.arange(3 * 64 * 48, dtype=np.uint16).reshape(3, 64, 48)


def _write(path: Path, data: NDArray[Any], **kwargs: Any) -> Path:
    import tifffile

    tifffile.imwrite(path, data, **kwargs)
    return path


class TestOpenMorphologyLazy:
    """Every TIFF layout reads back the pixels it holds."""

    def test_a_packed_page_reads_each_channel(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "packed.tif", IMAGE, photometric="minisblack", planarconfig="separate"
        )
        channels, shape = morphology_io.open_morphology_lazy([path])
        assert shape == (64, 48)
        for index in range(3):
            channel = channels[index]
            assert channel is not None
            np.testing.assert_array_equal(channel[10:20, 5:15], IMAGE[index, 10:20, 5:15])
            np.testing.assert_array_equal(channel[:, :], IMAGE[index])
        morphology_io.close_morphology(channels)

    @pytest.mark.parametrize("tile", [None, (16, 16)])
    def test_a_single_channel_file_reads_any_region(
        self, tmp_path: Path, tile: tuple[int, int] | None
    ) -> None:
        path = _write(tmp_path / "dapi.tif", IMAGE[0], tile=tile)
        channels, shape = morphology_io.open_morphology_lazy([path])
        dapi = channels[0]
        assert dapi is not None
        assert shape == (64, 48)
        assert channels[1:] == [None, None]
        np.testing.assert_array_equal(dapi[7:41, 3:30], IMAGE[0, 7:41, 3:30])
        assert (dapi.read_bytes > 0) == (tile is not None)
        morphology_io.close_morphology(channels)

    def test_three_files_give_three_channels(self, tmp_path: Path) -> None:
        paths = [_write(tmp_path / f"ch{i}.tif", IMAGE[i], tile=(16, 16)) for i in range(3)]
        channels, _shape = morphology_io.open_morphology_lazy(paths)
        for index in range(3):
            channel = channels[index]
            assert channel is not None
            np.testing.assert_array_equal(channel[0:64, 0:48], IMAGE[index])
        morphology_io.close_morphology(channels)

    def test_an_empty_slice_is_empty_not_an_error(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "dapi.tif", IMAGE[0])
        channels, _shape = morphology_io.open_morphology_lazy([path])
        assert channels[0] is not None
        assert channels[0][5:5, 0:10].shape == (0, 0)
        assert channels[0][0:10, 8:4].shape == (0, 0)
        morphology_io.close_morphology(channels)

    def test_a_channel_supports_only_two_slices(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "dapi.tif", IMAGE[0])
        channels, _shape = morphology_io.open_morphology_lazy([path])
        # Typed Any: the test passes a key outside the declared tuple[slice, slice].
        dapi: Any = channels[0]
        with pytest.raises(ValueError, match="slicing"):
            dapi[0:4]
        morphology_io.close_morphology(channels)


def test_an_unreadable_boundary_file_raises(tmp_path: Path) -> None:
    import tifffile

    dapi = tmp_path / "ch0.tif"
    tifffile.imwrite(dapi, np.zeros((8, 8), dtype=np.uint16))
    broken = tmp_path / "ch1.tif"
    broken.write_bytes(b"not a tiff")
    with pytest.raises(tifffile.TiffFileError):
        morphology_io.load_morphology_channels([dapi, broken], level=0)


def test_an_unreadable_boundary_file_raises_on_the_lazy_open(tmp_path: Path) -> None:
    import tifffile

    dapi = tmp_path / "ch0.tif"
    tifffile.imwrite(dapi, np.zeros((8, 8), dtype=np.uint16))
    broken = tmp_path / "ch1.tif"
    broken.write_bytes(b"not a tiff")
    with pytest.raises(tifffile.TiffFileError):
        morphology_io.open_morphology_lazy([dapi, broken])


def _read_in_child(conn: Connection[int, Any], paths: list[Path]) -> None:
    channels, _shape = morphology_io.open_morphology_lazy(paths)
    assert channels[0] is not None
    conn.send(int(channels[0][0:32, 0:32].sum()))
    morphology_io.close_morphology(channels)


def _decode_threads() -> list[Thread]:
    import threading

    return [t for t in threading.enumerate() if t.name.startswith("tiff-decode")]


def test_close_morphology_leaves_no_decode_thread_and_a_fork_can_read(tmp_path: Path) -> None:
    import multiprocessing

    import tifffile

    path = tmp_path / "ch0.tif"
    image = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    tifffile.imwrite(path, image, tile=(16, 16))
    channels, _shape = morphology_io.open_morphology_lazy([path])
    assert channels[0] is not None
    assert int(channels[0][0:32, 0:32].sum()) == int(image.sum())
    assert _decode_threads(), "the tiled read used no decode pool; the test proves nothing"
    morphology_io.close_morphology(channels)
    assert _decode_threads() == []

    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_read_in_child, args=(child, [path]))
    proc.start()
    proc.join(timeout=30)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail("the forked child hung on the decode pool")
    assert proc.exitcode == 0
    assert parent.recv() == int(image.sum())


def test_a_closed_channel_set_cannot_be_read(tmp_path: Path) -> None:
    paths = [_write(tmp_path / f"ch{i}.tif", IMAGE[i], tile=(16, 16)) for i in range(3)]
    channels, _shape = morphology_io.open_morphology_lazy(paths)
    morphology_io.close_morphology(channels)
    for channel in channels:
        assert channel is not None
        # tifffile's FileHandle asserts that its file is open before a seek.
        with pytest.raises(AssertionError):
            channel[0:16, 0:16]


class TestChannelAxis:
    @pytest.mark.parametrize(("shape", "axis"), [((3, 64, 48), 0), ((64, 48, 3), 2)])
    def test_each_layout_gives_its_channel_axis(self, shape: tuple[int, ...], axis: int) -> None:
        assert morphology_io.channel_axis(shape) == axis

    @pytest.mark.parametrize("shape", [(3, 10, 48), (16, 16, 3), (8, 64, 48)])
    def test_an_ambiguous_shape_raises_and_names_it(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(BundleError, match=re.escape(str(shape))):
            morphology_io.channel_axis(shape)

    def test_the_eager_reader_rejects_an_ambiguous_array(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "packed.tif", np.zeros((16, 16, 3), dtype=np.uint16))
        with pytest.raises(BundleError, match="neither"):
            morphology_io.load_morphology_channels([path])

    def test_the_lazy_reader_rejects_an_ambiguous_page(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "packed.tif",
            np.zeros((3, 10, 48), dtype=np.uint16),
            photometric="minisblack",
            planarconfig="separate",
        )
        with pytest.raises(BundleError, match="neither"):
            morphology_io.open_morphology_lazy([path])


def test_a_cached_plane_channel_serves_its_plane_with_zeroed_counters(tmp_path: Path) -> None:
    path = _write(tmp_path / "packed.tif", IMAGE, photometric="minisblack", planarconfig="separate")
    channels, _shape = morphology_io.open_morphology_lazy([path])
    try:
        for index, channel in enumerate(channels):
            assert channel is not None
            np.testing.assert_array_equal(channel[5:20, 7:30], IMAGE[index, 5:20, 7:30])
            counters = (channel.read_seconds, channel.decode_seconds, channel.read_bytes)
            assert counters == (0.0, 0.0, 0)
    finally:
        morphology_io.close_morphology(channels)


class TestLazyLabelPlane:
    PLANE = np.arange(20 * 8, dtype=np.int32).reshape(20, 8)

    def test_a_point_lookup_equals_numpy_indexing(self) -> None:
        rows, cols = np.array([0, 19, 7]), np.array([0, 7, 3])
        plane = morphology_io.LazyLabelPlane(self.PLANE)
        np.testing.assert_array_equal(plane[rows, cols], self.PLANE[rows, cols])

    @pytest.mark.parametrize(("row", "col"), [(25, 5), (-1, 5), (3, 8), (3, -1)])
    def test_a_point_outside_the_plane_raises(self, row: int, col: int) -> None:
        plane = morphology_io.LazyLabelPlane(self.PLANE)
        with pytest.raises(IndexError, match=rf"\({row}, {col}\) is outside"):
            plane[np.array([2, row]), np.array([2, col])]


def test_open_zarr_reads_every_chunk_of_a_zarr_format_2_zip(tmp_path: Path) -> None:
    mask = np.arange(35 * 50, dtype=np.uint32).reshape(35, 50)
    path = write_mask_zip(tmp_path / "cells.zarr.zip", {"1": mask}, chunks=(16, 16))
    group = morphology_io.open_zarr(path)
    plane = morphology_io.label_plane(group, "1", path, (35, 50))
    read = plane[0:35]
    group.store.close()
    np.testing.assert_array_equal(read, mask)
