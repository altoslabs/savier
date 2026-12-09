"""Write cells.zarr.zip mask archives as Xenium does (zarr format 2), and see open handles."""

from __future__ import annotations

import itertools
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from numcodecs import Blosc
from numpy.typing import NDArray

#: The chunk compressor of the Xenium cells.zarr.zip masks.
XENIUM_COMPRESSOR = Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE, blocksize=0)


def write_mask_zip(
    path: Path, masks: dict[str, NDArray[np.integer]], chunks: tuple[int, int] | None = None
) -> Path:
    """Write each array of *masks* as ``masks/<key>`` of a zarr format 2 zip at *path*.

    The zip is written with :mod:`zipfile` and :mod:`numcodecs`, not with zarr. The
    metadata and the Blosc chunk compressor are those of a Xenium ``cells.zarr.zip``.
    """
    group = json.dumps({"zarr_format": 2})
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(".zgroup", group)
        archive.writestr("masks/.zgroup", group)
        for key, array in masks.items():
            shape = chunks or array.shape
            meta = {
                "zarr_format": 2,
                "shape": list(array.shape),
                "chunks": list(shape),
                "dtype": array.dtype.str,
                "compressor": XENIUM_COMPRESSOR.get_config(),
                "fill_value": 0,
                "order": "C",
                "filters": None,
            }
            archive.writestr(f"masks/{key}/.zarray", json.dumps(meta))
            starts = [range(0, n, c) for n, c in zip(array.shape, shape, strict=True)]
            for y, x in itertools.product(*starts):
                chunk = np.zeros(shape, dtype=array.dtype)
                block = array[y : y + shape[0], x : x + shape[1]]
                chunk[: block.shape[0], : block.shape[1]] = block
                name = f"{y // shape[0]}.{x // shape[1]}"
                archive.writestr(f"masks/{key}/{name}", XENIUM_COMPRESSOR.encode(chunk))
    return path


def holds_open(path: Path) -> bool:
    """Whether this process has a file descriptor open on *path* (Linux ``/proc``)."""
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        pytest.skip("needs /proc/self/fd to see open file descriptors")
    target = os.path.realpath(path)
    links = []
    for fd in os.listdir(fd_dir):
        try:
            links.append(os.readlink(fd_dir / fd))
        except OSError:
            continue  # the descriptor closed while the directory was listed
    return target in links
