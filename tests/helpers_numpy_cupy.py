"""A numpy-backed stand-in for CuPy, so the GPU tile code runs on the host in tests."""

from __future__ import annotations

import contextlib
import types
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import ndimage

from savier.imageqc import backend


class _DeviceArray(np.ndarray):
    """A 'device' array: an ndarray whose ``.device`` is a context manager."""

    @property
    def device(self) -> Any:  # stands in for cupy.cuda.Device
        return contextlib.nullcontext()


def _dev(a: Any) -> _DeviceArray:
    return np.asarray(a).view(_DeviceArray)


class _Device:
    def __init__(self, gpu_id: int, total: int) -> None:
        self.id = gpu_id
        self.mem_info = (total, total)

    def __enter__(self) -> _Device:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        return False


class _NumpyCupy(types.ModuleType):
    """``cupy.<name>`` is ``numpy.<name>``, with arrays returned as device arrays."""

    ndarray: type[_DeviceArray]
    asarray: Callable[..., _DeviceArray]
    asnumpy: Callable[[Any], NDArray[Any]]
    stack: Callable[[Any], _DeviceArray]
    get_default_memory_pool: Callable[[], types.SimpleNamespace]
    cuda: types.SimpleNamespace
    float32: type[np.float32]
    float64: type[np.float64]

    def __getattr__(self, name: str) -> Any:
        attr = getattr(np, name)
        if callable(attr) and not isinstance(attr, type):

            def wrapped(*args: Any, **kwargs: Any) -> Any:
                out = attr(*args, **kwargs)
                return out.view(_DeviceArray) if isinstance(out, np.ndarray) else out

            return wrapped
        return attr


def install(monkeypatch: pytest.MonkeyPatch, total: int = 24 * 1024**3) -> None:
    """Make savier.imageqc.backend use numpy and scipy.ndimage as its GPU."""
    cp = _NumpyCupy("cupy")
    cp.ndarray = _DeviceArray
    cp.asarray = lambda a, dtype=None: _dev(np.array(a, dtype=dtype, copy=True))
    cp.asnumpy = lambda a: np.array(a, copy=True).view(np.ndarray)
    cp.stack = lambda seq: _dev(np.stack([np.asarray(s) for s in seq]))
    cp.get_default_memory_pool = lambda: types.SimpleNamespace(free_all_blocks=lambda: None)
    cp.cuda = types.SimpleNamespace(Device=lambda i=0: _Device(i, total))
    cp.float32 = np.float32
    cp.float64 = np.float64

    def uniform(a: Any, size: int) -> _DeviceArray:
        return _dev(ndimage.uniform_filter(np.asarray(a), size=size))

    cupyx = types.SimpleNamespace(
        scipy=types.SimpleNamespace(ndimage=types.SimpleNamespace(uniform_filter=uniform))
    )
    monkeypatch.setattr(backend, "cp", cp, raising=False)
    monkeypatch.setattr(backend, "cupyx", cupyx, raising=False)
    monkeypatch.setattr(backend, "HAS_CUPY", True, raising=False)
    monkeypatch.setattr(backend, "cupy_uniform_filter", uniform, raising=False)
    monkeypatch.setattr(
        backend,
        "cupy_gaussian_laplace",
        lambda a, sigma: _dev(ndimage.gaussian_laplace(np.asarray(a), sigma=sigma)),
        raising=False,
    )
    monkeypatch.setattr(
        backend, "cupy_laplace", lambda a: _dev(ndimage.laplace(np.asarray(a))), raising=False
    )
