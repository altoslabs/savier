"""CuPy or SciPy array backend and the choice of GPU devices."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# GPU backend detection (CuPy)
try:
    import cupy as cp
    import cupyx.scipy.ndimage

    # Fused Gaussian-second-derivative filter, matching
    # scipy.ndimage.gaussian_laplace operator-for-operator.
    from cupyx.scipy.ndimage import (
        gaussian_laplace as cupy_gaussian_laplace,
    )
    from cupyx.scipy.ndimage import laplace as cupy_laplace
    from cupyx.scipy.ndimage import (
        uniform_filter as cupy_uniform_filter,
    )

    HAS_CUPY = True
    #: Why CuPy could not be imported, or None when it was.
    CUPY_IMPORT_ERROR: Exception | None = None
except Exception as exc:
    HAS_CUPY = False
    CUPY_IMPORT_ERROR = exc

EPSILON: float = 1e-8


def sanitize(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    """Replace NaN and Inf values with zero, in place."""
    arr[~np.isfinite(arr)] = 0.0
    return arr


def detect_gpu_ids() -> list[int]:
    """Detect available CUDA GPUs.

    Returns:
        List of GPU device IDs. Empty list if CuPy is not available or no GPUs
        are detected.
    """
    if not HAS_CUPY:
        logger.info(
            "CuPy is not importable (%s: %s); GPU backend unavailable, using CPU.",
            type(CUPY_IMPORT_ERROR).__name__,
            CUPY_IMPORT_ERROR,
        )
        return []
    try:
        n_devices = cp.cuda.runtime.getDeviceCount()
        return list(range(n_devices))
    except Exception as exc:
        # CuPy is installed but the CUDA runtime could not be queried (driver
        # missing, init failure, ...).
        logger.warning(
            "CuPy is installed but GPU detection failed (%s: %s); falling back to CPU backend.",
            type(exc).__name__,
            exc,
        )
        return []


def resolve_available_gpus(device: str, max_gpus: int | None = None) -> list[int]:
    """Decide which CUDA devices this run may use.

    An empty list means the CPU path.

    Args:
        device: ``"cpu"`` forces the CPU path even where a GPU is visible;
            ``"gpu"`` requires at least one usable device; ``"auto"`` uses
            whatever is present.
        max_gpus: Cap on the number of devices returned. ``0`` and ``None``
            mean "no cap".

    Returns:
        Device IDs the run may use, capped.

    Raises:
        RuntimeError: If *device* is ``"gpu"`` but no usable CUDA device exists.
        ValueError: If *device* is not one of the three accepted selectors.
    """
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError(f"device must be one of 'auto', 'cpu', 'gpu'; got {device!r}")

    if device == "cpu":
        logger.info("device=cpu: using the CPU backend")
        return []

    available_gpus = detect_gpu_ids()
    if device == "gpu" and not available_gpus:
        raise RuntimeError(
            "device='gpu' was requested but no usable CUDA device was found. "
            "Make a CUDA device visible, or pass device='cpu'."
        )

    if available_gpus and max_gpus and len(available_gpus) > max_gpus:
        logger.info(
            f"Detected {len(available_gpus)} GPU(s) {available_gpus} but --max-gpus "
            f"={max_gpus}; using {available_gpus[:max_gpus]}."
        )
        available_gpus = available_gpus[:max_gpus]
    return available_gpus


def is_device_array(array: Any) -> bool:
    """True when *array* is a CuPy device array (so its reduction folds on-GPU)."""
    return HAS_CUPY and isinstance(array, cp.ndarray)


def device_or_host(maps: dict[str, Any], key: str) -> Any:
    """The device variant (``key + "_device"``) of a map if the tile kept one on the
    GPU, else the host map under *key*. The tile pass keeps ``focus_map_device`` /
    ``mean_map_device`` only when a consumer asks for them, and never a device
    ``lap_var_map``; a tile without the device variant gives the host map.
    """
    device = maps.get(key + "_device")
    return maps.get(key) if device is None else device


__all__ = [
    "CUPY_IMPORT_ERROR",
    "HAS_CUPY",
    "EPSILON",
    "device_or_host",
    "is_device_array",
    "sanitize",
    "cp",
    "cupy_gaussian_laplace",
    "cupy_laplace",
    "cupy_uniform_filter",
    "cupyx",
    "detect_gpu_ids",
    "resolve_available_gpus",
]
