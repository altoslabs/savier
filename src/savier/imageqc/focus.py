"""Per-pixel focus maps: CCFS and the Laplacian-of-Gaussian variance."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_laplace as scipy_gaussian_laplace
from scipy.ndimage import laplace as scipy_laplace
from scipy.ndimage import uniform_filter

from savier.imageqc import backend
from savier.imageqc.backend import EPSILON, sanitize


def check_window_fits(shape: tuple[int, ...], window_size: int) -> None:
    """Check that an image of *shape* is 2-D and at least *window_size* on each side.

    Raises:
        ValueError: If *shape* is not 2-D or smaller than the window in either
            dimension.
    """
    if len(shape) != 2:
        raise ValueError(f"Expected a 2-D image, got shape {shape}.")
    if shape[0] < window_size or shape[1] < window_size:
        raise ValueError(
            f"Image shape {shape} is smaller than window_size "
            f"{window_size} in at least one dimension."
        )


def compute_ccfs_map(
    image: NDArray[np.generic],
    window_size: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute a per-pixel CCFS (Coefficient of Contrast Focus Score) map.

    The CCFS focus score at each pixel is defined as::

        focus = local_var / local_mean

    which is equivalent to ``std**2 / mean`` computed over a square window
    centred on that pixel. This is the normalized-variance focus measure (F-11)
    of Sun, Duthaler and Nelson (2005), computed in a window instead of over the
    whole image.

    Args:
        image: 2-D input image (any numeric dtype).
        window_size: Side length of the square averaging window.

    Returns:
        Tuple of ``(focus_map, mean_map)`` — both float32 arrays with the
        same shape as *image*.

    Raises:
        ValueError: If *image* is not 2-D or is smaller than the window in
            either dimension.
    """
    check_window_fits(image.shape, window_size)

    image_f = image.astype(np.float32, copy=False)
    local_mean = uniform_filter(image_f, size=window_size)
    sq = image_f**2
    del image_f
    local_sq_mean = uniform_filter(sq, size=window_size)
    del sq
    local_var = local_sq_mean.astype(np.float64)
    del local_sq_mean
    temp_mean_f64 = local_mean.astype(np.float64)
    local_var -= temp_mean_f64**2
    del temp_mean_f64
    local_var = np.maximum(local_var, 0.0)
    mean_map = local_mean.astype(np.float32)
    temp_denom = local_mean.astype(np.float64)
    del local_mean
    temp_denom += EPSILON
    local_var /= temp_denom
    del temp_denom
    focus_map = local_var.astype(np.float32)
    del local_var

    return sanitize(focus_map), sanitize(mean_map)


def compute_laplacian_variance_map(
    image: NDArray[np.generic],
    window_size: int,
    *,
    lap_sigma: float,
) -> NDArray[np.float32]:
    """Compute a per-pixel windowed Laplacian-variance focus map.

    This is a *local* variant of the standard Laplacian variance focus metric
    (Pech-Pacheco et al., 2000).  Instead of computing a single global
    variance, it produces a spatial map where each pixel holds the variance
    of the Laplacian of Gaussian (LoG) response inside the surrounding
    *window_size* × *window_size* neighbourhood::

        lap_var = uniform_filter(lap**2) - uniform_filter(lap)**2

    Using LoG (``gaussian_laplace`` with *lap_sigma*) suppresses pixel-level
    noise (Sun et al., 2004; Pertuz et al., 2013).

    Variance is computed in float64, then cast back to float32.

    Args:
        image: 2-D input image (any numeric dtype).
        window_size: Side length of the square averaging window.
        lap_sigma: Gaussian sigma for LoG pre-smoothing (pixels).
            0 uses the bare Laplacian.

    Returns:
        Float32 array with the same shape as *image*.

    Raises:
        ValueError: If *image* is not 2-D or is smaller than the window in
            either dimension.
    """
    check_window_fits(image.shape, window_size)

    image_f = image.astype(np.float32, copy=False)
    if lap_sigma > 0:
        lap = scipy_gaussian_laplace(image_f, sigma=lap_sigma).astype(np.float64)
    else:
        lap = scipy_laplace(image_f).astype(np.float64)
    del image_f
    lap_sq = lap * lap
    lap_mean = uniform_filter(lap, size=window_size)
    del lap
    lap_sq_mean = uniform_filter(lap_sq, size=window_size)
    del lap_sq
    np.square(lap_mean, out=lap_mean)
    lap_var = lap_sq_mean - lap_mean
    del lap_sq_mean, lap_mean
    lap_var = np.maximum(lap_var, 0.0)
    result = lap_var.astype(np.float32)
    del lap_var

    return sanitize(result)


def compute_channel_maps_on_gpu(
    channel: NDArray[np.generic],
    window_size: int,
    gpu_id: int,
    include_laplacian: bool,
    lap_sigma: float,
    keep_mean_device: bool = False,
    keep_focus_device: bool = False,
    drop_mean_host: bool = False,
) -> dict[str, Any]:
    """Compute focus + mean maps for a single channel on a specific GPU.

    This fused implementation opens a single device context and computes CCFS
    (focus_map, mean_map) and optionally the Laplacian variance map within it.
    With *include_laplacian* the image is copied to the GPU a second time for
    the Laplacian.

    Args:
        channel: 2-D image array.
        window_size: Convolution window size.
        gpu_id: CUDA device ID.
        include_laplacian: Also compute Laplacian variance map.
        lap_sigma: Gaussian sigma for LoG pre-smoothing (0 = bare Laplacian).
        keep_mean_device: Also return the device (CuPy) mean map under
            ``mean_map_device`` without copying it to host, so a consumer can fold
            a reduction (the per-ROI Otsu SNR) on the GPU. Kept alive through the
            Laplacian phase and freed by the caller once folded.
        keep_focus_device: Same as *keep_mean_device* for the focus map, returned
            under ``focus_map_device``. The centre-pixel sampling
            (``CentrePixelSampler``) gathers from it on the device.
        drop_mean_host: Skip the ``mean_map`` host copy entirely. Valid only when no
            consumer reads the host mean map (all mean reductions run on-device from
            ``mean_map_device``). The host ``focus_map`` copy is always produced.

    Returns:
        Dict with ``focus_map``, ``mean_map`` (unless *drop_mean_host*), optionally
        ``lap_var_map``, and -- when the respective flag is set --
        ``mean_map_device`` / ``focus_map_device``. The host maps are float32
        numpy arrays; the ``*_device`` maps are float32 CuPy arrays on *gpu_id*.
    """
    if not backend.HAS_CUPY:
        raise RuntimeError("compute_channel_maps_on_gpu requires CuPy but it is not installed.")

    pool = backend.cp.get_default_memory_pool()

    with backend.cp.cuda.Device(gpu_id):
        image_f = backend.cp.asarray(channel.astype(np.float32, copy=False))

        # CCFS (focus_map + mean_map)
        local_mean = backend.cupy_uniform_filter(image_f, size=window_size)
        sq = image_f**2
        del image_f
        pool.free_all_blocks()
        local_sq_mean = backend.cupy_uniform_filter(sq, size=window_size)
        del sq
        local_var = (
            local_sq_mean.astype(backend.cp.float64) - local_mean.astype(backend.cp.float64) ** 2
        )
        del local_sq_mean
        backend.cp.maximum(local_var, 0.0, out=local_var)
        focus_map_dev = (local_var / (local_mean.astype(backend.cp.float64) + EPSILON)).astype(
            backend.cp.float32
        )
        del local_var

        focus_map = backend.cp.asnumpy(focus_map_dev).astype(np.float32)
        result: dict[str, Any] = {"focus_map": sanitize(focus_map)}
        if not drop_mean_host:
            mean_map = backend.cp.asnumpy(local_mean).astype(np.float32)
            result["mean_map"] = sanitize(mean_map)

        # Each kept device map is sanitized in place and holds one float32 map of
        # VRAM through the Laplacian phase, until the caller drops it.
        if keep_focus_device:
            focus_map_dev[~backend.cp.isfinite(focus_map_dev)] = 0.0
            result["focus_map_device"] = focus_map_dev
        else:
            del focus_map_dev
        if keep_mean_device:
            local_mean[~backend.cp.isfinite(local_mean)] = 0.0
            result["mean_map_device"] = local_mean
        else:
            del local_mean
        pool.free_all_blocks()
        if include_laplacian:
            image_f = backend.cp.asarray(channel.astype(np.float32, copy=False))
            if lap_sigma > 0:
                lap = backend.cupy_gaussian_laplace(image_f, sigma=lap_sigma)
            else:
                lap = backend.cupy_laplace(image_f)
            del image_f
            pool.free_all_blocks()
            lap = lap.astype(backend.cp.float64)
            lap_mean = backend.cupy_uniform_filter(lap, size=window_size)
            sq = lap * lap
            del lap
            pool.free_all_blocks()
            lap_sq_mean = backend.cupy_uniform_filter(sq, size=window_size)
            del sq
            lap_var = lap_sq_mean - lap_mean**2
            del lap_sq_mean, lap_mean
            backend.cp.maximum(lap_var, 0.0, out=lap_var)
            lap_var_np = backend.cp.asnumpy(lap_var).astype(np.float32)
            del lap_var
            pool.free_all_blocks()
            result["lap_var_map"] = sanitize(lap_var_np)

    return result
