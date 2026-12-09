"""Tests of savier.imageqc.focus."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.ndimage import gaussian_laplace, laplace, uniform_filter

from savier.imageqc import backend, focus

WINDOW = 7


@pytest.fixture
def image() -> NDArray[np.uint16]:
    rng = np.random.default_rng(11)
    return rng.integers(0, 4000, (64, 80)).astype(np.uint16)


def _windowed_mean(values: NDArray[np.generic]) -> NDArray[np.float64]:
    return uniform_filter(values.astype(np.float64), size=WINDOW)


class TestCcfsMap:
    def test_focus_is_local_variance_over_local_mean(self, image: NDArray[np.uint16]) -> None:
        focus_map, _mean = focus.compute_ccfs_map(image, WINDOW)
        mean = _windowed_mean(image)
        var = np.maximum(_windowed_mean(image.astype(np.float64) ** 2) - mean**2, 0.0)
        np.testing.assert_allclose(focus_map, var / (mean + backend.EPSILON), rtol=1e-3, atol=1e-3)

    def test_mean_map_is_the_windowed_mean(self, image: NDArray[np.uint16]) -> None:
        _focus, mean_map = focus.compute_ccfs_map(image, WINDOW)
        np.testing.assert_allclose(mean_map, _windowed_mean(image), rtol=1e-5)

    def test_both_maps_are_float32_of_the_image_shape(self, image: NDArray[np.uint16]) -> None:
        maps = focus.compute_ccfs_map(image, WINDOW)
        assert [(m.dtype, m.shape) for m in maps] == [(np.float32, image.shape)] * 2

    def test_a_constant_image_has_zero_focus(self) -> None:
        focus_map, mean_map = focus.compute_ccfs_map(np.full((16, 16), 7, np.uint16), WINDOW)
        assert np.all(focus_map == 0.0)
        np.testing.assert_allclose(mean_map, 7.0)

    def test_an_all_zero_image_has_finite_zero_focus(self) -> None:
        focus_map, _mean = focus.compute_ccfs_map(np.zeros((16, 16), np.uint16), WINDOW)
        assert np.all(focus_map == 0.0)

    @pytest.mark.parametrize("shape", [(4, 64), (64, 4), (8, 8, 2)])
    def test_an_image_below_the_window_or_not_2d_raises(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError):
            focus.compute_ccfs_map(np.zeros(shape, np.uint16), WINDOW)


class TestLaplacianVarianceMap:
    @pytest.mark.parametrize("lap_sigma", [1.0, 0.0])
    def test_is_the_windowed_variance_of_the_log(
        self, image: NDArray[np.uint16], lap_sigma: float
    ) -> None:
        got = focus.compute_laplacian_variance_map(image, WINDOW, lap_sigma=lap_sigma)
        image_f = image.astype(np.float32)
        lap = (
            gaussian_laplace(image_f, sigma=lap_sigma) if lap_sigma else laplace(image_f)
        ).astype(np.float64)
        expected = np.maximum(_windowed_mean(lap * lap) - _windowed_mean(lap) ** 2, 0.0)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-2)

    def test_a_constant_image_has_zero_variance(self) -> None:
        got = focus.compute_laplacian_variance_map(
            np.full((16, 16), 3, np.uint16), WINDOW, lap_sigma=1.0
        )
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, 0.0, atol=1e-9)

    def test_an_image_below_the_window_raises(self) -> None:
        with pytest.raises(ValueError):
            focus.compute_laplacian_variance_map(np.zeros((4, 4), np.uint16), WINDOW, lap_sigma=1.0)


@pytest.mark.gpu
def test_the_gpu_maps_match_the_cpu_maps(image: NDArray[np.uint16]) -> None:
    gpu = focus.compute_channel_maps_on_gpu(
        image, WINDOW, backend.detect_gpu_ids()[0], include_laplacian=True, lap_sigma=1.0
    )
    focus_map, mean_map = focus.compute_ccfs_map(image, WINDOW)
    lap_var = focus.compute_laplacian_variance_map(image, WINDOW, lap_sigma=1.0)
    np.testing.assert_allclose(gpu["focus_map"], focus_map, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(gpu["mean_map"], mean_map, rtol=1e-5)
    np.testing.assert_allclose(gpu["lap_var_map"], lap_var, rtol=1e-3, atol=1e-2)
