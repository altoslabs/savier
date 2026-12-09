"""Tests of savier.imageqc.blur."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from savier import cpus
from savier.exceptions import InsufficientDataError
from savier.imageqc import blur


def test_gmm_fit_does_not_depend_on_the_blas_thread_count() -> None:
    n_threads = cpus.usable_cpus()
    if n_threads < 2:
        pytest.skip("needs two CPUs")
    rng = np.random.default_rng(5)
    focus = np.concatenate([rng.lognormal(1.5, 0.6, 200_000), rng.lognormal(6.5, 0.5, 200_000)])
    df = pd.DataFrame({"dapi_intensity": 500.0, "dapi_focus_score": focus})

    fits = []
    for limit in (1, n_threads):
        with threadpool_limits(limits=limit, user_api="blas"):
            gmm, blur_idx = blur.fit_focus_gmm(df, intensity_threshold=100.0)
            classified = blur.classify_roi_blur(
                df.copy(),
                gmm=gmm,
                blur_component_idx=blur_idx,
                blur_prob_threshold=0.5,
                intensity_threshold=100.0,
            )
        fits.append(
            (gmm.means_, gmm.weights_, gmm.covariances_, classified["blur_prob_gmm"].to_numpy())
        )
    for one, many in zip(*fits, strict=True):
        np.testing.assert_array_equal(one, many)


def _tiles(n: int, intensity: float) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "dapi_intensity": intensity,
            "dapi_focus_score": rng.lognormal(3.0, 1.0, n),
            "dapi_lap_var": rng.lognormal(2.0, 1.0, n),
            "tissue_coverage": 1.0,
        }
    )


def _classify(df: pd.DataFrame) -> blur.TileBlur:
    return blur.classify_tile_blur(
        blur_prob_threshold=0.5,
        min_tissue_coverage=0.5,
        roi_focus_score_percentile=10.0,
        roi_intensity_threshold=100.0,
        df_grid_roi=df,
    )


def test_no_tissue_tile_raises_insufficient_data() -> None:
    with pytest.raises(InsufficientDataError, match="0 tissue tile"):
        blur.fit_focus_gmm(_tiles(50, intensity=10.0), intensity_threshold=100.0)


def test_no_tissue_tile_falls_back_to_the_percentile_threshold() -> None:
    _idx, _idx2d, df, gmm, _gmm2d, _thr = _classify(_tiles(50, intensity=10.0))
    assert gmm is None
    assert "is_blurred_gmm" in df.columns


def test_a_missing_focus_column_raises_instead_of_falling_back() -> None:
    df = _tiles(50, intensity=500.0).drop(columns=["dapi_lap_var"])
    with pytest.raises(ValueError, match="dapi_lap_var"):
        _classify(df)


def test_a_1d_fit_error_other_than_insufficient_data_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken(*args: Any, **kwargs: Any) -> None:
        raise ValueError("the 1D fit broke")

    monkeypatch.setattr(blur, "fit_focus_gmm", _broken)
    with pytest.raises(ValueError, match="the 1D fit broke"):
        _classify(_tiles(50, intensity=500.0))


def test_the_tile_blur_result_names_its_parts() -> None:
    result = _classify(_tiles(50, intensity=500.0))
    assert result.gmm is not None and result.gmm_2d is not None
    assert result.blur_component_idx in (0, 1) and result.blur_component_idx_2d in (0, 1)
    assert "is_blurred_gmm_2d" in result.df_grid_roi.columns
    assert result.roi_threshold == float(np.percentile(result.df_grid_roi["dapi_focus_score"], 10))


def test_the_2d_log_does_not_call_the_low_intensity_tiles_blurred(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The 2D class has no intensity gate: a dim tissue tile keeps its GMM class.
    tiles = _tiles(50, intensity=500.0)
    tiles.loc[:9, "dapi_intensity"] = 10.0
    with caplog.at_level("INFO"):
        result = _classify(tiles)
    lines = [r.getMessage() for r in caplog.records]
    start = lines.index("  2D GMM-based blur classification completed")
    assert not any("auto-blurred" in line for line in lines[start:]), lines[start:]
    assert "    Low-intensity tiles (not a 2D GMM gate): 10 (20.0%)" in lines[start:]
    assert not result.df_grid_roi.loc[:9, "is_blurred_gmm_2d"].all()


def test_the_2d_gmm_needs_the_tissue_coverage_column() -> None:
    df = _tiles(50, intensity=500.0).drop(columns="tissue_coverage")
    with pytest.raises(KeyError, match="tissue_coverage"):
        _classify(df)


def test_the_blur_config_without_a_1d_gmm_names_the_percentile_rule() -> None:
    result = _classify(_tiles(50, intensity=10.0))
    assert result.gmm is None
    config = blur.blur_threshold_config(
        result, blur_prob_threshold=0.5, focus_percentile=10.0, intensity_threshold=100.0
    )
    assert config["gmm_1d"]["status"] == "fallback"
    assert config["gmm_1d"]["roi_focus_score_threshold"] == result.roi_threshold
    assert config["gmm_1d"]["fraction_rois_blurred_gmm"] == 100.0


def test_the_blur_config_holds_both_fitted_models() -> None:
    result = _classify(_tiles(50, intensity=500.0))
    config = blur.blur_threshold_config(
        result, blur_prob_threshold=0.5, focus_percentile=10.0, intensity_threshold=100.0
    )
    assert config["gmm_1d"]["n_components"] == blur.GMM_COMPONENTS
    assert len(config["gmm_2d"]["component_means"]) == blur.GMM_COMPONENTS
    assert config["units"]["component_means_2d"] == "[log1p(focus_score), log1p(lap_var)]"
