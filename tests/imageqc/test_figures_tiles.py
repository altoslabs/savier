"""Tests of savier.imageqc.figures_tiles."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, cast

import matplotlib.axes
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from savier import figures
from savier.exceptions import BundleError
from savier.imageqc import figures_tiles


def _tiles(n: int, tissue_coverage: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "focus_score": rng.random(n),
            "focus_score_norm": rng.random(n),
            "dapi_focus_score": rng.random(n),
            "dapi_intensity": rng.uniform(10, 5000, n),
            "tissue_coverage": rng.random(n) if tissue_coverage is None else tissue_coverage,
            "is_blurred_gmm_2d": rng.random(n) < 0.3,
        }
    )


def test_the_focus_intensity_scatter_draws_no_empty_legend(tmp_path: Path) -> None:
    tiles = _tiles(200)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="No artists with labels")
        figures_tiles.plot_roi_focus_vs_intensity(
            tiles, tmp_path, None, max_points=10_000, pdf=True
        )
    assert (tmp_path / "roi_focus_vs_intensity.png").exists()


@pytest.mark.parametrize(("max_points", "drawn"), [(50, 50), (0, 300)])
def test_the_focus_intensity_scatter_draws_max_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_points: int, drawn: int
) -> None:
    sizes: list[int] = []
    scatter = matplotlib.axes.Axes.scatter

    def _spy(self: matplotlib.axes.Axes, x: Any, *args: Any, **kwargs: Any) -> PathCollection:
        sizes.append(len(x))
        return scatter(self, x, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "scatter", _spy)
    figures_tiles.plot_roi_focus_vs_intensity(
        _tiles(300, tissue_coverage=1.0), tmp_path, None, max_points=max_points, pdf=True
    )
    assert sizes == [drawn]


def _generate(
    data: dict[str, Any],
    small0: np.ndarray | None = None,
    small1: np.ndarray | None = None,
    small2: np.ndarray | None = None,
    multistain: np.ndarray | None = None,
) -> None:
    """generate_roi_figures with no tile table; it raises before it needs one."""
    unread: list[Any] = [None] * 5
    figures_tiles.generate_roi_figures(
        data,
        cast(np.ndarray, small0),
        small1,
        small2,
        *unread,
        multistain_whole_sample=multistain,
        multistain_distance_map=multistain,
        multistain_distance_map2=multistain,
        min_tissue_coverage=0.2,
        snr_thresholds={},
        max_scatter_points=0,
        full_outputs=True,
    )


def test_the_tile_figures_without_a_bundle_pixel_size_raise(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text(json.dumps({"analysis_sw_version": "x"}))
    data = {"xenium_bundle_dir": tmp_path, "figures_dir": tmp_path / "figures"}
    with pytest.raises(BundleError, match="pixel_size"):
        _generate(data)
    assert not (tmp_path / "figures").exists()


def test_the_tile_figures_of_a_dapi_only_bundle_raise_before_the_pool(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.2125}))
    data = {"xenium_bundle_dir": tmp_path, "figures_dir": tmp_path / "figures"}
    with pytest.raises(BundleError, match="boundary and interior"):
        _generate(data, small0=np.ones((8, 8), dtype=np.uint16))
    assert not (tmp_path / "figures").exists()


def test_the_tile_figures_without_the_all_stain_mask_raise_before_the_pool(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.2125}))
    data = {"xenium_bundle_dir": tmp_path, "figures_dir": tmp_path / "figures"}
    image = np.ones((8, 8), dtype=np.uint16)
    with pytest.raises(ValueError, match="all-stain tissue mask"):
        _generate(data, small0=image, small1=image, small2=image)
    assert not (tmp_path / "figures").exists()


# plot_cross_section_concordance

SNR_THRESHOLDS = {"neg_pct_warn": 0.05, "neg_pct_fail": 0.2, "ratio_warn": 20.0, "ratio_fail": 5.0}


def _snr_tiles(n: int = 40) -> pd.DataFrame:
    """Tissue tiles with transcripts; the even tiles have no negative-probe transcripts."""
    rng = np.random.default_rng(1)
    real = rng.integers(10, 500, n)
    neg = np.where(np.arange(n) % 2 == 0, 0, rng.integers(1, 20, n))
    return pd.DataFrame(
        {
            "roi_id": np.arange(n),
            "focus_score": rng.random(n),
            "dapi_intensity": rng.uniform(10, 5000, n),
            "overlaps_tissue": True,
            "snr_real_tx": real,
            "snr_neg_tx": neg,
            "snr_total_tx": real + neg,
            "neg_pct": neg / (real + neg),
            "roi_tx_snr_ratio": np.where(neg > 0, real / np.maximum(neg, 1), np.nan),
            "is_blurred_gmm_2d": rng.random(n) < 0.3,
        }
    )


def _concordance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiles: pd.DataFrame) -> Figure:
    saved: dict[Path, Figure] = {}
    monkeypatch.setattr(figures, "save_figure", lambda fig, path, **kw: saved.update({path: fig}))
    figures_tiles.plot_cross_section_concordance(
        tiles, tmp_path, tmp_path, SNR_THRESHOLDS, max_points=0, pdf=True
    )
    return saved[tmp_path / "cross_section_concordance.png"]


def test_the_concordance_keeps_the_tiles_without_negative_transcripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiles = _snr_tiles()
    fig = _concordance(tmp_path, monkeypatch, tiles)
    top = fig.axes[0]
    assert "n = 40 tiles" in top.texts[0].get_text()
    shown = (tiles["snr_real_tx"] + 1) / (tiles["snr_neg_tx"] + 1)
    offsets = top.collections[0].get_offsets()
    assert isinstance(offsets, np.ndarray)
    assert np.allclose(offsets[:, 1], np.log1p(shown))
    assert "(real+1)/(neg+1)" in top.get_ylabel()


def test_the_concordance_csv_holds_the_shown_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiles = _snr_tiles()
    _concordance(tmp_path, monkeypatch, tiles)
    table = pd.read_csv(tmp_path / "cross_section_concordance.csv")
    assert len(table) == len(tiles)
    assert np.allclose(
        table["tx_snr_ratio_pseudocount"],
        (tiles["snr_real_tx"] + 1) / (tiles["snr_neg_tx"] + 1),
    )
    assert table["roi_tx_snr_ratio"].isna().sum() == 20, "the raw ratio column stays raw"


# plot_roi_focus_vs_intensity, plot_roi_focus_distribution: the plotted class


def _focus_tables(tmp_path: Path, tiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    figures_tiles.plot_roi_focus_vs_intensity(tiles, tmp_path, tmp_path, max_points=0, pdf=True)
    figures_tiles.plot_roi_focus_distribution(tiles, tmp_path, tmp_path, pdf=True)
    return (
        pd.read_csv(tmp_path / "roi_focus_vs_intensity.csv"),
        pd.read_csv(tmp_path / "roi_focus_distribution_tissue.csv"),
    )


def test_the_focus_csvs_hold_the_plotted_2d_gmm_class(tmp_path: Path) -> None:
    tiles = _tiles(200, tissue_coverage=1.0)
    scatter, distribution = _focus_tables(tmp_path, tiles)
    assert list(scatter["is_blurred_gmm_2d"]) == list(tiles["is_blurred_gmm_2d"])
    assert list(distribution["is_blurred_gmm_2d"]) == list(tiles["is_blurred_gmm_2d"])


def _without_2d_gmm(n: int = 200) -> pd.DataFrame:
    """No 2D class (the 2D GMM was not fitted); 60 of 200 tiles are 1D-blurred while
    no tile is at or below the fixed normalised-score threshold of -1."""
    tiles = _tiles(n, tissue_coverage=1.0).drop(columns="is_blurred_gmm_2d")
    tiles["is_blurred_gmm"] = np.arange(n) < 60
    return tiles


def test_without_the_2d_gmm_the_focus_csvs_hold_the_1d_class(tmp_path: Path) -> None:
    tiles = _without_2d_gmm()
    scatter, distribution = _focus_tables(tmp_path, tiles)
    assert scatter["is_blurred_gmm"].sum() == 60
    assert distribution["is_blurred_gmm"].sum() == 60


def test_without_the_2d_gmm_the_focus_figures_show_the_1d_blurred_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = {}
    monkeypatch.setattr(figures, "save_figure", lambda fig, path, **kw: saved.update({path: fig}))
    tiles = _without_2d_gmm()
    figures_tiles.plot_roi_focus_vs_intensity(tiles, tmp_path, None, max_points=0, pdf=True)
    figures_tiles.plot_roi_focus_distribution(tiles, tmp_path, None, pdf=True)
    scatter = saved[tmp_path / "roi_focus_vs_intensity.png"].axes[0]
    distribution = saved[tmp_path / "roi_focus_distribution_tissue.png"].axes[0]
    assert "Red: Blurred (60, 30.0%)" in scatter.texts[0].get_text()
    assert "1D GMM Classification" in scatter.get_title()
    assert "Blurred: 30.0%" in distribution.texts[0].get_text()
    assert "1D GMM Classification" in distribution.get_title()


def test_a_tile_is_low_texture_at_or_below_the_focus_norm_threshold() -> None:
    norm = pd.Series([-2.0, -1.0, -0.5, np.nan])
    assert figures_tiles.tile_low_texture(norm).tolist() == [True, True, False, False]
