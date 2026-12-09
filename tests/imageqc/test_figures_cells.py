"""Tests of savier.imageqc.figures_cells."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import matplotlib.image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.stats

from savier.imageqc import figures_cells

LOW_RED = (0xD6, 0x27, 0x28)
HIGH_BLUE = (0x1F, 0x77, 0xB4)


def _has_colour(png: Path, rgb: tuple[int, int, int]) -> bool:
    """True if the PNG has a pixel of the colour *rgb*."""
    pixels = np.round(matplotlib.image.imread(png)[..., :3] * 255).astype(int)
    return bool(np.all(pixels == rgb, axis=-1).any())


def _plot_texture_proportions(cells: pd.DataFrame, figures_dir: Path) -> Path:
    figures_cells.plot_nuclear_texture_proportions(cells, figures_dir, None, texture_threshold=0.5)
    return figures_dir / "nuclear_texture_proportions.png"


def _plot_blur_proportions(cells: pd.DataFrame, figures_dir: Path) -> Path:
    figures_cells.plot_tile_blur_proportions_roi(
        cells, figures_dir, None, roi_threshold=1.5, intensity_threshold=55.0
    )
    return figures_dir / "tile_blur_proportions_roi.png"


def _mixed_cells() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CCFS_DAPI": [0.2, 0.9, 0.3, 0.8, 0.7, 0.1],
            "is_blurred_roi": [True, False, True, False, False, True],
            "Cluster_kmeans10": [1, 1, 2, 2, 3, 3],
        }
    )


PlotProportions = Callable[[pd.DataFrame, Path], Path]


@pytest.mark.parametrize("plot", [_plot_texture_proportions, _plot_blur_proportions])
class TestProportionFigures:
    def test_the_png_shows_the_bars_of_both_classes(
        self, plot: PlotProportions, tmp_path: Path
    ) -> None:
        png = plot(_mixed_cells(), tmp_path)
        assert _has_colour(png, LOW_RED) and _has_colour(png, HIGH_BLUE)

    def test_no_figure_stays_open(self, plot: PlotProportions, tmp_path: Path) -> None:
        plt.close("all")
        plot(_mixed_cells(), tmp_path)
        assert plt.get_fignums() == []


def test_texture_proportions_with_no_low_texture_cell_draws_the_high_bars(tmp_path: Path) -> None:
    cells = _mixed_cells().assign(CCFS_DAPI=0.9)
    png = _plot_texture_proportions(cells, tmp_path)
    assert _has_colour(png, HIGH_BLUE)


def test_texture_proportions_with_no_high_texture_cell_draws_the_low_bars(tmp_path: Path) -> None:
    cells = _mixed_cells().assign(CCFS_DAPI=0.1)
    png = _plot_texture_proportions(cells, tmp_path)
    assert _has_colour(png, LOW_RED)


def test_blur_proportions_with_no_blurred_cell_draw_in_focus_in_blue(tmp_path: Path) -> None:
    cells = _mixed_cells().assign(is_blurred_roi=False)
    png = _plot_blur_proportions(cells, tmp_path)
    assert _has_colour(png, HIGH_BLUE)


def test_blur_proportions_with_every_cell_blurred_draw_blurred_in_red(tmp_path: Path) -> None:
    cells = _mixed_cells().assign(is_blurred_roi=True)
    png = _plot_blur_proportions(cells, tmp_path)
    assert _has_colour(png, LOW_RED)


def _intensity_cells(n: int = 300, dapi: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "transcript_counts": rng.integers(1, 500, n),
            "mean_intensity": rng.uniform(100, 4000, n) if dapi is None else dapi,
        }
    )


def test_a_density_estimate_error_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: Any, **kwargs: Any) -> NoReturn:
        raise np.linalg.LinAlgError("singular matrix")

    monkeypatch.setattr(scipy.stats, "gaussian_kde", _boom)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        figures_cells.plot_per_cell_intensity_vs_transcripts(
            _intensity_cells(), tmp_path, None, max_points=10_000
        )


@pytest.mark.parametrize(
    "cells",
    [_intensity_cells(n=1), _intensity_cells(n=2), _intensity_cells(dapi=500.0)],
    ids=["one-cell", "two-cells", "constant-dapi"],
)
def test_a_density_scatter_without_a_density_estimate_draws_the_cells_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, cells: pd.DataFrame
) -> None:
    written = figures_cells.plot_per_cell_intensity_vs_transcripts(
        cells, tmp_path, None, max_points=0
    )
    assert written == [tmp_path / "dapi_intensity_vs_transcripts_log.png"]
    assert "DAPI intensity vs transcripts: " in caplog.text
    assert "no density estimate" in caplog.text


def test_the_gmm_focus_scatter_without_a_complete_cell_warns_and_writes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cells = pd.DataFrame(
        {
            "transcript_counts": [3, np.nan],
            "DAPI_RFSnorm_roi": [np.nan, 0.4],
            "is_blurred_gmm_2d_roi": [True, False],
        }
    )
    assert figures_cells.plot_gmm_focus_vs_transcripts(cells, tmp_path, tmp_path) == []
    assert "skipping GMM focus vs transcripts plot" in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_the_threshold_blur_proportions_title_shows_the_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells = pd.DataFrame(
        {"is_blurred_roi": [True, False, False, True], "Cluster_kmeans10": [1, 1, 2, 2]}
    )
    titles: list[str] = []
    monkeypatch.setattr(figures_cells.plt, "title", lambda text, **kw: titles.append(text))
    figures_cells.plot_tile_blur_proportions_roi(
        cells, tmp_path, None, roi_threshold=3.25, intensity_threshold=100.0
    )
    assert titles == [
        "Proportion of Cells by Tile-based Blur Score\n"
        "(Raw score threshold: 3.25, Intensity threshold: 100.0)"
    ]


def test_copy_figures_copies_only_the_given_paths(tmp_path: Path) -> None:
    source, target = tmp_path / "figures_cell_centred", tmp_path / "figures"
    (source / "figures_source").mkdir(parents=True)
    target.mkdir()
    (source / "stale.png").write_bytes(b"from an older run")
    (source / "a.png").write_bytes(b"\x89PNG one")
    (source / "figures_source" / "a.csv").write_text("x\n1\n")
    figures_cells.copy_figures(
        [source / "a.png", source / "figures_source" / "a.csv"], source, target
    )
    assert (target / "a.png").read_bytes() == b"\x89PNG one"
    assert (target / "figures_source" / "a.csv").read_text() == "x\n1\n"
    assert not (target / "stale.png").exists()


def test_a_cell_figure_returns_the_files_it_wrote(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    cells = pd.DataFrame(
        {
            "DAPI_RFSnorm_roi": rng.random(60),
            "is_blurred_roi": rng.random(60) < 0.4,
            "Cluster_kmeans10": rng.integers(1, 4, 60),
        }
    )
    tables = tmp_path / "figures_source"
    tables.mkdir()
    written = figures_cells.plot_tile_blur_proportions_roi(
        cells, tmp_path, tables, roi_threshold=1.5, intensity_threshold=55.0
    )
    assert written == [
        tmp_path / "tile_blur_proportions_roi.png",
        tables / "tile_blur_proportions_roi.csv",
    ]
    assert all(path.is_file() for path in written)


def test_the_gmm_focus_scatter_shows_every_cell_that_its_legend_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The score is median-centred, so it can be 0 or negative, and a cell can have no
    # transcripts.
    saved = {}
    monkeypatch.setattr(
        figures_cells, "save_figure", lambda fig, path, **kw: saved.update({path: fig})
    )
    cells = pd.DataFrame(
        {
            "transcript_counts": [0, 1, 5, 40, 300, 2000],
            "DAPI_RFSnorm_roi": [-3.0, -0.5, 0.0, 0.4, 12.0, 800.0],
            "is_blurred_gmm_2d_roi": [True, True, True, False, False, False],
        }
    )
    figures_cells.plot_gmm_focus_vs_transcripts(cells, tmp_path, None)
    fig = saved[tmp_path / "gmm_focus_vs_transcripts.png"]
    ax = fig.axes[0]
    fig.canvas.draw()
    legend = ax.get_legend()
    assert legend is not None
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["In Focus (3)", "Blurred (3)"]
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    for points in ax.collections:
        # A point is drawn when its display position is finite and inside the view.
        xy = points.get_offsets()
        assert isinstance(xy, np.ndarray)
        shown = np.isfinite(ax.transData.transform(xy)).all(axis=1)
        inside = (xy[:, 0] >= x_lo) & (xy[:, 0] <= x_hi) & (xy[:, 1] >= y_lo) & (xy[:, 1] <= y_hi)
        assert (shown & inside).all(), xy
    assert sum(len(np.asarray(p.get_offsets())) for p in ax.collections) == len(cells)
