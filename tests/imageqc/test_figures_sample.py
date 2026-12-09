"""Tests of savier.imageqc.figures_sample."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.stats
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from savier.imageqc import figures_sample

N_HIGH, N_LOW, N_MID = 200, 60, 40


def _cells() -> pd.DataFrame:
    """Cells on a slide 100 wide and 300 high; the last N_MID are neither high nor low."""
    rng = np.random.default_rng(3)
    n = N_HIGH + N_LOW + N_MID
    kind = np.array(["high"] * N_HIGH + ["low"] * N_LOW + ["mid"] * N_MID)
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 300, n)
    x[[0, 1]], y[[0, 1]] = (0.0, 100.0), (0.0, 300.0)
    return pd.DataFrame(
        {
            "centroid-0": y,
            "centroid-1": x,
            "CCFS_DAPI": rng.uniform(0.05, 1.0, n),
            "transcript_counts": rng.integers(1, 500, n),
            "is_high_nuclear_texture": kind == "high",
            "is_low_nuclear_texture": kind == "low",
        }
    )


def _ccfs_scatter(
    figures_dir: Path,
    figures_source_dir: Path | None = None,
    cells: pd.DataFrame | None = None,
    max_scatter_points: int = 0,
) -> None:
    figures_sample.plot_ccfs_thresholded(
        figures_dir=figures_dir,
        figures_source_dir=figures_source_dir,
        myData=_cells() if cells is None else cells,
        max_scatter_points=max_scatter_points,
    )


def _texture_scatter(
    figures_dir: Path, figures_source_dir: Path | None = None, max_scatter_points: int = 0
) -> None:
    figures_sample.plot_nuclear_texture_vs_transcripts(
        _cells(),
        figures_dir,
        figures_source_dir,
        ccfs_low_texture_threshold=0.3,
        max_points=max_scatter_points,
    )


def _capture(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> dict[Path, Figure]:
    """Replace save_figure with a spy; return the figures it gets, by path."""
    saved: dict[Path, Figure] = {}
    monkeypatch.setattr(module, "save_figure", lambda fig, path, **kw: saved.update({path: fig}))
    return saved


@pytest.fixture
def scatters(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """The (x, y) arrays of every Axes.scatter call."""
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    scatter = matplotlib.axes.Axes.scatter

    def _spy(
        self: matplotlib.axes.Axes, x: ArrayLike, y: ArrayLike, *args: Any, **kwargs: Any
    ) -> PathCollection:
        calls.append((np.asarray(x), np.asarray(y)))
        return scatter(self, x, y, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "scatter", _spy)
    return calls


# plot_ccfs_thresholded


def test_the_ccfs_scatter_writes_the_png_and_no_csv_without_a_source_dir(tmp_path: Path) -> None:
    _ccfs_scatter(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ccfs_thresholded.png"]


def test_the_ccfs_scatter_csv_holds_every_cell_and_its_texture_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch, figures_sample)
    cells = _cells()
    _ccfs_scatter(tmp_path, tmp_path, cells)
    table = pd.read_csv(tmp_path / "ccfs_thresholded.csv")
    assert list(table.columns) == [
        "centroid-1",
        "centroid-0",
        "CCFS_DAPI",
        "is_low_nuclear_texture",
    ]
    assert len(table) == len(cells)
    assert table["is_low_nuclear_texture"].sum() == N_LOW


def test_the_ccfs_scatter_draws_the_high_then_the_low_texture_cells_upside_down(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scatters: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    _capture(monkeypatch, figures_sample)
    cells = _cells()
    _ccfs_scatter(tmp_path, cells=cells)
    (high_x, high_y), (low_x, low_y) = scatters
    high = cells[cells["is_high_nuclear_texture"]]
    low = cells[cells["is_low_nuclear_texture"]]
    assert np.array_equal(high_x, high["centroid-1"]) and np.array_equal(
        high_y, -high["centroid-0"]
    )
    assert np.array_equal(low_x, low["centroid-1"]) and np.array_equal(low_y, -low["centroid-0"])


@pytest.mark.parametrize(("max_points", "drawn"), [(50, [50, 50]), (0, [N_HIGH, N_LOW])])
def test_the_ccfs_scatter_draws_at_most_max_points_per_class(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scatters: list[tuple[np.ndarray, np.ndarray]],
    max_points: int,
    drawn: list[int],
) -> None:
    _capture(monkeypatch, figures_sample)
    _ccfs_scatter(tmp_path, max_scatter_points=max_points)
    assert [len(x) for x, _ in scatters] == drawn


def test_the_ccfs_scatter_follows_the_slide_aspect_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _capture(monkeypatch, figures_sample)
    _ccfs_scatter(tmp_path)
    fig = saved[tmp_path / "ccfs_thresholded.png"]
    assert tuple(fig.get_size_inches()) == (6.0, 18.0), "the slide is 3 times higher than wide"


@pytest.mark.parametrize("n_cells", [0, 1], ids=["no-cell", "one-cell"])
def test_the_ccfs_scatter_of_a_slide_without_extent_draws_a_square_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_cells: int
) -> None:
    saved = _capture(monkeypatch, figures_sample)
    _ccfs_scatter(tmp_path, cells=_cells().iloc[:n_cells])
    fig = saved[tmp_path / "ccfs_thresholded.png"]
    assert tuple(fig.get_size_inches()) == (6.0, 6.0)


def test_the_ccfs_scatter_without_the_texture_classes_raises(tmp_path: Path) -> None:
    cells = _cells().drop(columns="is_high_nuclear_texture")
    with pytest.raises(KeyError, match="is_high_nuclear_texture"):
        _ccfs_scatter(tmp_path, cells=cells)


# plot_nuclear_texture_vs_transcripts


def test_the_texture_scatter_writes_the_png_and_no_csv_without_a_source_dir(tmp_path: Path) -> None:
    _texture_scatter(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nuclear_texture_vs_transcripts_log.png"]


def test_the_texture_scatter_csv_holds_the_counts_and_the_texture_of_every_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch, figures_sample)
    _texture_scatter(tmp_path, tmp_path)
    table = pd.read_csv(tmp_path / "nuclear_texture_vs_transcripts_log.csv")
    assert list(table.columns) == ["transcript_counts", "CCFS_DAPI"]
    assert len(table) == len(_cells())


@pytest.mark.parametrize(("max_points", "drawn"), [(50, 50), (0, N_HIGH + N_LOW + N_MID)])
def test_the_texture_scatter_draws_at_most_max_points(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scatters: list[tuple[np.ndarray, np.ndarray]],
    max_points: int,
    drawn: int,
) -> None:
    _capture(monkeypatch, figures_sample)
    _texture_scatter(tmp_path, max_scatter_points=max_points)
    assert [len(x) for x, _ in scatters] == [drawn]


def test_the_texture_scatter_returns_the_files_it_wrote(tmp_path: Path) -> None:
    tables = tmp_path / "figures_source"
    tables.mkdir()
    written = figures_sample.plot_nuclear_texture_vs_transcripts(
        _cells(), tmp_path, tables, ccfs_low_texture_threshold=0.3, max_points=0
    )
    assert written == [
        tmp_path / "nuclear_texture_vs_transcripts_log.png",
        tables / "nuclear_texture_vs_transcripts_log.csv",
    ]
    assert all(path.is_file() for path in written)


def test_the_texture_scatter_without_a_valid_cell_warns_and_writes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cells = _cells().assign(CCFS_DAPI=np.nan)
    written = figures_sample.plot_nuclear_texture_vs_transcripts(
        cells, tmp_path, tmp_path, ccfs_low_texture_threshold=0.3, max_points=0
    )
    assert written == []
    assert "nuclear texture vs transcripts — skipping" in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_a_density_estimate_error_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: Any, **kwargs: Any) -> NoReturn:
        raise np.linalg.LinAlgError("singular matrix")

    monkeypatch.setattr(scipy.stats, "gaussian_kde", _boom)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        _texture_scatter(tmp_path)


def test_the_texture_scatter_draws_the_low_texture_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _capture(monkeypatch, figures_sample)
    _texture_scatter(tmp_path)
    fig = saved[tmp_path / "nuclear_texture_vs_transcripts_log.png"]
    assert [list(np.asarray(line.get_ydata())) for line in fig.axes[0].lines] == [[0.3, 0.3]]


@pytest.mark.parametrize("plot", [_ccfs_scatter, _texture_scatter], ids=["ccfs", "texture"])
def test_no_figure_stays_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plot: Callable[[Path], None]
) -> None:
    _capture(monkeypatch, figures_sample)
    plt.close("all")
    plot(tmp_path)
    assert plt.get_fignums() == []


# generate_all_figures


def _generate(figures_dir: Path, cells: pd.DataFrame, full_outputs: bool) -> None:
    figures_sample.generate_all_figures(
        {"figures_dir": figures_dir},
        cells,
        cells,
        0.3,
        full_outputs=full_outputs,
        max_scatter_points=100,
    )


def test_generate_all_figures_writes_only_the_embedded_png_by_default(tmp_path: Path) -> None:
    _generate(tmp_path, _cells(), full_outputs=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nuclear_texture_vs_transcripts_log.png"]


def test_generate_all_figures_with_source_tables_writes_the_csvs(tmp_path: Path) -> None:
    figures_dir = tmp_path / "figures"
    _generate(figures_dir, _cells(), full_outputs=True)
    assert sorted(p.name for p in (figures_dir / "figures_source").iterdir()) == [
        "ccfs_thresholded.csv",
        "nuclear_texture_vs_transcripts_log.csv",
    ]
    assert (figures_dir / "ccfs_thresholded.png").is_file()
    assert (figures_dir / "nuclear_texture_vs_transcripts_log.png").is_file()


def test_generate_all_figures_names_the_failed_task_after_the_others_finish(tmp_path: Path) -> None:
    cells = _cells().drop(columns="is_low_nuclear_texture")
    with pytest.raises(RuntimeError, match=r"plot_ccfs_thresholded \(exit 1\)"):
        _generate(tmp_path, cells, full_outputs=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "figures_source",
        "nuclear_texture_vs_transcripts_log.png",
    ]
