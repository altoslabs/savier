"""Tests of savier.imageqc.figures_maps."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Polygon
from numpy.typing import NDArray

from savier import figures
from savier.imageqc import figures_maps

#: Shape of the down-sampled DAPI image; one tile is 80 full-resolution pixels,
#: so 10 down-sampled pixels, and the image holds 4 x 6 tiles.
SMALL_SHAPE = (40, 60)
TILE = 80
#: The tissue gate of the blur rule (min_tissue_coverage_for_intensity_qc).
BLUR_GATE = 0.2
#: The return type of Axes.hist.
HistResult = tuple[
    np.ndarray | list[np.ndarray], np.ndarray, BarContainer | Polygon | list[BarContainer | Polygon]
]
SNR_THRESHOLDS = {"neg_pct_warn": 0.05, "neg_pct_fail": 0.2, "ratio_warn": 20.0, "ratio_fail": 5.0}


def _small0() -> NDArray[np.uint16]:
    return np.random.default_rng(0).integers(100, 2000, SMALL_SHAPE).astype(np.uint16)


def _tiles(out_of_bounds: bool = False) -> pd.DataFrame:
    """A 4 x 6 grid of tiles that covers the image; tiles of column 0 are blurred."""
    rows = []
    for r in range(4):
        for c in range(6):
            rows.append(
                {"x1": c * TILE, "x2": (c + 1) * TILE, "y1": r * TILE, "y2": (r + 1) * TILE}
            )
    if out_of_bounds:
        rows.append({"x1": 6 * TILE, "x2": 7 * TILE, "y1": 0, "y2": TILE})
    df = pd.DataFrame(rows)
    df.insert(0, "roi_id", range(len(df)))
    first_column = df["x1"] == 0
    df["focus_score"] = 1.0
    df["focus_score_norm"] = np.where(first_column, -2.0, 0.5)
    df["raw_intensity"] = 1000.0
    df["tissue_coverage"] = 1.0
    df["is_blurred_gmm"] = first_column  # the 1D class; classify_tile_blur always writes it
    return df


def _capture(monkeypatch: pytest.MonkeyPatch) -> dict[Path, Figure]:
    """Replace save_figure with a spy; return the figures it gets, by path.

    The maps save with save_figure directly, or through figures.save_png_and_pdf.
    """
    saved: dict[Path, Figure] = {}
    for module in (figures_maps, figures):
        monkeypatch.setattr(
            module, "save_figure", lambda fig, path, **kw: saved.update({path: fig})
        )
    return saved


def _drawn(ax: matplotlib.axes.Axes, index: int) -> NDArray[np.float64]:
    """The array of image *index* of *ax*, with masked pixels as NaN."""
    return np.ma.filled(np.ma.asarray(ax.images[index].get_array()).astype(float), np.nan)


def _hline_levels(ax: matplotlib.axes.Axes) -> list[float]:
    return [float(np.asarray(line.get_ydata())[0]) for line in ax.lines]


def _is_red(patch: Patch) -> bool:
    return tuple(patch.get_facecolor()[:3]) == (1.0, 0.0, 0.0)


# plot_grid_roi_focus_heatmap


def _focus_heatmap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiles: pd.DataFrame | None = None,
    **kwargs: Any,
) -> Figure:
    saved = _capture(monkeypatch)
    figures_maps.plot_grid_roi_focus_heatmap(
        _tiles() if tiles is None else tiles,
        _small0(),
        tmp_path,
        None,
        min_tissue_coverage=BLUR_GATE,
        **kwargs,
    )
    return saved[tmp_path / "grid_roi_focus_heatmap.png"]


def test_the_focus_heatmap_writes_the_png_and_no_csv_without_a_source_dir(tmp_path: Path) -> None:
    figures_maps.plot_grid_roi_focus_heatmap(
        _tiles(), _small0(), tmp_path, None, min_tissue_coverage=BLUR_GATE
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["grid_roi_focus_heatmap.png"]


def test_the_focus_heatmap_csv_adds_the_down_sampled_tile_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch)
    tiles = _tiles()
    figures_maps.plot_grid_roi_focus_heatmap(
        tiles, _small0(), tmp_path, tmp_path, min_tissue_coverage=BLUR_GATE
    )
    table = pd.read_csv(tmp_path / "grid_roi_focus_heatmap.csv")
    assert list(table.columns) == [*tiles.columns, "x1_ds", "x2_ds", "y1_ds", "y2_ds"]
    assert np.array_equal(table["x2_ds"], tiles["x2"] / 8)
    assert np.array_equal(table["y1_ds"], tiles["y1"] / 8)


def test_the_focus_heatmap_draws_the_binned_focus_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One row and one column larger than small0, as the streaming canvas can be.
    heatmap = np.full((41, 61), 4.0)
    heatmap[:, :30] = 2.0
    heatmap[:5, :5] = 0.0  # no tissue
    fig = _focus_heatmap(tmp_path, monkeypatch, focus_heatmap=heatmap)
    drawn = _drawn(fig.axes[0], 1)
    vmin, vmax = fig.axes[0].images[1].get_clim()
    assert drawn.shape == SMALL_SHAPE
    assert (vmin, vmax) == (2.0, 4.0)
    assert np.all(drawn[:5, :5] == vmin), "a bin without tissue is drawn at vmin"
    assert np.all(drawn[10:, 5:30] == 2.0) and np.all(drawn[:, 30:] == 4.0)


def test_the_focus_heatmap_prefers_the_down_sampled_map_to_the_focus_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = _focus_heatmap(
        tmp_path,
        monkeypatch,
        focus_heatmap=np.full(SMALL_SHAPE, 2.0),
        focus_maps={"dapi_focus_map": np.full((320, 480), 9.0, dtype=np.float32)},
    )
    assert np.all(_drawn(fig.axes[0], 1) == 2.0)


def test_the_focus_heatmap_block_averages_the_full_resolution_dapi_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    focus_maps = {"dapi_focus_map": np.full((320, 480), 3.0, dtype=np.float32)}
    fig = _focus_heatmap(tmp_path, monkeypatch, focus_maps=focus_maps)
    drawn = _drawn(fig.axes[0], 1)
    assert drawn.shape == SMALL_SHAPE and np.allclose(drawn, 3.0)


@pytest.mark.parametrize("focus_maps", [None, {"dapi_focus_map": None}])
def test_the_focus_heatmap_without_a_focus_map_draws_one_patch_per_tile_in_the_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    focus_maps: dict[str, NDArray[np.float32] | None] | None,
) -> None:
    fig = _focus_heatmap(
        tmp_path, monkeypatch, tiles=_tiles(out_of_bounds=True), focus_maps=focus_maps
    )
    assert len(fig.axes[0].images) == 1, "only the DAPI background is drawn as an image"
    assert len(fig.axes[0].patches) == 24


def test_the_focus_classification_paints_the_gmm_class_of_each_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiles = _tiles(out_of_bounds=True)
    tiles["is_blurred_gmm_2d"] = tiles["x1"] == 0
    fig = _focus_heatmap(tmp_path, monkeypatch, tiles=tiles)
    drawn = _drawn(fig.axes[1], 1)
    assert drawn.shape == SMALL_SHAPE
    assert np.all(drawn[:, :10] == 0.0) and np.all(drawn[:, 10:] == 1.0)
    assert len(fig.axes[1].patches) == 0


def test_the_focus_classification_leaves_the_tiles_below_the_blur_gate_transparent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # classify_roi_blur_2d marks every tile below the gate blurred; painted, they show red.
    tiles = _tiles()
    tiles["is_blurred_gmm_2d"] = False
    off_tissue = tiles["x1"] >= 4 * TILE  # columns 4 and 5: image columns 40-60
    tiles.loc[off_tissue, "is_blurred_gmm_2d"] = True
    tiles.loc[off_tissue, "tissue_coverage"] = BLUR_GATE / 2
    tiles.loc[0, "tissue_coverage"] = 0.3  # above the gate, below MAJORITY_TISSUE_COVERAGE
    tiles.loc[6, "tissue_coverage"] = BLUR_GATE  # at the gate: tissue
    drawn = _drawn(_focus_heatmap(tmp_path, monkeypatch, tiles=tiles).axes[1], 1)
    assert np.all(np.isnan(drawn[:, 40:])), "the tiles below the gate stay NaN"
    assert np.all(drawn[:, :40] == 1.0), "tile 0 (coverage 0.3) and tile 6 stay painted"


def test_the_focus_classification_without_a_2d_gmm_paints_the_1d_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiles = _tiles()
    tiles["is_blurred_gmm"] = tiles["x1"] == TILE  # column 1 only
    fig = _focus_heatmap(tmp_path, monkeypatch, tiles=tiles)
    drawn = _drawn(fig.axes[1], 1)
    assert np.all(drawn[:, 10:20] == 0.0) and np.all(drawn[:, :10] == 1.0)
    assert np.all(drawn[:, 20:] == 1.0)
    assert fig.axes[1].get_title() == "Focus Classification (1D GMM)"
    assert len(fig.axes[1].patches) == 0


# plot_snr_roi_heatmap


def _snr_tiles() -> pd.DataFrame:
    """Tile 0 has no transcripts and tile 1 is off tissue; the 22 others are drawn."""
    df = _tiles()
    df["neg_pct"] = 0.1
    df["roi_tx_snr_ratio"] = 50.0
    df["roi_tx_snr_log"] = np.log10(50.0)
    df["snr_total_tx"] = 100
    df.loc[0, "snr_total_tx"] = 0
    df.loc[1, "tissue_coverage"] = 0.2
    df["snr_real_tx"] = 9
    df["snr_neg_tx"] = 0
    return df


def _snr_heatmap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiles: pd.DataFrame,
    thresholds: Mapping[str, float] = SNR_THRESHOLDS,
) -> Figure:
    saved = _capture(monkeypatch)
    figures_maps.plot_snr_roi_heatmap(tiles, _small0(), tmp_path, None, thresholds)
    return saved[tmp_path / "snr_heatmap.png"]


def test_the_snr_heatmap_writes_the_png_and_no_csv_without_a_source_dir(tmp_path: Path) -> None:
    figures_maps.plot_snr_roi_heatmap(_snr_tiles(), _small0(), tmp_path, None, SNR_THRESHOLDS)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["snr_heatmap.png"]


def test_the_snr_heatmap_csv_holds_the_drawn_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch)
    tiles = _snr_tiles().drop(columns="roi_tx_snr_log")
    figures_maps.plot_snr_roi_heatmap(tiles, _small0(), tmp_path, tmp_path, SNR_THRESHOLDS)
    table = pd.read_csv(tmp_path / "snr_heatmap.csv")
    assert list(table.columns) == [
        "roi_id",
        "x1",
        "x2",
        "y1",
        "y2",
        "neg_pct",
        "snr_real_tx",
        "snr_neg_tx",
        "roi_tx_snr_ratio",
        "tissue_coverage",
        "tx_snr_ratio_pseudocount",
        "x1_ds",
        "x2_ds",
        "y1_ds",
        "y2_ds",
    ]
    assert list(table["roi_id"]) == list(range(2, 24))


def test_the_snr_heatmap_csv_holds_the_painted_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig_saved = _capture(monkeypatch)
    tiles = _snr_tiles()
    tiles.loc[5, ["snr_real_tx", "snr_neg_tx"]] = (39, 3)
    figures_maps.plot_snr_roi_heatmap(tiles, _small0(), tmp_path, tmp_path, SNR_THRESHOLDS)
    table = pd.read_csv(tmp_path / "snr_heatmap.csv").set_index("roi_id")
    tile_5_ratio = (39 + 1) / (3 + 1)
    assert table.loc[5, "tx_snr_ratio_pseudocount"] == tile_5_ratio
    assert (table.drop(index=5)["tx_snr_ratio_pseudocount"] == (9 + 1) / (0 + 1)).all()
    # Tile 5 is row 0, column 5: image rows 0-10, columns 50-60.
    painted = _drawn(fig_saved[tmp_path / "snr_heatmap.png"].axes[1], 1)
    assert np.allclose(painted[:10, 50:], tile_5_ratio)


@pytest.mark.parametrize(
    "change",
    [{"snr_total_tx": 0}, {"tissue_coverage": 0.5}],
    ids=["no-transcripts", "no-tissue-tile"],
)
def test_the_snr_heatmap_without_a_tile_to_draw_writes_nothing(
    tmp_path: Path, change: dict[str, float]
) -> None:
    tiles = _snr_tiles().assign(**change)
    figures_maps.plot_snr_roi_heatmap(tiles, _small0(), tmp_path, tmp_path, SNR_THRESHOLDS)
    assert list(tmp_path.iterdir()) == []


def test_the_snr_heatmap_without_the_transcript_count_raises(tmp_path: Path) -> None:
    tiles = _snr_tiles().drop(columns="snr_total_tx")
    with pytest.raises(KeyError, match="snr_total_tx"):
        figures_maps.plot_snr_roi_heatmap(tiles, _small0(), tmp_path, None, SNR_THRESHOLDS)


def test_the_snr_heatmap_paints_neg_pct_on_the_drawn_tiles_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = _snr_heatmap(tmp_path, monkeypatch, _snr_tiles())
    drawn = _drawn(fig.axes[0], 1)
    assert np.all(np.isnan(drawn[:10, :20])), "tiles 0 and 1 stay transparent"
    assert np.allclose(drawn[:10, 20:], 0.1) and np.allclose(drawn[10:], 0.1)


def test_the_snr_ratio_panel_paints_the_pseudocount_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = _snr_heatmap(tmp_path, monkeypatch, _snr_tiles())
    assert np.allclose(_drawn(fig.axes[1], 1)[10:], (9 + 1) / (0 + 1))


def test_the_snr_heatmap_without_the_real_and_negative_counts_raises(tmp_path: Path) -> None:
    # compute_roi_snr writes the counts with the ratio; a table without them is broken.
    tiles = _snr_tiles().drop(columns=["snr_real_tx", "snr_neg_tx"])
    with pytest.raises(KeyError, match="snr_real_tx"):
        figures_maps.plot_snr_roi_heatmap(tiles, _small0(), tmp_path, None, SNR_THRESHOLDS)


def test_the_snr_colorbars_show_the_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = _snr_heatmap(tmp_path, monkeypatch, _snr_tiles())
    assert _hline_levels(fig.axes[2]) == [0.05, 0.2]
    assert _hline_levels(fig.axes[3]) == [20.0, 5.0]


def test_a_ratio_threshold_of_zero_draws_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thresholds = {**SNR_THRESHOLDS, "ratio_warn": 0.0}
    fig = _snr_heatmap(tmp_path, monkeypatch, _snr_tiles(), thresholds)
    assert _hline_levels(fig.axes[3]) == [5.0]


# plot_intensity_assessment


def _intensity_tiles() -> pd.DataFrame:
    """24 tiles in the image and 1 tile outside it; IntRNA is not available."""
    df = _tiles(out_of_bounds=True)
    rng = np.random.default_rng(2)
    df["dapi_intensity"] = rng.uniform(500, 3000, len(df))
    df["boundary_intensity"] = rng.uniform(100, 900, len(df))
    df["intrna_intensity"] = np.nan
    return df


def _channel_stats(status: str) -> dict[str, float | str]:
    value = np.nan if status == "not_available" else 1000.0
    return {
        "mean": value,
        "median": value,
        "p10": value,
        "p90": value,
        "critical_threshold": 200.0,
        "pct_tissue_roi_below_critical": 0.0,
        "quality_status": status,
    }


#: The tissue_coverage cut of the intensity grade.
MIN_COVERAGE = 0.2

INTENSITY_STATS: dict[str, Mapping[str, float | str]] = {
    "_intensity_qc_scope": {"min_tissue_coverage": MIN_COVERAGE},
    "dapi": _channel_stats("pass"),
    "boundary": _channel_stats("warn"),
    "intrna": _channel_stats("not_available"),
}


def test_the_intensity_assessment_writes_pdf_and_png_and_no_csv_without_a_source_dir(
    tmp_path: Path,
) -> None:
    figures_maps.plot_intensity_assessment(
        _intensity_tiles(), INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "intensity_assessment.pdf",
        "intensity_assessment.png",
    ]


def test_the_intensity_assessment_csvs_hold_the_tiles_and_the_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch)
    tiles = _intensity_tiles()
    figures_maps.plot_intensity_assessment(
        tiles, INTENSITY_STATS, _small0(), tmp_path, tmp_path, pdf=True
    )
    table = pd.read_csv(tmp_path / "intensity_assessment.csv")
    stats = pd.read_csv(tmp_path / "intensity_assessment_statistics.csv")
    assert len(table) == len(tiles)
    assert {"center_x", "center_y", "dapi_intensity"} <= set(table.columns)
    assert list(stats.columns) == [
        "channel",
        "mean_intensity",
        "median_intensity",
        "p10_intensity",
        "p90_intensity",
        "critical_threshold",
        "pct_tissue_roi_below_critical",
        "quality_status",
    ]
    assert list(stats["quality_status"]) == ["pass", "warn", "not_available"]


def test_the_intensity_heatmaps_bin_the_tiles_in_the_image_of_available_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch)
    sizes: list[int] = []
    hexbin = matplotlib.axes.Axes.hexbin

    def _spy(
        self: matplotlib.axes.Axes,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *args: Any,
        **kwargs: Any,
    ) -> PolyCollection:
        sizes.append(len(x))
        return hexbin(self, x, y, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "hexbin", _spy)
    figures_maps.plot_intensity_assessment(
        _intensity_tiles(), INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
    )
    assert sizes == [24, 24], "two available channels, the tile outside the image dropped"


def test_the_intensity_histogram_drops_the_values_above_p99_9(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch)
    tiles = _intensity_tiles()
    tiles.loc[3, "dapi_intensity"] = 1e6
    values: list[np.ndarray] = []
    hist = matplotlib.axes.Axes.hist

    def _spy(
        self: matplotlib.axes.Axes, x: NDArray[np.float64], *args: Any, **kwargs: Any
    ) -> HistResult:
        values.append(np.asarray(x))
        return hist(self, x, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "hist", _spy)
    figures_maps.plot_intensity_assessment(
        tiles, INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
    )
    assert len(values) == 2
    assert len(values[0]) == len(tiles) - 1 and values[0].max() < 1e6


def test_the_intensity_histogram_bins_the_graded_tissue_tiles_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stats box and the floor come from the graded tiles; the histogram must too.
    saved = _capture(monkeypatch)
    tiles = _intensity_tiles()
    tiles.loc[:9, "tissue_coverage"] = MIN_COVERAGE / 2
    tiles.loc[10, "tissue_coverage"] = MIN_COVERAGE  # at the cut: graded
    values: list[np.ndarray] = []
    hist = matplotlib.axes.Axes.hist

    def _spy(
        self: matplotlib.axes.Axes, x: NDArray[np.float64], *args: Any, **kwargs: Any
    ) -> HistResult:
        values.append(np.asarray(x))
        return hist(self, x, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "hist", _spy)
    figures_maps.plot_intensity_assessment(
        tiles, INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
    )
    graded = tiles.loc[10:, "dapi_intensity"].to_numpy()
    assert np.array_equal(
        np.sort(values[0]), np.sort(graded[graded <= np.percentile(graded, 99.9)])
    )
    dapi_hist = saved[tmp_path / "intensity_assessment.png"].axes[0]
    box = dapi_hist.texts[0].get_text()
    assert box.startswith(f"Tissue tiles (coverage ≥ 0.2): {len(graded):,}\n"), box
    assert dapi_hist.get_ylabel() == "Number of tissue tiles"


def test_the_intensity_heatmaps_keep_the_tiles_below_the_coverage_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch)
    tiles = _intensity_tiles()
    tiles["tissue_coverage"] = 0.0
    sizes: list[int] = []
    hexbin = matplotlib.axes.Axes.hexbin

    def _spy(
        self: matplotlib.axes.Axes,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *args: Any,
        **kwargs: Any,
    ) -> PolyCollection:
        sizes.append(len(x))
        return hexbin(self, x, y, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "hexbin", _spy)
    figures_maps.plot_intensity_assessment(
        tiles, INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
    )
    assert sizes == [24, 24]


def test_an_unavailable_channel_shows_its_status_and_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _capture(monkeypatch)
    figures_maps.plot_intensity_assessment(
        _intensity_tiles(), INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
    )
    fig = saved[tmp_path / "intensity_assessment.png"]
    intrna_hist, intrna_map = fig.axes[2], fig.axes[5]
    assert intrna_hist.get_title() == "IntRNA Intensity Distribution\n(Status: NOT AVAILABLE)"
    assert [t.get_text() for t in intrna_map.texts] == ["IntRNA channel\nnot available"]


def test_the_intensity_assessment_without_a_channel_column_raises(tmp_path: Path) -> None:
    tiles = _intensity_tiles().drop(columns="boundary_intensity")
    with pytest.raises(KeyError, match="boundary_intensity"):
        figures_maps.plot_intensity_assessment(
            tiles, INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
        )


def test_the_intensity_assessment_does_not_change_the_tile_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch)
    tiles = _intensity_tiles()
    before = tiles.copy()
    figures_maps.plot_intensity_assessment(
        tiles, INTENSITY_STATS, _small0(), tmp_path, None, pdf=True
    )
    pd.testing.assert_frame_equal(tiles, before)


# The distance maps

_DISTANCE_FIGURES = [
    (figures_maps.plot_distance_map_edge, {"distance_map": np.full(SMALL_SHAPE, -10.0)}),
    (figures_maps.plot_distance_map_holes, {"distance_map2": np.full(SMALL_SHAPE, -10.0)}),
    (
        figures_maps.plot_distance_maps,
        {"distance_map": np.full(SMALL_SHAPE, -10.0), "distance_map2": np.full(SMALL_SHAPE, -10.0)},
    ),
]


def _distance_figure(
    tmp_path: Path,
    figure: Callable[..., None],
    maps: dict[str, NDArray[np.float64]],
    mask_shape: tuple[int, int] = SMALL_SHAPE,
) -> None:
    kwargs: dict[str, Path | NDArray[np.float64] | None] = {"figures_dir": tmp_path, **maps}
    if figure is not figures_maps.plot_distance_maps:
        kwargs["figures_source_dir"] = None
    figure(tissue_mask=np.ones(mask_shape, dtype=np.uint8), pixel_size_um=0.5, pdf=True, **kwargs)


@pytest.mark.parametrize(("figure", "maps"), _DISTANCE_FIGURES)
def test_a_distance_figure_scales_by_the_bundle_pixel_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    figure: Callable[..., None],
    maps: dict[str, NDArray[np.float64]],
) -> None:
    saved = _capture(monkeypatch)
    _distance_figure(tmp_path, figure, maps)
    drawn = [im.get_array() for fig in saved.values() for ax in fig.axes for im in ax.images]
    # 10 mask pixels x MASK_DOWNSAMPLE (8) x 0.5 um
    assert drawn and all(image is not None and np.nanmax(image) == 40.0 for image in drawn)


@pytest.mark.parametrize(("figure", "maps"), _DISTANCE_FIGURES)
def test_a_distance_figure_with_a_mask_of_another_shape_raises(
    tmp_path: Path, figure: Callable[..., None], maps: dict[str, NDArray[np.float64]]
) -> None:
    with pytest.raises(ValueError, match=r"tissue mask has shape \(20, 30\)"):
        _distance_figure(tmp_path, figure, maps, mask_shape=(20, 30))
    assert list(tmp_path.iterdir()) == []


def test_the_mask_figure_shows_the_all_stain_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _capture(monkeypatch)
    mask = np.zeros(SMALL_SHAPE, dtype=np.int64)
    mask[5:15, 5:25] = 1
    figures_maps.plot_imageqc_masks(
        dense_intensity_regions=np.zeros(SMALL_SHAPE, dtype=np.int64),
        figures_dir=tmp_path,
        figures_source_dir=tmp_path,
        holes=np.zeros(SMALL_SHAPE, dtype=np.int64),
        multistain_whole_sample=mask,
        small0=_small0(),
        pdf=True,
    )
    assert {p.name for p in saved} == {"imageqc_masks.png", "imageqc_masks.pdf"}
    table = pd.read_csv(tmp_path / "imageqc_masks_WholeSample.csv", header=None)
    assert np.array_equal(table.to_numpy(), mask)


# All three maps


_MAPS: list[Callable[[Path], None]] = [
    lambda d: figures_maps.plot_grid_roi_focus_heatmap(
        _tiles(), _small0(), d, None, min_tissue_coverage=BLUR_GATE
    ),
    lambda d: figures_maps.plot_snr_roi_heatmap(_snr_tiles(), _small0(), d, None, SNR_THRESHOLDS),
    lambda d: figures_maps.plot_intensity_assessment(
        _intensity_tiles(), INTENSITY_STATS, _small0(), d, None, pdf=True
    ),
]


@pytest.mark.parametrize("plot", _MAPS, ids=["focus", "snr", "intensity"])
def test_no_figure_stays_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plot: Callable[[Path], None]
) -> None:
    _capture(monkeypatch)
    plt.close("all")
    plot(tmp_path)
    assert plt.get_fignums() == []


def test_the_bad_colour_maps_use_no_deprecated_matplotlib_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The figure calls no matplotlib API that raises PendingDeprecationWarning.
    _capture(monkeypatch)
    tiles = _tiles()
    tiles["is_blurred_gmm_2d"] = tiles["x1"] == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", PendingDeprecationWarning)
        figures_maps.plot_grid_roi_focus_heatmap(
            tiles, _small0(), tmp_path, None, min_tissue_coverage=BLUR_GATE
        )
        _distance_figure(
            tmp_path,
            figures_maps.plot_distance_map_edge,
            {"distance_map": np.full(SMALL_SHAPE, -10.0)},
        )
