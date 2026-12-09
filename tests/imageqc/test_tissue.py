"""Tests of savier.imageqc.tissue."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from skimage import measure

from savier.imageqc import tissue
from savier.imageqc.tissue import drop_objects_smaller_than


def _reference(labels: np.ndarray, min_size: int) -> np.ndarray:
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def _image_with_object_sizes(sizes: list[int]) -> np.ndarray:
    labels = np.zeros((len(sizes) * 2, max(sizes) + 1), dtype=np.int32)
    for i, size in enumerate(sizes):
        labels[2 * i, :size] = i + 1
    return labels


class TestDropObjectsSmallerThan:
    def test_object_of_exactly_min_size_is_kept(self) -> None:
        labels = _image_with_object_sizes([5])
        assert np.array_equal(drop_objects_smaller_than(labels, 5), labels)

    def test_object_one_pixel_below_min_size_is_dropped(self) -> None:
        labels = _image_with_object_sizes([4])
        assert not drop_objects_smaller_than(labels, 5).any()

    def test_mixed_sizes_keep_only_objects_at_or_above_min_size(self) -> None:
        labels = _image_with_object_sizes([3, 4, 5, 6])
        kept = np.unique(drop_objects_smaller_than(labels, 5))
        assert kept.tolist() == [0, 3, 4]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("min_size", [1, 2, 10, 50])
    def test_matches_reference_on_random_labels(self, seed: int, min_size: int) -> None:
        rng = np.random.default_rng(seed)
        labels = measure.label(rng.random((128, 128)) > 0.6)
        result = drop_objects_smaller_than(labels, min_size)
        assert np.array_equal(result, _reference(labels, min_size))

    def test_emits_no_deprecation_warning(self, recwarn: pytest.WarningsRecorder) -> None:
        drop_objects_smaller_than(_image_with_object_sizes([3, 6]), 5)
        deprecations = [
            w for w in recwarn if issubclass(w.category, FutureWarning | DeprecationWarning)
        ]
        assert deprecations == [], [str(w.message) for w in deprecations]


@pytest.fixture
def small_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Object-size floors that fit the 64 x 64 test channels."""
    monkeypatch.setattr(tissue, "MIN_SIZE_EDGE", 10)
    monkeypatch.setattr(tissue, "MIN_SIZE_HOLE", 5)
    monkeypatch.setattr(tissue, "MIN_SIZE_DENSE_INTENSITY_REGION", 5)


SHAPE = (64, 64)


class _FillSpy:
    """Capture what the artefact mask hands to fill_holes.

    generate_tissue_mask calls the filter more than once; the artefact block is the
    final caller.
    """

    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def __call__(self, x: NDArray[Any]) -> NDArray[Any]:
        arr = np.asarray(x)
        self.calls.append(arr.copy())
        return arr


@pytest.fixture
def fill_spy(monkeypatch: pytest.MonkeyPatch, small_sizes: None) -> _FillSpy:
    spy = _FillSpy()
    monkeypatch.setattr(tissue, "fill_holes", spy)
    return spy


RNG = np.random.default_rng(0)


def _channels(n_bright_channels: int) -> list[NDArray[np.float64]]:
    """Three noisy channels; a 10x10 patch is bright in the first N of them."""
    chans: list[NDArray[np.float64]] = []
    for i in range(3):
        f = RNG.normal(100.0, 30.0, size=SHAPE).clip(0)
        if i < n_bright_channels:
            f[20:30, 20:30] = 50_000.0
        chans.append(f)
    return chans


def _artefact_arg(spy: _FillSpy) -> np.ndarray:
    assert spy.calls, "fill_holes was never called"
    return spy.calls[-1]


@pytest.mark.parametrize("n_bright", [1, 2, 3])
def test_multi_channel_bright_pixels_reach_the_fill_filter(
    fill_spy: _FillSpy, n_bright: int
) -> None:
    c0, c1, c2 = _channels(n_bright)
    tissue.generate_tissue_mask(c0, c1, c2)

    arg = _artefact_arg(fill_spy)
    assert arg.dtype == bool, (
        f"the fill filter received {arg.dtype}, not bool. A binary filter treats "
        "only one value as foreground, so an integer channel count silently drops "
        "the multi-channel-bright pixels."
    )
    assert arg[20:30, 20:30].all(), (
        f"a patch bright in {n_bright} of 3 channels is not foreground in the artefact mask"
    )


def test_the_reduction_is_any_channel_not_a_count(fill_spy: _FillSpy) -> None:
    c0, c1, c2 = (RNG.normal(100.0, 30.0, size=SHAPE).clip(0) for _ in range(3))
    # patch A: bright in all three
    c0[10:16, 10:16] = c1[10:16, 10:16] = c2[10:16, 10:16] = 50_000.0
    # patch B: bright in DAPI only
    c0[40:46, 40:46] = 50_000.0

    tissue.generate_tissue_mask(c0, c1, c2)
    arg = _artefact_arg(fill_spy)

    assert arg[10:16, 10:16].all(), "3-channel-bright patch dropped"
    assert arg[40:46, 40:46].all(), "1-channel-bright patch dropped"
    assert set(np.unique(arg)) <= {False, True}


def test_dapi_only_bundle_still_works(fill_spy: _FillSpy) -> None:
    c0 = RNG.normal(100.0, 30.0, size=SHAPE).clip(0)
    c0[20:30, 20:30] = 50_000.0

    tissue.generate_tissue_mask(c0, None, None)
    arg = _artefact_arg(fill_spy)

    assert arg.dtype == bool
    assert arg[20:30, 20:30].all()


def test_uniform_field_yields_no_artefact_foreground(fill_spy: _FillSpy) -> None:
    c0 = np.full(SHAPE, 100.0)
    tissue.generate_tissue_mask(c0, None, None)
    arg = _artefact_arg(fill_spy)
    assert arg.dtype == bool
    assert arg.all() or not arg.any(), "flat field produced a patchy artefact mask"


def test_signed_distance_map_is_the_signed_pixel_distance_to_the_edge() -> None:
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:6, 1:6] = True
    distance = tissue.signed_distance_map(mask)
    assert distance.dtype == np.float32
    # the region's own edge pixels are 0; the distance grows inward and is
    # negative outside (Euclidean, so a corner outside is -sqrt(2))
    np.testing.assert_array_equal(distance[3], [-1, 0, 1, 2, 1, 0, -1])
    assert distance[0, 0] == np.float32(-np.sqrt(2))


def test_fill_holes_fills_only_enclosed_background() -> None:
    mask = np.zeros((7, 9), dtype=bool)
    mask[1:6, 1:6] = True
    mask[3, 3] = False  # enclosed hole
    mask[3, 7] = True  # separate pixel, no hole
    filled = tissue.fill_holes(mask)
    assert filled.dtype == np.int64
    assert filled[3, 3] == 1
    assert filled.sum() == mask.sum() + 1


@pytest.mark.parametrize("shape", [(43, 37), (44, 38), (45,), (44, 36, 1)])
def test_per_tile_coverage_raises_for_a_mask_of_the_wrong_shape(shape: tuple[int, ...]) -> None:
    # 355 x 290 down-sampled by 8 is 44 or 45 rows and 36 or 37 columns.
    edges = np.array([0])
    with pytest.raises(ValueError, match=r"tissue mask has shape .*355 x 290"):
        tissue.per_tile_coverage(
            np.ones(shape, dtype=np.uint8),
            edges,
            edges + 8,
            edges,
            edges + 8,
            8,
            image_shape=(355, 290),
        )


@pytest.mark.parametrize("shape", [(44, 36), (45, 37), (44, 37)])
def test_per_tile_coverage_accepts_a_floor_or_ceil_mask(shape: tuple[int, int]) -> None:
    edges = np.array([0])
    coverage = tissue.per_tile_coverage(
        np.ones(shape, dtype=np.uint8),
        edges,
        edges + 8,
        edges,
        edges + 8,
        8,
        image_shape=(355, 290),
    )
    assert coverage.tolist() == [1.0]
