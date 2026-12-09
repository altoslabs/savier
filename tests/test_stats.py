"""Tests for the shared statistical helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from savier.stats import (
    calculate_noise_bound,
    estimate_min_mols_per_cell,
    percent,
    ratio_percent,
)


def test_empty_input_returns_integer_zeros() -> None:
    lower, upper = calculate_noise_bound(pd.Series([], dtype=float))
    assert (lower, upper) == (0, 0)
    assert isinstance(lower, int) and isinstance(upper, int)


def test_bounds_bracket_the_data() -> None:
    counts = pd.Series([10, 12, 11, 13, 9, 10, 11, 12])
    lower, upper = calculate_noise_bound(counts)
    assert lower < counts.median() < upper


def test_bounds_are_positive_because_the_model_is_log_space() -> None:
    lower, _ = calculate_noise_bound(pd.Series([1, 1, 2, 1, 3]))
    assert lower > 0


def test_a_constant_series_collapses_the_interval() -> None:
    lower, upper = calculate_noise_bound(pd.Series([5, 5, 5, 5]))
    assert lower == pytest.approx(5.0)
    assert upper == pytest.approx(5.0)


def test_outliers_do_not_dominate_the_scale() -> None:
    clean = pd.Series([10] * 50 + [11] * 50)
    contaminated = pd.Series([10] * 50 + [11] * 50 + [100000] * 3)
    _, upper_clean = calculate_noise_bound(clean)
    _, upper_contaminated = calculate_noise_bound(contaminated)
    assert upper_contaminated < upper_clean * 10


def test_a_wider_quantile_widens_the_interval() -> None:
    counts = pd.Series([8, 9, 10, 11, 12, 13])
    _, upper_narrow = calculate_noise_bound(counts, quant=0.75)
    _, upper_wide = calculate_noise_bound(counts, quant=0.999)
    assert upper_wide > upper_narrow


def test_never_returns_below_the_floor() -> None:
    assert estimate_min_mols_per_cell([1, 1, 2, 2, 3], min_value=10) >= 10


def test_the_floor_is_configurable() -> None:
    assert estimate_min_mols_per_cell([1, 1, 2], min_value=42) == 42


def test_returns_an_int() -> None:
    assert isinstance(estimate_min_mols_per_cell([80, 100, 120, 140, 160]), int)


def test_a_perfectly_constant_distribution_raises() -> None:
    with pytest.raises(IndexError):
        estimate_min_mols_per_cell([100] * 100)


def test_threshold_sits_below_the_main_population() -> None:
    rng = np.random.default_rng(0)
    real_cells = rng.normal(loc=300, scale=40, size=2000).clip(min=1)
    debris = rng.normal(loc=5, scale=2, size=500).clip(min=1)
    counts = np.concatenate([real_cells, debris]).astype(int)

    threshold = estimate_min_mols_per_cell(counts.tolist())
    assert threshold < np.median(real_cells)


def test_accepts_a_numpy_array() -> None:
    assert estimate_min_mols_per_cell(np.array([50, 60, 70, 80])) >= 10


def test_is_deterministic() -> None:
    counts = [10, 20, 30, 40, 50, 60] * 20
    assert estimate_min_mols_per_cell(counts) == estimate_min_mols_per_cell(counts)


class TestPercent:
    def test_percent_multiplies_first(self) -> None:
        assert percent(1, 3) == 100.0 * 1 / 3

    def test_ratio_percent_divides_first(self) -> None:
        assert ratio_percent(1, 3) == 1 / 3 * 100.0

    def test_the_two_orders_differ_in_the_last_bit(self) -> None:
        assert percent(1, 3) != ratio_percent(1, 3)

    def test_both_take_numpy_scalars(self) -> None:
        count, total = np.int64(7), np.int64(9)
        assert percent(count, total) == 100.0 * count / total
        assert ratio_percent(count, total) == count / total * 100.0

    def test_both_take_pandas_columns(self) -> None:
        count, total = pd.Series([1, 2, 0]), pd.Series([3, 7, 5])
        pd.testing.assert_series_equal(percent(count, total), 100.0 * count / total)
        pd.testing.assert_series_equal(ratio_percent(count, total), count / total * 100.0)

    def test_a_zero_total_is_left_to_the_caller(self) -> None:
        with pytest.raises(ZeroDivisionError):
            percent(1, 0)
