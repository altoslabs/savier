"""Tests for the verdict labels and the worst-of rule."""

from __future__ import annotations

import pytest

from savier.verdicts import (
    FAIL,
    NOT_AVAILABLE,
    NOT_COMPUTED,
    PASS,
    WARN,
    at_least,
    at_most,
    within,
    worst,
)


class TestWorst:
    @pytest.mark.parametrize(
        ("verdicts", "expected"),
        [
            ([PASS, WARN], WARN),
            ([WARN, FAIL, PASS], FAIL),
            ([PASS, PASS], PASS),
            ([FAIL], FAIL),
        ],
    )
    def test_worst_ranks_pass_below_warn_below_fail(
        self, verdicts: list[str], expected: str
    ) -> None:
        assert worst(verdicts) == expected

    def test_worst_ignores_labels_that_are_not_verdicts(self) -> None:
        assert worst([NOT_AVAILABLE, PASS, NOT_COMPUTED, "—"]) == PASS

    def test_worst_of_no_verdict_is_not_available(self) -> None:
        assert worst([]) == NOT_AVAILABLE
        assert worst([NOT_COMPUTED, NOT_AVAILABLE]) == NOT_AVAILABLE

    def test_worst_accepts_a_generator(self) -> None:
        assert worst(v for v in (PASS, WARN)) == WARN


class TestThresholdRules:
    @pytest.mark.parametrize(
        ("value", "expected"), [(10.0, PASS), (9.99, WARN), (5.0, WARN), (4.99, FAIL)]
    )
    def test_a_met_minimum_gets_the_better_verdict(self, value: float, expected: str) -> None:
        assert at_least(value, 10.0, 5.0) == expected

    @pytest.mark.parametrize(
        ("value", "expected"), [(5.0, PASS), (5.01, WARN), (10.0, WARN), (10.01, FAIL)]
    )
    def test_a_met_maximum_gets_the_better_verdict(self, value: float, expected: str) -> None:
        assert at_most(value, 5.0, 10.0) == expected

    def test_without_a_warn_cut_the_rule_never_fails(self) -> None:
        assert (at_least(-1e9, 10.0), at_most(1e9, 10.0)) == (WARN, WARN)

    def test_the_same_cut_twice_has_no_warn_band(self) -> None:
        assert (at_most(0.15, 0.15, 0.15), at_most(0.16, 0.15, 0.15)) == (PASS, FAIL)

    @pytest.mark.parametrize(
        ("value", "expected"), [(0.1, PASS), (0.6, PASS), (0.09, WARN), (0.61, WARN)]
    )
    def test_band_includes_both_ends(self, value: float, expected: str) -> None:
        assert within(value, 0.1, 0.6) == expected

    def test_missing_value_is_not_available(self) -> None:
        assert {at_least(None, 1.0), at_most(None, 1.0), within(None, 0.0, 1.0)} == {NOT_AVAILABLE}
