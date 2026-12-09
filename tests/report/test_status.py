"""Tests for the verdict table cells."""

from __future__ import annotations

import pytest

from savier.report import Note, Table, Verdict
from savier.report.status import caveat, status_cell, status_table


class TestStatusCell:
    @pytest.mark.parametrize(
        ("status", "badge"),
        [
            ("PASS", "pass"),
            ("WARN", "warn"),
            ("FAIL", "fail"),
            ("N/A", "not_available"),
            ("NOT_COMPUTED", "not_computed"),
        ],
    )
    def test_verdict_labels_become_badges(self, status: str, badge: str) -> None:
        assert status_cell(status) == Verdict(badge)

    @pytest.mark.parametrize("text", ["—", "info", "", "pass"])
    def test_other_text_is_returned_unchanged(self, text: str) -> None:
        assert status_cell(text) == text


class TestCaveat:
    def test_warn_and_fail_wrap_the_label_in_a_note_of_that_kind(self) -> None:
        assert caveat("Focus", "WARN", "Why.") == Note("Focus", "Why.", "warn")
        assert caveat("Focus", "FAIL", "Why.") == Note("Focus", "Why.", "fail")

    @pytest.mark.parametrize("status", ["PASS", "N/A", "NOT_COMPUTED", "—"])
    def test_other_statuses_return_the_plain_label(self, status: str) -> None:
        assert caveat("Focus", status, "Why.") == "Focus"


class TestStatusTable:
    def test_status_columns_get_badges_and_other_cells_stay(self) -> None:
        table = status_table(
            ["Metric", "Status", "Density"],
            [["a", "PASS", "WARN"], ["b", "—", "N/A"]],
            status_columns=("Status", "Density"),
            summary_rows=[1],
        )
        assert table == Table(
            ("Metric", "Status", "Density"),
            (("a", Verdict("pass"), Verdict("warn")), ("b", "—", Verdict("not_available"))),
            summary_rows=(1,),
        )

    def test_verdict_text_outside_status_columns_is_kept(self) -> None:
        table = status_table(["Metric", "Status"], [["PASS", "FAIL"]])
        assert table.rows == (("PASS", Verdict("fail")),)
