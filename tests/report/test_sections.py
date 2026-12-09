"""Tests of savier.report.sections."""

from __future__ import annotations

from savier.report import Callout, Text
from savier.report.sections import explanation_callout, interpretation_callout, section_link


def test_section_link_labels_the_anchor_as_a_section_number() -> None:
    assert section_link("sec-2-1") == Text("[Section 2.1](#sec-2-1)")


def test_explanation_is_a_collapsed_note_with_the_given_title() -> None:
    assert explanation_callout("Metric explanation", "Body.") == Callout(
        "note", "Body.", title="Metric explanation", collapsed=True
    )


def test_interpretation_is_a_collapsed_tip_with_the_given_title() -> None:
    assert interpretation_callout("Interpretation help", "Body.") == Callout(
        "tip", "Body.", title="Interpretation help", collapsed=True
    )
