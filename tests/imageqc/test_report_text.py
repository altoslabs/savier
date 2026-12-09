"""Tests of savier.imageqc.report_text, the prose of the image QC report."""

from __future__ import annotations

import re
from typing import Any

import pytest

from savier.imageqc import grading, report_text
from savier.thresholds import read_imageqc_thresholds

PROSE = {
    name: value
    for name, value in vars(report_text).items()
    if name.isupper() and isinstance(value, str)
}

#: Words that describe a pipeline or an old version.
STALE = re.compile(r"\bpipeline\b|older version|reprocess", re.IGNORECASE)


def test_the_module_holds_the_report_prose() -> None:
    assert len(PROSE) > 50


@pytest.mark.parametrize("name", sorted(PROSE))
def test_every_text_is_non_empty(name: str) -> None:
    assert PROSE[name].strip()


@pytest.mark.parametrize("name", sorted(PROSE))
def test_no_text_names_a_pipeline_or_an_old_version(name: str) -> None:
    assert not STALE.search(PROSE[name]), PROSE[name]


class TestAtAGlanceExplanation:
    """S1_EXPLAIN names the rows each category of the at-a-glance table takes."""

    def test_it_does_not_claim_every_sub_verdict_counts(self) -> None:
        assert "worst sub-verdict" not in report_text.S1_EXPLAIN

    @pytest.mark.parametrize("category", ["morphology", "cell_quality"])
    def test_it_names_every_row_a_category_takes(
        self, image_outputs: dict[str, Any], category: str
    ) -> None:
        graded = grading.grade(
            image_outputs["roi"],
            image_outputs["intensity"],
            image_outputs["cells"],
            image_outputs["snr"],
            read_imageqc_thresholds().config,
        )
        labels = [c["label"] for c in graded["categories"][category]["components"]]
        text = report_text.S1_EXPLAIN.lower()
        assert labels, f"the fixture grades no {category} row"
        assert [label for label in labels if label.lower() not in text] == []

    @pytest.mark.parametrize(
        "context",
        ["GMM component separation are context", "low-intensity rows are context"],
    )
    def test_it_names_the_rows_that_are_context(self, context: str) -> None:
        assert context in report_text.S1_EXPLAIN

    def test_the_status_logic_refers_to_the_named_rows(self) -> None:
        assert "across its underlying components" not in report_text.S1_HELP


def test_no_text_states_a_fixed_tissue_coverage() -> None:
    assert [name for name, text in PROSE.items() if "20%" in text] == []


class TestRuleTexts:
    """The texts state the rules that the code applies."""

    @pytest.mark.parametrize(
        ("name", "wrong"),
        [
            ("S4_INTRO", "no FAIL tier"),  # low nuclear texture can FAIL
            ("MASKS_NOT_GENERATED", "lowering the tile intensity floor"),
            ("NO_MASK_FOCUS", "lowering the tile intensity floor"),
            ("S3_2_EXPLAIN", "across all tiles"),
            ("S3_2_DISTRIBUTION", "tissue-overlapping tiles"),
            ("S2_EXPLAIN", "below the tile DAPI-intensity floor"),
            ("USABLE_TISSUE_CAVEAT", "below the intensity floor"),
            ("USABLE_TISSUE_FAILED_NOTE", "below the intensity floor"),
            ("S2_EXPLAIN", "(out-of-focus or below intensity floor)"),
            ("LAPLACIAN_NO_MASK", "section 4"),
            ("QUARTILE_SKIPPED_NO_MASK", "section 4"),
            ("LAPLACIAN_MISSING", "column"),
            ("OVERALL_BLURRINESS_CAVEAT", "at or above"),
            ("ANALYSIS_FAILED", "very dim image"),
            ("S4_2_EXPLAIN", "0.35"),  # an example that only fits the default cuts
        ],
    )
    def test_the_text_does_not_state_the_wrong_rule(self, name: str, wrong: str) -> None:
        assert wrong not in PROSE[name]

    @pytest.mark.parametrize("name", ["INTENSITY_UNIFORM", "INTENSITY_PER_CHANNEL"])
    def test_intensity_texts_name_the_mean_trigger(self, name: str) -> None:
        assert "mean tile intensity of a channel is below its floor" in PROSE[name]

    @pytest.mark.parametrize("name", ["LAPLACIAN_NO_MASK", "QUARTILE_SKIPPED_NO_MASK"])
    def test_mask_notes_link_the_masks_section(self, name: str) -> None:
        assert "[Section 2.3](#sec-2-3)" in PROSE[name]

    @pytest.mark.parametrize("name", ["S4_2_EXPLAIN", "CELL_BLUR_NOTE"])
    def test_coverage_cuts_are_fields(self, name: str) -> None:
        assert ("≥ 0.2" in PROSE[name], "{min_coverage_fraction}" in PROSE[name]) == (False, True)
