"""Tests for the image QC grading rules."""

from __future__ import annotations

import copy
import importlib
import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from savier.imageqc.grading import (
    grade,
    load_outputs,
    low_texture_verdict,
    slide_snr,
    write_failure_status,
    write_grading,
)
from savier.thresholds import (
    IMAGEQC_THRESHOLDS_RESOURCE,
    read_imageqc_thresholds,
)
from savier.verdicts import FAIL, NOT_AVAILABLE, NOT_COMPUTED, PASS, WARN

T = read_imageqc_thresholds().config
DAPI = T["channels"]["DAPI"]
EPS = 1e-6


def _grade(o: dict[str, Any], thresholds: dict[str, Any] = T) -> dict[str, Any]:
    return grade(o["roi"], o["intensity"], o["cells"], o["snr"], thresholds)


def _metric(o: dict[str, Any], name: str) -> str:
    return _grade(o)["metrics"][name]["verdict"]


def _category(o: dict[str, Any], name: str) -> dict[str, Any]:
    return _grade(o)["categories"][name]


class TestPassingSample:
    def test_every_category_passes(self, image_outputs: dict[str, Any]) -> None:
        verdicts = {k: v["verdict"] for k, v in _grade(image_outputs)["categories"].items()}
        assert verdicts == {
            "morphology": PASS,
            "focus": PASS,
            "stain_intensity": PASS,
            "signal_to_noise": PASS,
            "cell_quality": PASS,
        }


class TestMorphologyRows:
    @pytest.mark.parametrize(
        ("key", "metric", "cut", "offset", "expected"),
        [
            ("edge_zone_frac", "edge_zone", T["morphology"]["edge_zone_warn"], 0.0, PASS),
            ("edge_zone_frac", "edge_zone", T["morphology"]["edge_zone_warn"], EPS, WARN),
            ("hole_area_frac", "hole_area", T["morphology"]["hole_area_warn"], 0.0, PASS),
            ("hole_area_frac", "hole_area", T["morphology"]["hole_area_warn"], EPS, WARN),
            (
                "usable_tissue_frac",
                "usable_tissue",
                T["slide_level"]["usable_tissue_warn"],
                0.0,
                PASS,
            ),
            (
                "usable_tissue_frac",
                "usable_tissue",
                T["slide_level"]["usable_tissue_warn"],
                -EPS,
                WARN,
            ),
            (
                "cluster_zone_bad_fraction",
                "cluster_zone",
                T["slide_level"]["cluster_zone_fail"],
                0.0,
                PASS,
            ),
            (
                "cluster_zone_bad_fraction",
                "cluster_zone",
                T["slide_level"]["cluster_zone_fail"],
                EPS,
                FAIL,
            ),
        ],
    )
    def test_section_rows_at_their_cuts(
        self,
        image_outputs: dict[str, Any],
        key: str,
        metric: str,
        cut: float,
        offset: float,
        expected: str,
    ) -> None:
        image_outputs["roi"]["morphology"][key] = cut + offset
        assert _metric(image_outputs, metric) == expected

    @pytest.mark.parametrize(("offset", "expected"), [(0.0, PASS), (-EPS, WARN)])
    def test_tissue_coverage_row_is_inclusive(
        self, image_outputs: dict[str, Any], offset: float, expected: str
    ) -> None:
        image_outputs["roi"]["tissue_coverage"]["mean"] = (
            T["morphology"]["tissue_coverage_warn"] + offset
        )
        assert _metric(image_outputs, "tissue_coverage") == expected

    def test_missing_value_is_not_available(self, image_outputs: dict[str, Any]) -> None:
        del image_outputs["roi"]["morphology"]["edge_zone_frac"]
        assert _metric(image_outputs, "edge_zone") == NOT_AVAILABLE


class TestMorphologyCategory:
    @pytest.mark.parametrize(
        ("key", "cut", "offset", "expected"),
        [
            ("edge_zone_frac", T["morphology"]["edge_zone_warn"], 0.0, PASS),
            ("edge_zone_frac", T["morphology"]["edge_zone_warn"], EPS, WARN),
            ("hole_area_frac", T["morphology"]["hole_area_warn"], 0.0, PASS),
            ("hole_area_frac", T["morphology"]["hole_area_warn"], EPS, WARN),
            ("usable_tissue_frac", T["slide_level"]["usable_tissue_warn"], 0.0, PASS),
            ("usable_tissue_frac", T["slide_level"]["usable_tissue_warn"], -EPS, WARN),
            ("cluster_zone_bad_fraction", T["slide_level"]["cluster_zone_fail"], 0.0, PASS),
            ("cluster_zone_bad_fraction", T["slide_level"]["cluster_zone_fail"], EPS, FAIL),
        ],
    )
    def test_category_is_strict_at_each_cut(
        self, image_outputs: dict[str, Any], key: str, cut: float, offset: float, expected: str
    ) -> None:
        image_outputs["roi"]["morphology"][key] = cut + offset
        assert _category(image_outputs, "morphology")["verdict"] == expected

    def test_low_coverage_warns_the_category(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["tissue_coverage"]["mean"] = (
            T["morphology"]["tissue_coverage_warn"] - EPS
        )
        category = _category(image_outputs, "morphology")
        assert category["verdict"] == WARN
        assert [c["label"] for c in category["components"] if c["verdict"] == WARN] == [
            "tissue coverage"
        ]

    def test_mask_status_is_evaluates(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["tissue_mask_qc"]["status"] = FAIL
        graded = _grade(image_outputs)["mask"]
        assert (graded["status"], graded["ok"]) == (FAIL, False)

    def test_an_unknown_mask_status_raises(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["tissue_mask_qc"]["status"] = "WARN"
        with pytest.raises(ValueError, match="WARN"):
            _grade(image_outputs)

    def test_failed_tissue_mask_fails_morphology_and_stain_intensity(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["roi"]["tissue_mask_qc"] |= {
            "rois_in_tissue": 0,
            "tissue_mask_generated": False,
            "status": FAIL,
        }
        graded = _grade(image_outputs)
        assert graded["mask"] == graded["mask"] | {"ok": False, "status": FAIL}
        assert graded["categories"]["morphology"]["verdict"] == FAIL
        assert graded["categories"]["stain_intensity"]["verdict"] == FAIL
        assert graded["categories"]["focus"] == graded["categories"]["focus"] | {
            "mask_ok": False,
            "verdict": NOT_AVAILABLE,
        }


class TestFocusCategory:
    def _blur(self, o: dict[str, Any], pct: float) -> None:
        o["roi"]["blur_gmm_2d"]["pct_blurred_gmm_tissue_filtered"] = pct

    @pytest.mark.parametrize(
        ("blurred", "expected"),
        [
            (100 * DAPI["focus_warn"], PASS),
            (100 * DAPI["focus_warn"] + EPS, WARN),
            (100 * DAPI["focus_fail"], WARN),
            (100 * DAPI["focus_fail"] + EPS, FAIL),
        ],
    )
    def test_category_is_the_tiles_in_focus_rule(
        self, image_outputs: dict[str, Any], blurred: float, expected: str
    ) -> None:
        self._blur(image_outputs, blurred)
        graded = _grade(image_outputs)
        assert graded["categories"]["focus"]["verdict"] == expected
        assert graded["metrics"]["tiles_in_focus"]["verdict"] == expected

    def test_tissue_filtered_rate_falls_back_to_all_tiles(
        self, image_outputs: dict[str, Any]
    ) -> None:
        del image_outputs["roi"]["blur_gmm_2d"]["pct_blurred_gmm_tissue_filtered"]
        assert _category(image_outputs, "focus")["in_focus"] == 80.0

    def test_gmm_1d_is_used_without_the_2d_summary(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["blur_gmm_1d"] = image_outputs["roi"].pop("blur_gmm_2d") | {
            "pct_blurred_gmm_tissue_filtered": 70.0
        }
        assert _category(image_outputs, "focus")["verdict"] == FAIL

    def test_low_separation_does_not_change_the_verdict(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["component_separation"] = 0.1
        self._blur(image_outputs, 99.0)
        assert _category(image_outputs, "focus")["verdict"] == FAIL


class TestFocusRows:
    @pytest.mark.parametrize(
        ("in_focus", "expected"),
        [
            (100 * (1 - DAPI["focus_warn"]), PASS),
            (100 * (1 - DAPI["focus_warn"]) - 0.01, WARN),
            (100 * (1 - DAPI["focus_fail"]), WARN),
            (100 * (1 - DAPI["focus_fail"]) - 0.01, FAIL),
        ],
    )
    def test_tiles_in_focus_is_strict(
        self, image_outputs: dict[str, Any], in_focus: float, expected: str
    ) -> None:
        image_outputs["roi"]["blur_gmm_2d"]["pct_blurred_gmm_tissue_filtered"] = 100 - in_focus
        assert _metric(image_outputs, "tiles_in_focus") == expected

    def test_no_tissue_tiles_is_not_computed_not_all_in_focus(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["roi"]["blur_gmm_2d"]["pct_blurred_gmm_tissue_filtered"] = None
        graded = _grade(image_outputs)
        tiles = graded["metrics"]["tiles_in_focus"]
        assert (tiles["value"], tiles["verdict"]) == (None, NOT_COMPUTED)
        assert tiles["denominator"] == "no tissue tiles"
        assert graded["categories"]["focus"]["verdict"] == NOT_COMPUTED

    def test_tiles_in_focus_without_a_mask_is_not_available(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["roi"]["tissue_mask_qc"] |= {"tissue_mask_generated": False, "status": FAIL}
        graded = _grade(image_outputs)["metrics"]["tiles_in_focus"]
        assert (graded["verdict"], graded["denominator"]) == (NOT_AVAILABLE, "no tissue mask")

    @pytest.mark.parametrize(("offset", "expected"), [(0.0, PASS), (-EPS, WARN)])
    def test_focus_median(
        self, image_outputs: dict[str, Any], offset: float, expected: str
    ) -> None:
        image_outputs["roi"]["focus_score"]["tissue_median"] = (
            T["focus"]["focus_median_warn"] + offset
        )
        assert _metric(image_outputs, "focus_median") == expected

    def test_focus_median_without_the_tissue_median_raises(
        self, image_outputs: dict[str, Any]
    ) -> None:
        del image_outputs["roi"]["focus_score"]["tissue_median"]
        with pytest.raises(KeyError, match="tissue_median"):
            _metric(image_outputs, "focus_median")

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (DAPI["lap_focus_corr_warn"], PASS),
            (DAPI["lap_focus_corr_warn"] - EPS, WARN),
            (DAPI["lap_focus_corr_fail"], WARN),
            (DAPI["lap_focus_corr_fail"] - EPS, FAIL),
        ],
    )
    def test_lap_correlation(
        self, image_outputs: dict[str, Any], value: float, expected: str
    ) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["focus_lap_spearman_corr"] = value
        assert _metric(image_outputs, "lap_corr") == expected

    def test_uniform_slide_skips_the_lap_correlation(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["focus_lap_corr_status"] = "uniform"
        image_outputs["roi"]["laplacian_sharpness"]["focus_lap_spearman_corr"] = 0.0
        assert _metric(image_outputs, "lap_corr") == NOT_AVAILABLE

    def test_boundary_counts_are_the_measured_ones(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["n_boundary_excluded"] = 7
        graded = _grade(image_outputs)["metrics"]["boundary_excluded"]
        assert graded == {"value": 7, "used": 480}

    def test_unmeasured_boundary_counts_are_null(self, image_outputs: dict[str, Any]) -> None:
        del image_outputs["roi"]["laplacian_sharpness"]
        graded = _grade(image_outputs)["metrics"]["boundary_excluded"]
        assert graded == {"value": None, "used": None}

    def test_boundary_counts_without_a_mask_are_null(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["tissue_mask_qc"] |= {"tissue_mask_generated": False, "status": FAIL}
        graded = _grade(image_outputs)["metrics"]["boundary_excluded"]
        assert graded == {"value": None, "used": None}

    @pytest.mark.parametrize(
        ("value", "verdict", "callout"),
        [
            (T["focus"]["gmm_2d_laplacian_component_separation_warn"], PASS, None),
            (T["focus"]["gmm_2d_laplacian_component_separation_warn"] - EPS, WARN, WARN),
            (T["focus"]["gmm_2d_laplacian_component_separation_fail"], WARN, WARN),
            (T["focus"]["gmm_2d_laplacian_component_separation_fail"] - EPS, FAIL, FAIL),
        ],
    )
    def test_separation_row_and_callout(
        self, image_outputs: dict[str, Any], value: float, verdict: str, callout: str | None
    ) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["component_separation"] = value
        graded = _grade(image_outputs)["metrics"]["separation"]
        assert (graded["verdict"], graded["callout"]) == (verdict, callout)

    @pytest.mark.parametrize(("offset", "label"), [(0.0, "INSPECT"), (EPS, "REVIEW")])
    def test_slide_focus_label(
        self, image_outputs: dict[str, Any], offset: float, label: str
    ) -> None:
        image_outputs["cells"]["pct_low_nuclear_texture"] = (
            100 * T["focus"]["low_texture_cell_warn"] + offset
        )
        assert _grade(image_outputs)["metrics"]["slide_focus"]["label"] == label


class TestIntensity:
    """Grading shows the intensity verdicts evaluate wrote; it does not grade intensity again."""

    def test_floor_is_the_one_evaluate_measured_with(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["intensity"]["dapi"]["critical_threshold"] = 600.0
        assert _grade(image_outputs)["intensity"]["dapi"]["floor"] == 600.0

    @pytest.mark.parametrize(
        ("raw", "verdict"), [("pass", PASS), ("warn", WARN), ("not_available", NOT_AVAILABLE)]
    )
    def test_channel_verdict_is_evaluates(
        self, image_outputs: dict[str, Any], raw: str, verdict: str
    ) -> None:
        image_outputs["intensity"]["boundary"]["quality_status"] = raw
        graded = _grade(image_outputs)["intensity"]["boundary"]
        assert (graded["raw"], graded["verdict"]) == (raw, verdict)

    def test_category_is_evaluates_overall_quality(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["intensity"]["overall_quality"] = "warn"
        assert _category(image_outputs, "stain_intensity")["verdict"] == WARN

    def test_not_available_overall_is_not_available(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["intensity"]["overall_quality"] = "not_available"
        assert _category(image_outputs, "stain_intensity")["verdict"] == NOT_AVAILABLE

    def test_an_unknown_label_raises(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["intensity"]["dapi"]["quality_status"] = "fail"
        with pytest.raises(KeyError, match="fail"):
            _grade(image_outputs)


class TestSnr:
    """Grading shows the SNR verdicts evaluate wrote; it does not grade SNR again."""

    def test_part_verdict_is_evaluates(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["snr"]["components"]["SNR_image_otsu"]["verdict"] = WARN
        assert _grade(image_outputs)["snr"]["components"]["SNR_image_otsu"]["verdict"] == WARN

    def test_category_is_evaluates_rollup(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["snr"]["verdict"]["overall_snr_verdict"] = FAIL
        graded = _grade(image_outputs)
        assert (graded["snr"]["overall"], graded["categories"]["signal_to_noise"]["verdict"]) == (
            FAIL,
            FAIL,
        )

    def test_part_without_a_verdict_is_not_computed(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["snr"]["components"]["SNR_roi_tx"] = {
            "status": "skipped",
            "reason": "no transcripts file",
        }
        graded = _grade(image_outputs)["snr"]["components"]["SNR_roi_tx"]
        assert graded == {"verdict": NOT_COMPUTED, "reason": "no transcripts file"}

    def test_a_summary_without_the_rollup_raises(self, image_outputs: dict[str, Any]) -> None:
        del image_outputs["snr"]["verdict"]
        with pytest.raises(KeyError, match="verdict"):
            _grade(image_outputs)

    def test_no_snr_is_not_computed(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["snr"] = None
        graded = _grade(image_outputs)
        assert graded["snr"]["overall"] == NOT_COMPUTED
        assert graded["categories"]["signal_to_noise"]["verdict"] == NOT_COMPUTED


class TestCells:
    LEVEL = T["cell_level"]

    @pytest.mark.parametrize(
        ("metric", "key", "warn_key"),
        [
            (
                "low_intensity_DAPI",
                "pct_cells_below_intensity_DAPI",
                "pct_cells_below_intensity_warn",
            ),
            (
                "low_intensity_IntRNA",
                "pct_cells_below_intensity_IntRNA",
                "pct_cells_below_intensity_warn",
            ),
            ("blurry", "pct_blurred_gmm_2d_roi", "pct_blurred_gmm_2d_roi_warn"),
        ],
    )
    @pytest.mark.parametrize(("offset", "expected"), [(0.0, PASS), (EPS, WARN)])
    def test_advisory_rows_pass_at_their_cut(
        self,
        image_outputs: dict[str, Any],
        metric: str,
        key: str,
        warn_key: str,
        offset: float,
        expected: str,
    ) -> None:
        image_outputs["cells"][key] = self.LEVEL[warn_key] + offset
        assert _metric(image_outputs, metric) == expected

    @pytest.mark.parametrize(
        ("pct", "expected"),
        [
            (100 * T["focus"]["low_texture_cell_warn"], PASS),
            (100 * T["focus"]["low_texture_cell_warn"] + EPS, WARN),
            (100 * T["focus"]["low_texture_cell_fail"], WARN),
            (100 * T["focus"]["low_texture_cell_fail"] + EPS, FAIL),
        ],
    )
    def test_low_texture_has_one_rule_in_the_row_and_the_category(
        self, image_outputs: dict[str, Any], pct: float, expected: str
    ) -> None:
        image_outputs["cells"]["pct_low_nuclear_texture"] = pct
        graded = _grade(image_outputs)
        assert low_texture_verdict(pct, T) == expected
        assert graded["metrics"]["low_nuclear_texture"]["verdict"] == expected
        component = graded["categories"]["cell_quality"]["components"][0]
        assert (component["label"], component["verdict"]) == ("low nuclear texture", expected)

    @pytest.mark.parametrize(("n_dense", "expected"), [(300, PASS), (301, WARN)])
    def test_optically_dense_share_comes_from_the_count(
        self, image_outputs: dict[str, Any], n_dense: int, expected: str
    ) -> None:
        image_outputs["cells"]["cells_with_artifacts"] = n_dense
        graded = _grade(image_outputs)["metrics"]["optically_dense"]
        assert (graded["value"], graded["verdict"]) == (n_dense / 10, expected)

    def test_dense_regions_warn_the_category_as_they_warn_the_row(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["cells"]["cells_with_artifacts"] = 900
        graded = _grade(image_outputs)
        component = graded["categories"]["cell_quality"]["components"][-1]
        assert component == {
            "label": "cells in optically dense regions",
            "value": 90.0,
            "verdict": WARN,
        }
        assert graded["metrics"]["optically_dense"]["verdict"] == WARN
        assert graded["categories"]["cell_quality"]["verdict"] == WARN

    def test_category_ignores_the_per_channel_intensity(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["cells"]["pct_cells_below_intensity_DAPI"] = 90.0
        assert _category(image_outputs, "cell_quality")["verdict"] == PASS

    def test_blur_outlier_warns_rows_and_category(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["cells"]["cluster_blur_outliers"] = {
            "1": {"n_cells": 600, "pct_blurred": 40.0},
            "2": {"n_cells": 400, "pct_blurred": 60.0},
        }
        graded = _grade(image_outputs)
        assert graded["metrics"]["blur_outlier"]["worst"]["cluster"] == "2"
        assert graded["categories"]["cell_quality"]["verdict"] == WARN

    def test_texture_outlier_warns_only_its_row(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["cells"]["cluster_ccfs_outliers"] = {
            "1": {"n_cells": 600, "pct_low_texture": 50.0}
        }
        graded = _grade(image_outputs)
        assert graded["metrics"]["ccfs_outlier"]["verdict"] == WARN
        assert graded["categories"]["cell_quality"]["verdict"] == PASS

    def test_texture_outlier_row_needs_cluster_stats(self, image_outputs: dict[str, Any]) -> None:
        del image_outputs["cells"]["cluster_ccfs"]
        assert _metric(image_outputs, "ccfs_outlier") == NOT_AVAILABLE

    @pytest.mark.parametrize(("offset", "expected"), [(0.0, PASS), (EPS, WARN)])
    def test_blurry_cells_have_one_grade_in_the_row_and_the_category(
        self, image_outputs: dict[str, Any], offset: float, expected: str
    ) -> None:
        image_outputs["cells"]["pct_blurred_gmm_2d_roi"] = (
            self.LEVEL["pct_blurred_gmm_2d_roi_warn"] + offset
        )
        graded = _grade(image_outputs)
        component = graded["categories"]["cell_quality"]["components"][1]
        assert graded["metrics"]["blurry"]["verdict"] == expected
        assert (component["label"], component["verdict"]) == ("blurry cells (GMM)", expected)

    def test_without_cells_the_slide_focus_label_is_inspect(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["cells"] = None
        slide = _grade(image_outputs)["metrics"]["slide_focus"]
        assert (slide["low_texture_pct"], slide["label"]) == (None, "INSPECT")

    def test_no_cell_segmentation(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["cells"] = None
        graded = _grade(image_outputs)
        assert graded["categories"]["cell_quality"]["verdict"] == NOT_AVAILABLE
        assert "blurry" not in graded["metrics"]


class TestSchema:
    def test_cuts_come_from_the_threshold_mapping(self, image_outputs: dict[str, Any]) -> None:
        cuts = copy.deepcopy(T)
        cuts["morphology"]["edge_zone_warn"] = 0.05
        assert _grade(image_outputs, cuts)["metrics"]["edge_zone"]["verdict"] == WARN

    def test_failed_analysis_grades_empty_outputs(self, tmp_path: Path) -> None:
        write_failure_status(tmp_path, read_imageqc_thresholds(), "s1", 1)
        graded = load_outputs(tmp_path).grading
        assert graded is not None
        assert {k: v["verdict"] for k, v in graded["categories"].items()} == {
            "morphology": NOT_AVAILABLE,
            "focus": NOT_AVAILABLE,
            "stain_intensity": FAIL,
            "signal_to_noise": NOT_COMPUTED,
            "cell_quality": NOT_AVAILABLE,
        }


class TestRunOutputsAreComplete:
    """A finished run's files always hold these blocks; a file without one is broken."""

    @pytest.mark.parametrize(
        "block",
        ["focus_score", "tissue_coverage", "tissue_mask_qc", "intensity_quality", "morphology"],
    )
    def test_a_run_without_a_required_block_raises(
        self, image_outputs: dict[str, Any], block: str
    ) -> None:
        del image_outputs["roi"][block]
        with pytest.raises(KeyError, match=block):
            _grade(image_outputs)

    @pytest.mark.parametrize("key", ["dapi", "boundary", "intrna", "overall_quality"])
    def test_intensity_quality_without_a_required_key_raises(
        self, image_outputs: dict[str, Any], key: str
    ) -> None:
        del image_outputs["intensity"][key]
        with pytest.raises(KeyError, match=f"intensity_quality.{key}"):
            _grade(image_outputs)

    def test_a_run_without_the_laplacian_sharpness_block_grades(
        self, image_outputs: dict[str, Any]
    ) -> None:
        del image_outputs["roi"]["laplacian_sharpness"]
        assert _grade(image_outputs)["metrics"]["slide_focus"]

    def test_a_run_without_a_blur_block_raises(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"].pop("blur_gmm_1d", None)
        del image_outputs["roi"]["blur_gmm_2d"]
        with pytest.raises(KeyError, match="blur_gmm_2d"):
            _grade(image_outputs)

    @pytest.mark.parametrize(
        "key",
        [
            "total_cells",
            "cells_low_nuclear_texture",
            "pct_low_nuclear_texture",
            "cells_with_artifacts",
        ],
    )
    def test_cell_metrics_without_a_required_key_raise(
        self, image_outputs: dict[str, Any], key: str
    ) -> None:
        del image_outputs["cells"][key]
        with pytest.raises(KeyError, match=key):
            _grade(image_outputs)


class TestOutputs:
    @pytest.fixture
    def outdir(self, tmp_path: Path, image_outputs: dict[str, Any]) -> Path:
        (tmp_path / "roi_qc_metrics.json").write_text(
            json.dumps(image_outputs["roi"], indent=2, default=str)
        )
        (tmp_path / "intensity_assessment.json").write_text(json.dumps(image_outputs["intensity"]))
        (tmp_path / "image_qc_metrics.json").write_text(json.dumps(image_outputs["cells"]))
        return tmp_path

    def test_write_grading_adds_only_the_grading_block(self, outdir: Path) -> None:
        before = (outdir / "roi_qc_metrics.json").read_text()
        write_grading(outdir, read_imageqc_thresholds(), "s1", cells=True)
        after = (outdir / "roi_qc_metrics.json").read_text()
        roi = json.loads(after)
        grading = roi.pop("grading")
        assert json.dumps(roi, indent=2, default=str) == before
        assert grading["thresholds"]["source"] == "packaged"
        assert grading["categories"]["morphology"]["verdict"] == PASS
        assert json.loads((outdir / "image_qc_status.json").read_text()) == {
            "status": "ok",
            "sample_id": "s1",
        }

    def test_write_grading_records_a_given_threshold_file(
        self, outdir: Path, tmp_path: Path
    ) -> None:
        source = files("savier") / "data" / IMAGEQC_THRESHOLDS_RESOURCE
        custom = tmp_path / "custom.yaml"
        custom.write_text(
            source.read_text().replace("edge_zone_warn: 0.40", "edge_zone_warn: 0.05")
        )
        write_grading(outdir, read_imageqc_thresholds(custom), "s1", cells=True)
        grading = load_outputs(outdir).grading
        assert grading is not None
        assert grading["thresholds"]["path"] == str(custom)
        assert grading["metrics"]["edge_zone"]["verdict"] == WARN

    def test_grading_ignores_a_stale_cell_file_when_this_run_had_no_cells(
        self, outdir: Path
    ) -> None:
        write_grading(outdir, read_imageqc_thresholds(), "s1", cells=False)
        grading = load_outputs(outdir).grading
        assert grading is not None
        assert grading["categories"]["cell_quality"]["verdict"] == NOT_AVAILABLE
        assert "low_nuclear_texture" not in grading["metrics"]

    def test_failure_status_holds_the_exit_code_and_the_cuts(self, outdir: Path) -> None:
        write_failure_status(outdir, read_imageqc_thresholds(), "s1", 75)
        out = load_outputs(outdir)
        assert (out.failed, out.exit_code, out.roi) == (True, 75, {})
        assert out.grading is not None
        assert out.grading["metrics"]["edge_zone"]["warn"] == T["morphology"]["edge_zone_warn"]

    def test_failure_status_records_the_coverage_cut_of_the_threshold_file(
        self, outdir: Path, tmp_path: Path
    ) -> None:
        # The report of a failed run states the cut of the run's own threshold file.
        packaged = (files("savier") / "data" / "imageqc_thresholds.yaml").read_text()
        custom = tmp_path / "custom.yaml"
        custom.write_text(
            packaged.replace(
                "min_tissue_coverage_for_intensity_qc: 0.2",
                "min_tissue_coverage_for_intensity_qc: 0.35",
            )
        )
        write_failure_status(outdir, read_imageqc_thresholds(custom), "s1", 1)
        grading = load_outputs(outdir).grading
        assert grading is not None
        assert grading["cuts"]["min_tissue_coverage"] == 0.35

    def test_missing_roi_metrics_counts_as_failed(self, outdir: Path) -> None:
        (outdir / "roi_qc_metrics.json").unlink()
        assert load_outputs(outdir).failed

    def test_grading_ignores_a_stale_snr_file_from_an_earlier_run(
        self, outdir: Path, image_outputs: dict[str, Any]
    ) -> None:
        roi = dict(image_outputs["roi"])
        stale = roi.pop("snr") | {"verdict": {"overall_snr_verdict": FAIL}}
        (outdir / "roi_qc_metrics.json").write_text(json.dumps(roi))
        (outdir / "snr_metrics.json").write_text(json.dumps(stale))
        write_grading(outdir, read_imageqc_thresholds(), "s1", cells=True)
        grading = load_outputs(outdir).grading
        assert grading is not None
        assert grading["categories"]["signal_to_noise"] == {
            "verdict": NOT_COMPUTED,
            "present": False,
        }


class TestSlideSnr:
    SNR = T["snr"]

    def test_rows_show_evaluates_verdicts_and_the_cuts(self) -> None:
        components = {
            "SNR_slide_plummer": {"status": "ok", "snr": 0.11, "verdict": WARN},
            "SNR_slide_spatialqm": {
                "status": "ok",
                "pct_genes_above_neg": 96.0,
                "snr_mean": 0.0,
                "verdict": PASS,
            },
        }
        graded = slide_snr(components, self.SNR)
        assert graded["SNR_slide_plummer"] == {
            "value": 0.11,
            "pass_min": self.SNR["slide_plummer"]["pass_min"],
            "warn_min": self.SNR["slide_plummer"]["fail_below"],
            "verdict": WARN,
        }
        assert (
            graded["SNR_slide_spatialqm"]["field"],
            graded["SNR_slide_spatialqm"]["verdict"],
        ) == ("pct_genes_above_neg", PASS)

    def test_components_that_did_not_run_are_left_out(self) -> None:
        assert slide_snr({"SNR_slide_plummer": {"status": "skipped"}}, self.SNR) == {}

    SPATIALQM = {"status": "ok", "pct_genes_above_neg": 96.0, "snr_mean": 0.5, "verdict": PASS}

    def test_spatialqm_shows_snr_mean_when_the_metric_names_it(self) -> None:
        snr = {**self.SNR, "slide_spatialqm": {**self.SNR["slide_spatialqm"], "metric": "snr_mean"}}
        graded = slide_snr({"SNR_slide_spatialqm": self.SPATIALQM}, snr)["SNR_slide_spatialqm"]
        assert (graded["field"], graded["value"]) == ("snr_mean", 0.5)

    def test_spatialqm_with_an_unknown_metric_raises(self) -> None:
        snr = {**self.SNR, "slide_spatialqm": {**self.SNR["slide_spatialqm"], "metric": "snr_p10"}}
        with pytest.raises(ValueError, match="'snr_p10'"):
            slide_snr({"SNR_slide_spatialqm": self.SPATIALQM}, snr)


#: A ``#:`` doc comment that a blank line, not a definition, follows.
_ORPHAN_DOC_COMMENT = re.compile(r"^[ \t]*#:.*\n[ \t]*\n", re.MULTILINE)


@pytest.mark.parametrize(
    "module", ["savier.imageqc.grading", "savier.imageqc.report", "savier.moleculeqc.report"]
)
def test_every_doc_comment_documents_a_name(module: str) -> None:
    path = importlib.import_module(module).__file__
    assert path is not None
    source = Path(path).read_text(encoding="utf-8")
    assert _ORPHAN_DOC_COMMENT.findall(source) == []
