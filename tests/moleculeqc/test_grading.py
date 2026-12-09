"""Tests for the molecule QC grading rules."""

from __future__ import annotations

import copy
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from savier.moleculeqc.grading import (
    CATEGORY_METRICS,
    GENE_CONTROL_LOG2_RATIO_PASS,
    NO_FOV_BASELINE,
    NO_NOISE_THRESHOLD,
    SCHEMA_VERSION,
    fov_verdicts,
    grade,
    grading_block,
)
from savier.thresholds import (
    MOLECULEQC_THRESHOLDS_RESOURCE,
    read_moleculeqc_thresholds,
)
from savier.verdicts import FAIL, NOT_AVAILABLE, PASS, WARN

T = read_moleculeqc_thresholds().config


def _fov(fov_id: str, n: int, pct: float, dev_z: float, mol_z: float) -> dict[str, Any]:
    return {
        "fov_id": fov_id,
        "n_molecules": n,
        "mean_qv": 30.0,
        "pct_above_qv20": pct,
        "dev_z": dev_z,
        "status": PASS,
        "molecule_dev_z": mol_z,
        "molecule_status": PASS,
        "pct_unassigned": 50.0,
    }


@pytest.fixture
def metrics(molecule_metrics: dict[str, Any]) -> dict[str, Any]:
    return molecule_metrics


def _verdict(metrics: dict[str, Any], name: str, thresholds: dict[str, Any] = T) -> str:
    return grade(metrics, thresholds)["metrics"][name]["verdict"]


class TestSampleRules:
    def test_passing_metrics_pass_every_category(self, metrics: dict[str, Any]) -> None:
        graded = grade(metrics, T)
        assert {c: v["verdict"] for c, v in graded["categories"].items()} == {
            "sample": PASS,
            "fov": PASS,
            "feature": PASS,
            "cell": PASS,
        }

    @pytest.mark.parametrize(
        ("which", "offset", "expected"),
        [("pass", 0, PASS), ("pass", -1, WARN), ("warn", 0, WARN), ("warn", -1, FAIL)],
    )
    def test_molecule_yield_boundaries(
        self, metrics: dict[str, Any], which: str, offset: int, expected: str
    ) -> None:
        metrics["total_molecules"] = T["yield"][f"total_molecules_{which}_min"] + offset
        assert _verdict(metrics, "total_molecules") == expected

    @pytest.mark.parametrize(
        ("which", "offset", "expected"),
        [("pass", 0.0, PASS), ("pass", -0.01, WARN), ("warn", 0.0, WARN), ("warn", -0.01, FAIL)],
    )
    def test_qv_boundaries(
        self, metrics: dict[str, Any], which: str, offset: float, expected: str
    ) -> None:
        metrics["pct_molecules_above_qv20"] = T["qv"][f"pct_above_qv20_{which}_min"] + offset
        assert _verdict(metrics, "pct_molecules_above_qv20") == expected

    @pytest.mark.parametrize(
        ("decoded", "expected"), [(95, PASS), (94, WARN), (90, WARN), (89, FAIL)]
    )
    def test_decoded_gene_combined_sums_contributors(
        self, metrics: dict[str, Any], decoded: int, expected: str
    ) -> None:
        metrics["codeword_category_counts"] = {
            "custom_gene": decoded // 2,
            "predesigned_gene": decoded - decoded // 2,
            "deprecated_codeword": 100 - decoded,
        }
        assert _verdict(metrics, "decoded_gene_combined") == expected

    def test_zero_decoded_gene_molecules_fail(self, metrics: dict[str, Any]) -> None:
        # A legal 0 is a result: 0 of 10 molecules decode to a gene.
        metrics["codeword_category_counts"] = {"unassigned_codeword": 10}
        graded = grade(metrics, T)["metrics"]["decoded_gene_combined"]
        assert (graded["value"], graded["verdict"]) == (0.0, FAIL)

    def test_no_molecules_leave_decoded_gene_not_available(self, metrics: dict[str, Any]) -> None:
        metrics["codeword_category_counts"] = {}
        assert _verdict(metrics, "decoded_gene_combined") == NOT_AVAILABLE

    @pytest.mark.parametrize(("count", "expected"), [(5, PASS), (6, WARN), (10, WARN), (11, FAIL)])
    def test_unassigned_codeword_boundaries(
        self, metrics: dict[str, Any], count: int, expected: str
    ) -> None:
        metrics["codeword_category_counts"] = {
            "predesigned_gene": 100 - count,
            "unassigned_codeword": count,
        }
        assert _verdict(metrics, "unassigned_codeword") == expected

    @pytest.mark.parametrize(("count", "expected"), [(2, PASS), (3, WARN), (5, WARN), (6, FAIL)])
    def test_negative_control_probe_boundaries(
        self, metrics: dict[str, Any], count: int, expected: str
    ) -> None:
        metrics["codeword_category_counts"] = {
            "predesigned_gene": 100 - count,
            "negative_control_probe": count,
        }
        assert _verdict(metrics, "negative_control_probe") == expected

    def test_absent_codeword_category_is_not_available(self, metrics: dict[str, Any]) -> None:
        del metrics["codeword_category_counts"]["negative_control_probe"]
        assert _verdict(metrics, "negative_control_probe") == NOT_AVAILABLE

    @pytest.mark.parametrize(("value", "expected"), [(30.0, PASS), (30.01, WARN), (100.0, WARN)])
    def test_unassigned_to_cell_is_advisory(
        self, metrics: dict[str, Any], value: float, expected: str
    ) -> None:
        metrics["transcript_assignment"]["pct_transcripts_unassigned_to_cell"] = value
        assert _verdict(metrics, "pct_unassigned_to_cell") == expected

    @pytest.mark.parametrize(
        ("filtered", "expected"), [(50, PASS), (51, WARN), (80, WARN), (81, FAIL)]
    )
    def test_genes_filtered_boundaries(
        self, metrics: dict[str, Any], filtered: int, expected: str
    ) -> None:
        metrics["filtered_genes_count"] = filtered
        graded = grade(metrics, T)["metrics"]["pct_genes_filtered"]
        assert graded["value"] == pytest.approx(filtered)
        assert graded["verdict"] == expected

    def test_genes_filtered_without_genes_is_not_available(self, metrics: dict[str, Any]) -> None:
        metrics["total_genes_count"] = 0
        assert _verdict(metrics, "pct_genes_filtered") == NOT_AVAILABLE

    @pytest.mark.parametrize(
        ("value", "expected"), [(10.0, PASS), (9.99, WARN), (1.0, WARN), (0.99, FAIL)]
    )
    def test_nuclear_density_boundaries(
        self, metrics: dict[str, Any], value: float, expected: str
    ) -> None:
        metrics["bundle_metrics"]["nuclear_transcripts_per_100um2"] = value
        assert _verdict(metrics, "nuclear_transcripts_per_100um2") == expected

    def test_nuclear_density_absent_from_bundle_is_not_available(
        self, metrics: dict[str, Any]
    ) -> None:
        metrics["bundle_metrics"]["nuclear_transcripts_per_100um2"] = None
        assert _verdict(metrics, "nuclear_transcripts_per_100um2") == NOT_AVAILABLE

    @pytest.mark.parametrize(
        ("value", "expected"), [(5.0, PASS), (5.01, WARN), (10.0, WARN), (10.01, FAIL)]
    )
    def test_zero_transcript_cells_boundaries(
        self, metrics: dict[str, Any], value: float, expected: str
    ) -> None:
        metrics["pct_cells_zero_transcripts"] = value
        assert _verdict(metrics, "pct_cells_zero_transcripts") == expected

    @pytest.mark.parametrize(
        ("name", "key"),
        [
            ("median_molecules_per_cell", "median_molecules_pass_min"),
            ("median_genes_per_cell", "median_genes_pass_min"),
        ],
    )
    def test_per_cell_medians_are_advisory_and_outside_categories(
        self, metrics: dict[str, Any], name: str, key: str
    ) -> None:
        cut = T["per_cell_median"][key]
        metrics[name] = cut
        assert _verdict(metrics, name) == PASS
        metrics[name] = 0
        assert _verdict(metrics, name) == WARN
        assert all(name not in names for names in CATEGORY_METRICS.values())

    def test_sample_category_lists_drivers_in_order(self, metrics: dict[str, Any]) -> None:
        metrics["pct_cells_zero_transcripts"] = 50.0
        metrics["transcript_assignment"]["pct_transcripts_unassigned_to_cell"] = 50.0
        sample = grade(metrics, T)["categories"]["sample"]
        assert sample["verdict"] == FAIL
        assert sample["drivers"] == ["pct_unassigned_to_cell", "pct_cells_zero_transcripts"]

    def test_cuts_come_from_the_thresholds_mapping(self, metrics: dict[str, Any]) -> None:
        custom = copy.deepcopy(T)
        custom["empty_cells"]["pct_pass_max"] = 0.5
        assert _verdict(metrics, "pct_cells_zero_transcripts", custom) == WARN


class TestFovRules:
    """Grading shows the per-FoV statuses and roll-ups evaluate wrote; it never regrades FoVs."""

    def test_fov_verdicts_are_evaluates(self) -> None:
        row = _fov("A", 1000, 80.0, 0.0, 0.0) | {"status": WARN, "molecule_status": FAIL}
        assert fov_verdicts([row, _fov("B", 10, 0.0, 0.0, 0.0)]) == {
            "A": {"qv": WARN, "density": FAIL},
            "B": {"qv": PASS, "density": PASS},
        }

    def test_an_unknown_fov_status_raises(self) -> None:
        row = _fov("A", 1000, 80.0, 0.0, 0.0) | {"status": "BAD"}
        with pytest.raises(ValueError, match="BAD"):
            fov_verdicts([row])

    @pytest.mark.parametrize(
        ("pct_fail", "pct_warn", "expected"),
        [(2, 0, PASS), (3, 0, WARN), (5, 0, WARN), (6, 0, FAIL), (0, 5, PASS), (0, 6, WARN)],
    )
    def test_fov_consistency_rollup_boundaries(
        self, metrics: dict[str, Any], pct_fail: int, pct_warn: int, expected: str
    ) -> None:
        metrics |= {"fov_pct_fail": float(pct_fail), "fov_pct_warn": float(pct_warn)}
        graded = grade(metrics, T)["metrics"]["fov_consistency"]
        assert (graded["value"], graded["verdict"]) == (pct_fail, expected)

    def test_fov_rollups_need_two_eligible_fovs(self, metrics: dict[str, Any]) -> None:
        metrics |= {
            "fov_eligible_count": 1,
            "fov_outlier_count": None,
            "fov_warn_count": None,
            "fov_pct_fail": None,
            "fov_pct_warn": None,
            "fov_density_dropout_count": None,
            "fov_density_pct_dropout": None,
        }
        graded = grade(metrics, T)["metrics"]
        assert graded["fov_consistency"]["verdict"] == NOT_AVAILABLE
        assert graded["fov_consistency"]["eligible"] == 1
        assert graded["fov_density_dropouts"]["verdict"] == NOT_AVAILABLE

    def test_density_dropouts_are_evaluates_share(self, metrics: dict[str, Any]) -> None:
        metrics |= {"fov_density_dropout_count": 2, "fov_density_pct_dropout": 20.0}
        graded = grade(metrics, T)["metrics"]["fov_density_dropouts"]
        assert (graded["dropout_count"], graded["value"], graded["verdict"]) == (2, 20.0, WARN)


class TestFeatureRule:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (GENE_CONTROL_LOG2_RATIO_PASS, PASS),
            (GENE_CONTROL_LOG2_RATIO_PASS - 1e-9, WARN),
            (None, NOT_AVAILABLE),
        ],
    )
    def test_gene_vs_control_shift_passes_at_its_cut(
        self, metrics: dict[str, Any], value: float | None, expected: str
    ) -> None:
        metrics["log2_gene_vs_control_median_ratio"] = value
        assert _verdict(metrics, "gene_vs_control_shift") == expected


class TestCellRules:
    @pytest.mark.parametrize(("delta", "expected"), [(0, PASS), (-1, WARN), ("zero", WARN)])
    def test_cell_yield(self, metrics: dict[str, Any], delta: int | str, expected: str) -> None:
        # 0 cells is a result and grades by the rule that 1 cell gets.
        warn_below = T["cell_yield"]["warn_below"]
        metrics["total_cells"] = 0 if delta == "zero" else warn_below + delta
        assert _verdict(metrics, "cell_yield") == expected

    @pytest.mark.parametrize(
        ("name", "set_value", "section", "low", "high"),
        [
            (
                "nucleus_to_cell_median",
                ("nucleus_to_cell_area_ratio", "median"),
                "segmentation",
                "nucleus_to_cell_median_pass_min",
                "nucleus_to_cell_median_pass_max",
            ),
            (
                "nucleus_fraction_median",
                ("nucleus_molecule_fraction_summary", "median"),
                "nucleus_molecule_fraction",
                "median_pass_min",
                "median_pass_max",
            ),
            (
                "median_cell_size",
                ("median_cell_size",),
                "cell_size",
                "median_pass_min",
                "median_pass_max",
            ),
        ],
    )
    def test_bands_are_inclusive(
        self,
        metrics: dict[str, Any],
        name: str,
        set_value: tuple[str, ...],
        section: str,
        low: str,
        high: str,
    ) -> None:
        lo, hi = T[section][low], T[section][high]
        for value, expected in ((lo, PASS), (hi, PASS), (lo * 0.99, WARN), (hi * 1.01, WARN)):
            target = metrics
            for key in set_value[:-1]:
                target = target[key]
            target[set_value[-1]] = value
            assert _verdict(metrics, name) == expected, (name, value)

    @pytest.mark.parametrize(
        ("name", "path", "section", "key"),
        [
            (
                "nucleus_to_cell_pct_above_80",
                ("nucleus_to_cell_area_ratio", "pct_cells_above_80pct"),
                "segmentation",
                "nucleus_to_cell_pct_above_80_pass_max",
            ),
            (
                "nucleus_fraction_pct_above_60",
                ("nucleus_molecule_fraction_summary", "pct_cells_above_60pct"),
                "nucleus_molecule_fraction",
                "pct_above_60_pass_max",
            ),
        ],
    )
    def test_tail_fractions_pass_at_their_cut_and_are_advisory(
        self, metrics: dict[str, Any], name: str, path: tuple[str, str], section: str, key: str
    ) -> None:
        cut = T[section][key]
        for value, expected in ((cut, PASS), (cut + 0.01, WARN), (100.0, WARN)):
            metrics[path[0]][path[1]] = value
            assert _verdict(metrics, name) == expected

    @pytest.mark.parametrize(
        ("value", "expected"), [(10.0, PASS), (10.01, WARN), (15.0, WARN), (15.01, FAIL)]
    )
    def test_no_nucleus_boundaries(
        self, metrics: dict[str, Any], value: float, expected: str
    ) -> None:
        metrics["cells_without_nucleus"]["pct_cells_no_nucleus"] = value
        assert _verdict(metrics, "pct_cells_no_nucleus") == expected

    @pytest.mark.parametrize(("frac", "expected"), [(0.70, PASS), (0.6999, WARN), (0.0, WARN)])
    def test_stain_segmentation_is_advisory(
        self, metrics: dict[str, Any], frac: float, expected: str
    ) -> None:
        metrics["bundle_metrics"]["segmented_cell_stain_frac"] = frac
        assert _verdict(metrics, "segmented_cell_stain_pct") == expected

    def test_nucleus_expansion_run_is_not_graded_on_stain(self, metrics: dict[str, Any]) -> None:
        metrics["bundle_metrics"]["stain_definition"] = None
        metrics["bundle_metrics"]["segmented_cell_stain_frac"] = 0.0
        graded = grade(metrics, T)["metrics"]["segmented_cell_stain_pct"]
        assert graded["stain_used"] is False
        assert graded["verdict"] == NOT_AVAILABLE

    def test_no_cells_grades_only_the_cell_yield(self, metrics: dict[str, Any]) -> None:
        # 0 cells is a result; the per-cell metrics have no value.
        metrics["total_cells"] = 0
        metrics["median_cell_size"] = None
        metrics["nucleus_to_cell_area_ratio"] = {"median": None, "pct_cells_above_80pct": None}
        metrics["nucleus_molecule_fraction_summary"] = {
            "median": None,
            "pct_cells_above_60pct": None,
        }
        metrics["cells_without_nucleus"]["pct_cells_no_nucleus"] = None
        metrics["bundle_metrics"]["segmented_cell_stain_frac"] = None
        graded = grade(metrics, T)
        drivers = graded["categories"]["cell"]["drivers"]
        assert (graded["categories"]["cell"]["verdict"], drivers) == (WARN, ["cell_yield"])


class TestSchema:
    def test_every_category_metric_is_graded(self, metrics: dict[str, Any]) -> None:
        graded = grade(metrics, T)
        assert graded["schema_version"] == 1
        for names in CATEGORY_METRICS.values():
            assert all(name in graded["metrics"] for name in names)

    def test_missing_metric_raises(self, metrics: dict[str, Any]) -> None:
        del metrics["total_molecules"]
        with pytest.raises(KeyError, match="total_molecules"):
            grade(metrics, T)


class TestRowsWithoutAValueSayWhy:
    def test_no_fov_baseline_gives_both_fov_rows_a_reason(self, metrics: dict[str, Any]) -> None:
        metrics |= {
            "fov_outlier_count": None,
            "fov_warn_count": None,
            "fov_pct_fail": None,
            "fov_pct_warn": None,
            "fov_density_dropout_count": None,
            "fov_density_pct_dropout": None,
        }
        rows = grade(metrics, T)["metrics"]
        expected = NO_FOV_BASELINE.format(n_gate=T["fov_consistency"]["n_gate"])
        for name in ("fov_consistency", "fov_density_dropouts"):
            assert (rows[name]["verdict"], rows[name]["reason"]) == (NOT_AVAILABLE, expected)

    def test_no_noise_threshold_gives_the_filter_row_a_reason(
        self, metrics: dict[str, Any]
    ) -> None:
        metrics |= {"neg_control_quantile": None, "filtered_genes_count": None}
        row = grade(metrics, T)["metrics"]["pct_genes_filtered"]
        assert (row["value"], row["verdict"], row["reason"]) == (
            None,
            NOT_AVAILABLE,
            NO_NOISE_THRESHOLD,
        )

    def test_rows_with_a_value_have_no_reason(self, metrics: dict[str, Any]) -> None:
        rows = grade(metrics, T)["metrics"]
        names = ("fov_consistency", "fov_density_dropouts", "pct_genes_filtered")
        assert not [name for name in names if "reason" in rows[name]]


class TestGradingBlock:
    def test_the_packaged_file_is_recorded_before_the_grade(self, metrics: dict[str, Any]) -> None:
        block = grading_block(metrics, read_moleculeqc_thresholds())
        assert block == {
            "schema_version": SCHEMA_VERSION,
            "thresholds": read_moleculeqc_thresholds().record,
            **grade(metrics, T),
        }
        assert list(block)[:3] == ["schema_version", "thresholds", "metrics"]

    def test_a_threshold_path_is_recorded_as_given(
        self, metrics: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "t.yaml").write_bytes(
            (files("savier") / "data" / MOLECULEQC_THRESHOLDS_RESOURCE).read_bytes()
        )
        monkeypatch.chdir(tmp_path)
        record = grading_block(metrics, read_moleculeqc_thresholds("./t.yaml"))["thresholds"]
        assert (record["source"], record["path"]) == ("file", "./t.yaml")
