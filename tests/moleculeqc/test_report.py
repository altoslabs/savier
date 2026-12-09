"""Tests for the molecule QC report."""

from __future__ import annotations

import base64
import copy
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from savier.cli import main
from savier.exceptions import SavierError
from savier.feature_names import NEG_CONTROL_PREFIXES
from savier.layout import (
    MOLECULEQC_MANIFEST_FILE,
    MOLECULEQC_METRICS_FILE,
    MOLECULEQC_OUTPUT_DIRS,
    MOLECULEQC_OUTPUT_FILES,
    VERSIONS_FILE,
    read_manifest,
    write_manifest,
)
from savier.moleculeqc.grading import grade
from savier.moleculeqc.layout import (
    VERSIONED_DISTRIBUTIONS,
    VERSIONS_STEP,
)
from savier.moleculeqc.report import REPORT_FILE, build, report
from savier.multiqc import file_names
from savier.report import Block, Callout, Figure, Note, Section, Table, Tabs, Text, Verdict
from savier.report.versions import NON_GENE_PREFIXES, VersionValue, write_versions
from savier.thresholds import read_moleculeqc_thresholds

T = read_moleculeqc_thresholds().config

FIGURES = (
    "quality_distributions_comprehensive",
    "quality_by_fov",
    "num_molecules_per_feature",
    "unassigned_per_gene",
    "cell_size_distribution",
    "cell_size_distribution_log",
    "nucleus_molecule_fraction_per_cell_distribution",
    "nucleus_to_cell_size_fraction_per_cell_distribution",
    "num_molecules_per_cell",
    "num_genes_per_cell",
)


def _walk(blocks: Sequence[Block]) -> Iterator[Block]:
    for block in blocks:
        yield block
        if isinstance(block, Section):
            yield from _walk(block.blocks)
        elif isinstance(block, Tabs):
            for _, panel in block.panels:
                yield from _walk(panel)


#: The versions that a test report shows (the recorded versions of a run).
VERSIONS: dict[str, VersionValue] = {
    "savier": "0.0.0-test",
    "python": "3.0.0",
    "numpy": "1.0.0",
    NON_GENE_PREFIXES: list(NEG_CONTROL_PREFIXES),
}


def _build(metrics: dict[str, Any], thresholds: dict[str, Any] = T, **kw: Any) -> list[Block]:
    args = {
        "sample_id": "s1",
        "xenium_bundle": "/b/s1",
        "outdir": "/o",
        "versions": VERSIONS,
        "drawn": frozenset(),
    } | kw
    return build(metrics, grade(metrics, thresholds), Path("/none"), **args)


def _table(blocks: Sequence[Block], first_column: str, nth: int = 0) -> Table:
    tables = [b for b in _walk(blocks) if isinstance(b, Table) and b.columns[:1] == (first_column,)]
    return tables[nth]


def _row(table: Table, label: str) -> tuple[object, ...]:
    for row in table.rows:
        name = row[0].label if isinstance(row[0], Note) else row[0]
        if name == label:
            return row
    raise AssertionError(f"no row {label!r} in {[r[0] for r in table.rows]}")


def _texts(blocks: Sequence[Block]) -> list[str]:
    return [b.text for b in _walk(blocks) if isinstance(b, Text | Callout)]


class TestStructure:
    def test_sections_are_in_report_order(self, molecule_metrics: dict[str, Any]) -> None:
        titles = [b.title for b in _walk(_build(molecule_metrics)) if isinstance(b, Section)]
        assert titles == [
            "1. At-a-glance Sample Health",
            "2. Sample-level metrics",
            "2.1 Molecule yield summary",
            "2.2 Codeword category breakdown",
            "2.3 Molecule quality (sample-wide QV)",
            "2.4 Negative-control noise bound",
            "3. FoV-level metrics",
            "3.1 FoV summary table",
            "3.2 QV by FoV (boxplot)",
            "4. Feature-level metrics",
            "4.1 Molecule count per feature",
            "4.2 Transcripts not assigned to a cell, per gene",
            "5. Cell-level metrics",
            "5.1 Cell size distribution",
            "5.2 Nucleus RNA fraction per cell",
            "5.3 Nucleus-to-cell area ratio",
            "5.4 Molecules per cell",
            "5.5 Detected genes per cell",
            "6. Metadata",
        ]

    def test_section_anchors_resolve_the_section_links(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        blocks = _build(molecule_metrics)
        anchors = {b.anchor for b in _walk(blocks) if isinstance(b, Section)}
        cells = [c for b in _walk(blocks) if isinstance(b, Table) for r in b.rows for c in r]
        texts = _texts(blocks) + [c.text for c in cells if isinstance(c, Text | Note)]
        targets = {t for text in texts for t in re.findall(r"\]\(#([\w-]+)\)", text)}
        assert targets and targets <= anchors


class TestAtAGlance:
    def test_passing_sample_passes_every_category(self, molecule_metrics: dict[str, Any]) -> None:
        table = _table(_build(molecule_metrics), "Category")
        assert [r[1] for r in table.rows] == [Verdict("pass")] * 4
        assert [r[2] for r in table.rows] == ["all metrics PASS"] * 4

    def test_warn_row_explains_its_drivers(self, molecule_metrics: dict[str, Any]) -> None:
        molecule_metrics["total_cells"] = 1_000
        molecule_metrics["cells_without_nucleus"]["pct_cells_no_nucleus"] = 20.0
        row = _row(_table(_build(molecule_metrics), "Category"), "Cell-level")
        assert row[1] == Verdict("fail")
        assert row[2] == "Cell yield, Cells with no in-plane nucleus"
        assert row[0] == Note(
            "Cell-level",
            "**WARN** — Cell yield: 1,000 cells  (PASS if ≥ 50,000; WARN below "
            "(tissue-area dependent))\n\n**FAIL** — Cells with no in-plane nucleus: 20.0%  "
            "(PASS ≤ 10%, WARN 10-15%, FAIL > 15%)",
            "fail",
        )

    def test_zero_cells_show_as_a_count_and_grade_by_the_yield_rule(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        molecule_metrics["total_cells"] = 0
        rows = [
            r
            for b in _walk(_build(molecule_metrics))
            if isinstance(b, Table)
            for r in b.rows
            if (r[0].label if isinstance(r[0], Note) else r[0]) == "Cell yield"
        ]
        assert [(r[1], r[2]) for r in rows] == [(Verdict("warn"), "0 cells")]

    def test_category_without_graded_metrics_is_not_available(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        molecule_metrics["log2_gene_vs_control_median_ratio"] = None
        row = _row(_table(_build(molecule_metrics), "Category"), "Feature-level")
        assert row[1:3] == (Verdict("not_available"), "no eligible metrics")


class TestSampleSection:
    def test_summary_rows_show_values_verdicts_and_cuts(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        table = _table(_build(molecule_metrics), "Metric")
        assert [r[0] for r in table.rows] == [
            "Molecule yield",
            "Molecule quality",
            "Decoded gene (custom + predesigned)",
            "Unassigned codeword",
            "Negative control probe",
            "Transcripts not assigned to a cell",
            "% genes filtered out (noise)",
            "Nuclear transcripts per 100 µm²",
            "Cells with zero transcripts",
        ]
        assert _row(table, "Molecule quality")[1:4] == (
            Verdict("pass"),
            "90.0% above QV 20",
            "PASS ≥ 75%; WARN ≥ 60%",
        )
        assert _row(table, "% genes filtered out (noise)")[2] == "10.0%  (10 of 100 genes)"
        assert _row(table, "Molecule yield")[4] == Text("[Section 2.1](#sec-2-1)")

    def test_zero_decoded_gene_molecules_show_as_zero_and_fail(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        # A legal 0 is graded.
        counts = molecule_metrics["codeword_category_counts"]
        counts["predesigned_gene"] = 0
        blocks = _build(molecule_metrics)
        summary = _row(_table(blocks, "Metric"), "Decoded gene (custom + predesigned)")
        codewords = _table(blocks, "Category", nth=1).rows[0]
        assert (summary[1], summary[2]) == (Verdict("fail"), "0.00%")
        assert (codewords[0], codewords[1], codewords[3]) == (
            "Decoded gene (custom + predesigned)",
            "0",
            Verdict("fail"),
        )

    def test_cuts_follow_the_threshold_file(self, molecule_metrics: dict[str, Any]) -> None:
        cuts = copy.deepcopy(T)
        cuts["qv"]["pct_above_qv20_pass_min"] = 95.0
        row = _row(_table(_build(molecule_metrics, cuts), "Metric"), "Molecule quality")
        assert row[1] == Verdict("warn")
        assert row[3] == "PASS ≥ 95%; WARN ≥ 60%"

    def test_subsampled_run_lists_the_selected_molecules(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        molecule_metrics["selected_molecules"] = 1_000
        table = _table(_build(molecule_metrics), "Metric", nth=1)
        assert table.rows[1] == ("Selected after subsampling", "1,000")

    def test_codeword_table_lists_graded_then_informational_then_unknown(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        molecule_metrics["codeword_category_counts"]["zz_new_kind"] = 0
        table = _table(_build(molecule_metrics), "Category", nth=1)
        assert [r[0] for r in table.rows] == [
            "Decoded gene (custom + predesigned)",
            "Unassigned codeword",
            "Negative control probe",
            "Predesigned gene",
            "zz_new_kind",
            "Overall (sample)",
        ]
        assert table.rows[0][1:4] == ("9,900", "99.000%", Verdict("pass"))
        assert table.rows[3][3:] == ("—", "no thresholds, informational only")
        assert table.rows[4][3:] == (Verdict("not_available"), "no thresholds defined")
        assert table.summary_rows == (5,)

    def test_absent_graded_category_is_not_available(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        del molecule_metrics["codeword_category_counts"]["negative_control_probe"]
        row = _row(_table(_build(molecule_metrics), "Category", nth=1), "Negative control probe")
        assert row[1:] == ("0", "0.000%", Verdict("not_available"), "category absent on this panel")

    def test_prose_quotes_the_threshold_file(self, molecule_metrics: dict[str, Any]) -> None:
        cuts = copy.deepcopy(T)
        cuts["codeword_categories"]["unassigned_codeword"]["pass_max"] = 7.5
        cuts["fov_consistency"]["n_gate"] = 250
        texts = "\n".join(_texts(_build(molecule_metrics, cuts)))
        assert "Low percentage of unassigned molecules (≤ 7.5 %)" in texts
        assert "N/A if `n_molecules < 250`" in texts


class TestNuclearFractionText:
    def test_the_low_fraction_cut_follows_the_threshold_file(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        cuts = copy.deepcopy(T)
        cuts["nucleus_molecule_fraction"]["median_pass_min"] = 0.08
        texts = [t for t in _texts(_build(molecule_metrics, cuts)) if "Very low nuclear" in t]
        assert len(texts) == 1
        assert "Very low nuclear fractions (< 0.08)" in texts[0]


class TestUnassignedText:
    def test_the_explanation_states_the_graded_rule(self, molecule_metrics: dict[str, Any]) -> None:
        # The rate is graded (WARN above the cut), and the text states that rule.
        cuts = copy.deepcopy(T)
        cuts["transcript_assignment"]["pct_unassigned_pass_max"] = 25.0
        texts = [t for t in _texts(_build(molecule_metrics, cuts)) if "sample-wide rate is" in t]
        assert len(texts) == 1
        assert "**advisory**: PASS up to 25%, WARN above, never FAIL" in texts[0]
        assert ("not a quality threshold" in texts[0], "59%" in texts[0]) == (False, False)


class TestFovSection:
    def test_fov_table_is_sorted_worst_first_with_graded_verdicts(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        molecule_metrics["fov_summary"][2] |= {"dev_z": -2.5, "status": "WARN"}
        table = _table(_build(molecule_metrics), "FoV")
        assert [r[0] for r in table.rows] == ["A3", "A1", "A2"]
        assert table.rows[0][4:6] == ("-2.50", Verdict("warn"))

    def test_a_fov_without_a_deviation_sorts_last_with_dashes(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        rows = molecule_metrics["fov_summary"]
        for row in rows[:2]:
            row |= {"dev_z": 0.0, "molecule_dev_z": 0.0}
        rows[2] |= {"dev_z": None, "molecule_dev_z": None, "status": "N/A"}
        rows[2]["molecule_status"] = "N/A"
        table = _table(_build(molecule_metrics), "FoV")
        assert [r[0] for r in table.rows] == ["A1", "A2", "A3"]
        assert (table.rows[2][4], table.rows[2][7]) == ("—", "—")

    def test_no_noise_threshold_shows_dashes(self, molecule_metrics: dict[str, Any]) -> None:
        molecule_metrics |= {"neg_control_quantile": None, "filtered_genes_count": None}
        tables = [b for b in _walk(_build(molecule_metrics)) if isinstance(b, Table)]
        rows = {r[0]: r[1] for t in tables for r in t.rows if len(r) == 2}
        assert rows["Noise bound (minimum molecule count per gene)"] == "—"
        assert rows["Genes filtered out (at or below threshold)"] == "—"

    def test_no_fov_summary_says_so(self, molecule_metrics: dict[str, Any]) -> None:
        molecule_metrics["fov_summary"] = []
        texts = _texts(_build(molecule_metrics))
        assert any(t.startswith("*Per-FoV summary not available") for t in texts)

    def test_single_eligible_fov_skips_the_table(self, molecule_metrics: dict[str, Any]) -> None:
        for row in molecule_metrics["fov_summary"][1:]:
            row |= {"n_molecules": 10, "status": "N/A", "molecule_status": "N/A"}
        molecule_metrics |= {
            "fov_eligible_count": 1,
            "fov_outlier_count": None,
            "fov_warn_count": None,
            "fov_pct_fail": None,
            "fov_pct_warn": None,
            "fov_density_dropout_count": None,
            "fov_density_pct_dropout": None,
        }
        blocks = _build(molecule_metrics)
        assert not [b for b in _walk(blocks) if isinstance(b, Table) and b.columns[:1] == ("FoV",)]
        assert any("`fov_eligible_count = 1`" in t for t in _texts(blocks))


class TestCellSection:
    def test_nucleus_expansion_run_shows_stain_as_informational(
        self, molecule_metrics: dict[str, Any]
    ) -> None:
        molecule_metrics["bundle_metrics"]["stain_definition"] = None
        molecule_metrics["bundle_metrics"]["segmented_cell_stain_frac"] = 0.0
        row = _row(_table(_build(molecule_metrics), "Metric", nth=6), "Cells segmented by stain")
        assert row[1:] == (
            "—",
            "0.0%",
            "informational (nucleus-expansion segmentation; no stain used)",
        )

    def test_rows_without_a_value_are_left_out(self, molecule_metrics: dict[str, Any]) -> None:
        molecule_metrics["median_cell_size"] = None
        molecule_metrics["bundle_metrics"]["segmented_cell_stain_frac"] = None
        labels = [r[0] for r in _table(_build(molecule_metrics), "Metric", nth=6).rows]
        assert "Median cell size (µm²)" not in labels
        assert "Cells segmented by stain" not in labels


class TestReport:
    @pytest.fixture
    def outdir(self, tmp_path: Path, molecule_metrics: dict[str, Any]) -> Path:
        graded = {**molecule_metrics, "grading": grade(molecule_metrics, T)}
        (tmp_path / MOLECULEQC_METRICS_FILE).write_text(json.dumps(graded))
        (tmp_path / "figures").mkdir()
        for i, name in enumerate(FIGURES):
            (tmp_path / "figures" / f"{name}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([i]))
        write_versions(
            tmp_path,
            VERSIONS_STEP,
            VERSIONED_DISTRIBUTIONS,
            {NON_GENE_PREFIXES: list(NEG_CONTROL_PREFIXES)},
        )
        write_manifest(
            tmp_path,
            MOLECULEQC_MANIFEST_FILE,
            MOLECULEQC_OUTPUT_FILES,
            MOLECULEQC_OUTPUT_DIRS,
            full_outputs=False,
        )
        return tmp_path

    def test_report_shows_no_absolute_output_path(self, outdir: Path) -> None:
        html = report(outdir, sample_id="s1").read_text(encoding="utf-8")
        assert str(outdir) not in html
        assert f"<code>{outdir.name}</code>" in html

    def test_source_date_epoch_fixes_the_report_time(
        self, outdir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
        first = report(outdir, sample_id="s1").read_bytes()
        assert report(outdir, sample_id="s1").read_bytes() == first
        assert "1970-01-01" in first.decode("utf-8")

    def test_report_embeds_every_figure_byte_for_byte(self, outdir: Path) -> None:
        html = report(outdir, outdir / "bundle_x").read_text(encoding="utf-8")
        for name in FIGURES:
            data = base64.b64encode((outdir / "figures" / f"{name}.png").read_bytes()).decode()
            assert f'src="data:image/png;base64,{data}" alt="figures/{name}.png"' in html

    def test_report_writes_the_sample_and_bundle(self, outdir: Path) -> None:
        path = report(outdir, outdir / "bundle_x")
        html = path.read_text(encoding="utf-8")
        assert path == outdir / REPORT_FILE
        assert "<dt>Sample ID:</dt><dd>bundle_x</dd>" in html
        assert "<code>bundle_x</code>" in html
        assert str(outdir / "bundle_x") not in html

    def test_no_sample_id_and_no_bundle_raises(self, outdir: Path) -> None:
        with pytest.raises(SavierError, match="No sample id"):
            report(outdir)

    def test_the_report_shows_the_versions_that_evaluate_recorded(self, outdir: Path) -> None:
        # The versions recorded at analysis time, not those of the rendering environment.
        (outdir / VERSIONS_FILE).write_text(
            f"{VERSIONS_STEP}:\n  savier: 9.9.9\n  numpy: 0.0.1\n  non_gene_prefixes: [Neg_]\n"
        )
        html = report(outdir, sample_id="s1").read_text(encoding="utf-8")
        assert "savier=9.9.9; numpy=0.0.1</" in html

    def test_the_noise_bound_text_names_the_prefixes_that_the_run_used(self, outdir: Path) -> None:
        (outdir / VERSIONS_FILE).write_text(
            f"{VERSIONS_STEP}:\n  savier: 9.9.9\n  non_gene_prefixes: [Custom_, Other-]\n"
        )
        html = report(outdir, sample_id="s1").read_text(encoding="utf-8")
        assert "start with <code>Custom_</code> or <code>Other-</code> in any case" in html
        assert "NegControlProbe_" not in html

    def test_outputs_without_recorded_prefixes_raise(self, outdir: Path) -> None:
        (outdir / VERSIONS_FILE).write_text(f"{VERSIONS_STEP}:\n  savier: 9.9.9\n")
        with pytest.raises(SavierError, match="records no non_gene_prefixes"):
            report(outdir, sample_id="s1")

    def test_outputs_without_a_versions_file_raise(self, outdir: Path) -> None:
        (outdir / VERSIONS_FILE).unlink()
        with pytest.raises(SavierError, match=f"{VERSIONS_FILE} is missing"):
            report(outdir, sample_id="s1")

    def test_a_grading_block_of_another_schema_raises(self, outdir: Path) -> None:
        metrics = json.loads((outdir / MOLECULEQC_METRICS_FILE).read_text())
        metrics["grading"]["schema_version"] = 999
        (outdir / MOLECULEQC_METRICS_FILE).write_text(json.dumps(metrics))
        with pytest.raises(SavierError, match=f"{MOLECULEQC_METRICS_FILE}: .*schema_version 999"):
            report(outdir, sample_id="s1")
        assert not (outdir / REPORT_FILE).exists()

    def test_cli_without_a_sample_id_prints_one_error_line(self, outdir: Path) -> None:
        result = CliRunner().invoke(main, ["moleculeqc", "report", "--outdir", str(outdir)])
        assert (result.exit_code, "Traceback" in result.output) == (1, False)
        assert result.output.startswith("Error: No sample id") and "--sample-id" in result.output

    def test_multiqc_files_carry_the_bundle_name_as_sample_id(self, outdir: Path) -> None:
        report(outdir, outdir / "bundle_x", full_outputs=True)
        general = (outdir / file_names("moleculeqc")[0]).read_text(encoding="utf-8")
        assert "\nbundle_x\t" in general

    def test_a_figure_the_run_did_not_draw_says_so(self, outdir: Path) -> None:
        (outdir / "figures" / "quality_by_fov.png").unlink()
        write_manifest(
            outdir,
            MOLECULEQC_MANIFEST_FILE,
            MOLECULEQC_OUTPUT_FILES,
            MOLECULEQC_OUTPUT_DIRS,
            full_outputs=False,
        )
        html = report(outdir, sample_id="s9").read_text(encoding="utf-8")
        assert "Figure not drawn in this run:</em> <code>figures/quality_by_fov.png</code>" in html

    def test_a_listed_figure_that_is_missing_raises(self, outdir: Path) -> None:
        (outdir / "figures" / "quality_by_fov.png").unlink()
        with pytest.raises(SavierError, match="quality_by_fov.png: the run's manifest lists"):
            report(outdir, sample_id="s9")

    def test_outputs_without_a_manifest_raise(self, outdir: Path) -> None:
        (outdir / MOLECULEQC_MANIFEST_FILE).unlink()
        with pytest.raises(SavierError, match=f"{MOLECULEQC_MANIFEST_FILE} is missing"):
            report(outdir, sample_id="s9")

    def test_only_a_full_run_report_writes_the_multiqc_files(self, outdir: Path) -> None:
        report(outdir, sample_id="s9")
        default = [name for name in file_names("moleculeqc") if (outdir / name).exists()]
        report(outdir, sample_id="s9", full_outputs=True)
        full = [name for name in file_names("moleculeqc") if (outdir / name).exists()]
        assert (default, full) == ([], list(file_names("moleculeqc")))

    def test_a_default_report_after_a_full_one_leaves_no_multiqc_file(self, outdir: Path) -> None:
        report(outdir, sample_id="s9", full_outputs=True)
        report(outdir, sample_id="s9")
        assert sorted(outdir.glob("*_mqc.*")) == []

    def test_figures_use_the_output_relative_alt(
        self, outdir: Path, molecule_metrics: dict[str, Any]
    ) -> None:
        manifest = read_manifest(outdir, MOLECULEQC_MANIFEST_FILE)
        assert manifest is not None
        blocks = build(
            molecule_metrics,
            grade(molecule_metrics, T),
            outdir,
            "s",
            "b",
            str(outdir),
            VERSIONS,
            manifest.files,
        )
        figures = [b for b in _walk(blocks) if isinstance(b, Figure)]
        assert [f.alt for f in figures] == [f"figures/{n}.png" for n in FIGURES]


def test_report_without_a_grading_block_raises(
    tmp_path: Path, molecule_metrics: dict[str, Any]
) -> None:
    (tmp_path / MOLECULEQC_METRICS_FILE).write_text(json.dumps(molecule_metrics))
    with pytest.raises(KeyError, match="grading"):
        report(tmp_path, sample_id="s1")


def test_the_report_embeds_exactly_the_expected_figures() -> None:
    import ast

    from savier.moleculeqc import report as report_module

    tree = ast.parse(Path(report_module.__file__).read_text())
    embedded = {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "fig"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }
    assert embedded == set(FIGURES)


def test_the_default_noise_bound_text_names_the_five_default_prefixes(
    molecule_metrics: dict[str, Any],
) -> None:
    text = "\n".join(_texts(_build(molecule_metrics)))
    assert (
        "start with `NegControlProbe_`, `NegControlCodeword_`, `Blank-`, `Blank_` or "
        "`antisense_` in any case (`savier run` gives image QC the same set)"
    ) in text
