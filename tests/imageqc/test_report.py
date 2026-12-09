"""Tests for the image QC report."""

from __future__ import annotations

import base64
import copy
import json
import re
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta, timezone
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from savier.exceptions import SavierError
from savier.imageqc import report as report_module
from savier.imageqc import report_text as prose
from savier.imageqc.grading import (
    ImageQCOutputs,
    grade,
    load_outputs,
    write_failure_status,
    write_grading,
)
from savier.imageqc.layout import (
    VERSIONED_DISTRIBUTIONS,
    VERSIONS_STEP,
)
from savier.imageqc.report import REPORT_FILE, build, report
from savier.layout import (
    IMAGEQC_MANIFEST_FILE,
    IMAGEQC_OUTPUT_DIRS,
    IMAGEQC_OUTPUT_FILES,
    ROI_METRICS_FILE,
    STATUS_FILE,
    VERSIONS_FILE,
    read_manifest,
    write_manifest,
)
from savier.multiqc import file_names
from savier.report import Block, Callout, Code, Figure, Heading, Note, Section, Table, Text, Verdict
from savier.report.versions import write_versions
from savier.thresholds import read_imageqc_thresholds
from tests.imageqc.report_figures import FIGURES

T = read_imageqc_thresholds().config


def _walk(blocks: Sequence[Block]) -> Iterator[Block]:
    for block in blocks:
        yield block
        if isinstance(block, Section):
            yield from _walk(block.blocks)


PIXEL_SIZE_UM = 0.2125
TIME = datetime(2026, 1, 1, tzinfo=UTC)


#: The versions that a test report shows (the recorded versions of a run).
VERSIONS = {"savier": "0.0.0-test", "python": "3.0.0", "numpy": "1.0.0"}


def _build(o: dict[str, Any], thresholds: dict[str, Any] = T) -> list[Block]:
    graded = grade(o["roi"], o["intensity"], o["cells"], o["snr"], thresholds)
    out = ImageQCOutputs(
        roi=o["roi"], intensity=o["intensity"], cells=o["cells"], snr=o["snr"], grading=graded
    )
    return build(out, Path("/none"), PIXEL_SIZE_UM, "s1", "s1", "o", TIME, VERSIONS, frozenset())


def _bundle(tmp_path: Path, pixel_size: float | None) -> Path:
    bundle = tmp_path / "bundle_y"
    bundle.mkdir()
    metadata = {} if pixel_size is None else {"pixel_size": pixel_size}
    (bundle / "experiment.xenium").write_text(json.dumps(metadata))
    return bundle


def _table(blocks: Sequence[Block], first_column: str, nth: int = 0) -> Table:
    tables = [b for b in _walk(blocks) if isinstance(b, Table) and b.columns[:1] == (first_column,)]
    return tables[nth]


def _label(cell: object) -> object:
    return cell.label if isinstance(cell, Note) else cell


def _row(table: Table, label: str) -> tuple[object, ...]:
    for row in table.rows:
        if _label(row[0]) == label:
            return row
    raise AssertionError(f"no row {label!r} in {[_label(r[0]) for r in table.rows]}")


def _texts(blocks: Sequence[Block]) -> str:
    return "\n".join(b.text for b in _walk(blocks) if isinstance(b, Text | Callout | Code))


class TestStructure:
    def test_headings_are_in_report_order(self, image_outputs: dict[str, Any]) -> None:
        names = [
            b.title if isinstance(b, Section) else b.text
            for b in _walk(_build(image_outputs))
            if isinstance(b, Section | Heading)
        ]
        assert names == [
            "1. At-a-glance Sample Health",
            "2. Sample-level metrics",
            "2.1 Morphology summary",
            "2.2 Stainings",
            "2.3 Masks",
            "2.4 Distance to edge and holes",
            "3. Tile-level metrics",
            "3.1 Tile grid summary",
            "Tile grid parameters",
            "Tissue coverage statistics",
            "3.2 Focus score",
            "Summary",
            "Spatial focus-score map across the Xenium region",
            "Focus score - DAPI intensity dependence",
            "Focus score distribution",
            "3.3 Stain intensity",
            "Mask-independent stain p99 (mask-failure diagnostic)",
            "Summary",
            "Stain intensity: histograms and spatial heatmaps",
            "3.4 Signal-to-Noise Ratio",
            "Summary",
            "SNR Spatial Heatmap",
            "Image-derived quality vs transcript-derived quality (per-tile)",
            "4. Cell-level metrics",
            "4.1 Cell quality scores summary",
            "4.2 Cell quality (inherited from tile scores summary)",
            "4.3 Cell quality cluster bias summary",
            "4.4 Technical effects on transcript count",
            "4.4.a Per-cell quality metric correlations",
            "4.4.b Nuclear texture vs transcript count",
            "4.4.c Stain intensity vs transcript count",
            "4.4.d Focus score vs transcript count",
            "4.5 Spatial distribution of low-quality flagged cells",
            "4.6 Cluster bias supporting figures",
            "5. Metadata",
        ]

    def test_section_links_resolve(self, image_outputs: dict[str, Any]) -> None:
        blocks = _build(image_outputs)
        anchors = {b.anchor for b in _walk(blocks) if isinstance(b, Section)}
        cells = [c for b in _walk(blocks) if isinstance(b, Table) for r in b.rows for c in r]
        texts = _texts(blocks) + "".join(c.text for c in cells if isinstance(c, Text | Note))
        targets = set(re.findall(r"\]\(#([\w-]+)\)", texts))
        assert targets and targets <= anchors


class TestAtAGlance:
    def test_passing_sample(self, image_outputs: dict[str, Any]) -> None:
        table = _table(_build(image_outputs), "Category")
        assert [r[1] for r in table.rows] == [Verdict("pass")] * 5
        assert _row(table, "Morphology")[2] == Text("tissue tiles=500/1,000 (50.0%)")
        assert _row(table, "Stain intensity")[2] == Text(
            "overall=pass\\\nDAPI percentage of tissue tiles below intensity floor=1.0%"
        )

    def test_failing_row_explains_only_its_drivers(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["morphology"]["cluster_zone_bad_fraction"] = 0.5
        row = _row(_table(_build(image_outputs), "Category"), "Morphology")
        assert row[0] == Note(
            "Morphology",
            "**Morphology** is currently **FAIL**. Why: largest low-quality zone=50.0% (FAIL). "
            "Drill into the underlying components in [Section 2.1](#sec-2-1).",
            "fail",
        )

    def test_focus_detail_names_the_in_focus_share_and_separation(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["component_separation"] = 0.2
        row = _row(_table(_build(image_outputs), "Category"), "Focus")
        assert row[1:3] == (
            Verdict("pass"),
            Text("tiles in focus=90.0% (component separation d=0.2)"),
        )

    def test_cell_quality_blur_driver_adds_the_scope_note(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["cells"]["pct_blurred_gmm_2d_roi"] = 50.0
        row = _row(_table(_build(image_outputs), "Category"), "Cell quality")
        assert isinstance(row[0], Note)
        assert "Note: blurry cells (GMM) is measured over solid-tissue cells" in row[0].text
        assert "(tile coverage ≥ 0.2)" in row[0].text  # from the recorded coverage

    def test_no_snr_is_not_computed(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["snr"] = None
        blocks = _build(image_outputs)
        row = _row(_table(blocks, "Category"), "Signal-to-noise")
        assert row[1:3] == (Verdict("not_computed"), Text("No SNR data found for this run."))
        assert "*No SNR block in roi_qc_metrics.json" in _texts(blocks)


class TestTileSections:
    def test_morphology_rows_and_cuts(self, image_outputs: dict[str, Any]) -> None:
        table = _table(_build(image_outputs), "Metric")
        assert _row(table, "Edge-zone burden")[2:] == (
            "10.0%",
            "PASS <= 40.0%; WARN > 40.0% (advisory, no FAIL)",
        )
        assert _row(table, "Usable tissue")[2] == "90.0% (out-of-focus 10.0%)"

    def test_usable_tissue_warn_names_the_failed_share(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["morphology"]["usable_tissue_frac"] = 0.4
        row = _row(_table(_build(image_outputs), "Metric"), "Usable tissue")
        assert isinstance(row[0], Note)
        assert "In this sample, **60.0%** of tissue tiles failed" in row[0].text

    def test_focus_table_caveats_list_three_points(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["blur_gmm_2d"]["pct_blurred_gmm_tissue_filtered"] = 70.0
        table = _table(_build(image_outputs), "Metric", nth=3)
        row = _row(table, "Tiles in focus")
        assert row[1:3] == (Verdict("fail"), "30.0%")
        assert isinstance(row[0], Note)
        assert row[0].text.count("\n- ") == 2
        assert "Focus score median is PASS but blurry-tile fraction is FAIL" in row[0].text

    def test_no_tissue_tiles_shows_not_computed_not_all_in_focus(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["roi"]["blur_gmm_2d"]["pct_blurred_gmm_tissue_filtered"] = None
        blocks = _build(image_outputs)
        row = _row(_table(blocks, "Metric", nth=3), "Tiles in focus")
        assert row[1:3] == (Verdict("not_computed"), "not available")
        assert row[4] == "Denominator: no tissue tiles"
        assert "100.0%" not in _texts(blocks)

    def test_boundary_exclusions_add_an_info_row(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["n_boundary_excluded"] = 7
        row = _row(_table(_build(image_outputs), "Metric", nth=3), "Boundary tiles excluded")
        assert row[1:3] == ("info", "7 excluded, 480 used")

    def test_unmeasured_boundary_counts_add_no_row(self, image_outputs: dict[str, Any]) -> None:
        del image_outputs["roi"]["laplacian_sharpness"]
        table = _table(_build(image_outputs), "Metric", nth=3)
        assert "Boundary tiles excluded" not in [_label(r[0]) for r in table.rows]

    def test_low_separation_adds_both_notes(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["roi"]["laplacian_sharpness"]["component_separation"] = 0.2
        texts = _texts(_build(image_outputs))
        assert "**Low GMM component separation (FAIL):** Cohen’s d = 0.20" in texts
        assert "**Slide focus verdict (GMM unreliable):** **INSPECT**" in texts

    @pytest.mark.parametrize("status", ["PASS", "FAIL"])
    def test_mask_notes_follow_the_graded_mask_status(
        self, image_outputs: dict[str, Any], status: str
    ) -> None:
        image_outputs["roi"]["tissue_mask_qc"]["status"] = status
        del image_outputs["roi"]["laplacian_sharpness"]
        for key in ("dapi", "boundary", "intrna"):
            image_outputs["intensity"][key]["quality_status"] = "not_available"
        image_outputs["snr"]["components"]["SNR_image_roi_quartile_db"] = {
            "status": "skipped",
            "reason": "too_few_tissue_rois",
        }
        texts = _texts(_build(image_outputs))
        failed = status == "FAIL"
        assert (
            (prose.LAPLACIAN_NO_MASK in texts),
            (prose.LAPLACIAN_MISSING.format(min_coverage="20%") in texts),
            (prose.INTENSITY_ALL_NA_NO_MASK in texts),
            (prose.INTENSITY_ALL_NA in texts),
            (prose.QUARTILE_SKIPPED_NO_MASK in texts),
        ) == (failed, not failed, failed, not failed, failed)

    def test_failed_mask_replaces_mask_figures_with_notes(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["roi"]["tissue_mask_qc"] |= {
            "rois_in_tissue": 0,
            "tissue_mask_generated": False,
            "status": "FAIL",
        }
        blocks = _build(image_outputs)
        texts = _texts(blocks)
        assert "**Tissue mask was not generated**" in texts
        assert "**No tissue mask — focus score analysis is invalid.**" in texts
        assert "**Tissue-mask generation FAILED — sample unusable.**" in texts
        assert _table(blocks, "Metric", nth=4).rows[0][1] == Verdict("fail")

    def test_intensity_table_marks_warn_channels(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["intensity"]["dapi"]["pct_tissue_roi_below_critical"] = 50.0
        image_outputs["intensity"]["dapi"]["quality_status"] = "warn"
        table = _table(_build(image_outputs), "Channel")
        assert table.rows[0][0] == Note(
            "DAPI",
            "**DAPI** intensity is currently **WARN**. 50.0% of tissue tiles are below the "
            "intensity floor. WARN > 40% (advisory; no FAIL tier). Low DAPI undermines "
            "segmentation; review the spatial intensity figure below and the morphology mask in "
            "[Section 2](#sec-2) before treating it as a sample failure.",
            "warn",
        )
        assert table.rows[0][3] == "50"
        assert table.summary_rows == (3,)

    def test_intensity_caveat_names_a_mean_below_the_floor(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["intensity"]["dapi"] |= {
            "mean": 42.0,
            "pct_tissue_roi_below_critical": 5.0,
            "quality_status": "warn",
        }
        note = _table(_build(image_outputs), "Channel").rows[0][0]
        assert isinstance(note, Note)
        assert "Mean intensity 42.0 is below the floor 50." in note.text

    def test_intensity_caveat_without_a_low_mean_names_only_the_tiles(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["intensity"]["dapi"] |= {
            "pct_tissue_roi_below_critical": 50.0,
            "quality_status": "warn",
        }
        note = _table(_build(image_outputs), "Channel").rows[0][0]
        assert isinstance(note, Note)
        assert "Mean intensity" not in note.text

    def test_prose_states_the_tissue_coverage_that_evaluate_applied(
        self, image_outputs: dict[str, Any]
    ) -> None:
        cuts = copy.deepcopy(T)
        cuts["min_tissue_coverage_for_intensity_qc"] = 0.3
        image_outputs["roi"]["morphology"]["min_tissue_coverage_for_qc"] = 0.3
        image_outputs["roi"]["morphology"]["usable_tissue_frac"] = 0.1
        blocks = _build(image_outputs, cuts)
        usable = _row(_table(blocks, "Metric"), "Usable tissue")[0]
        assert isinstance(usable, Note)
        texts = _texts(blocks) + usable.text
        phrases = (
            "(≥ 30% tissue coverage)",
            "(those at least 30% covered by DAPI tissue)",
            "(those at least 30% covered by the DAPI nuclei mask)",
        )
        assert ([p for p in phrases if p not in texts], "20%" in texts) == ([], False)

    def test_missing_values_print_their_placeholder_texts(
        self, image_outputs: dict[str, Any]
    ) -> None:
        roi = image_outputs["roi"]
        del roi["morphology"]["edge_zone_frac"]
        roi["laplacian_sharpness"]["focus_lap_spearman_corr"] = None
        roi["segmentation_software"] = None
        blocks = _build(image_outputs)
        metadata = next(
            t for t in _walk(blocks) if isinstance(t, Table) and t.rows[0][0] == "Report generated"
        )
        cells = (
            _label(_row(_table(blocks, "Metric"), "Edge-zone burden")[0]),
            _row(_table(blocks, "Metric"), "Edge-zone burden")[2],
            _row(_table(blocks, "Metric", nth=3), "Focus-Laplacian correlation (Spearman)")[2],
            _row(metadata, "Segmentation software")[1],
        )
        assert cells == ("Edge-zone burden", "not available", "N/A", "—")

    def test_the_uniform_slide_note_quotes_the_cv_cut(
        self, image_outputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(report_module, "UNIFORM_CV", 0.25)
        image_outputs["roi"]["laplacian_sharpness"]["focus_lap_corr_status"] = "uniform"
        table = _table(_build(image_outputs), "Metric", nth=3)
        row = _row(table, "Focus-Laplacian correlation (Spearman)")
        assert row[3] == "skipped (both metrics have CV < 0.25)"

    def test_the_snr_heatmap_text_quotes_the_colour_scales(
        self, image_outputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(report_module, "SNR_NEG_FRACTION_VMAX", 0.5)
        monkeypatch.setattr(report_module, "SNR_RATIO_VMAX", 100.0)
        text = _texts(_build(image_outputs))
        assert "fixed colorbars (left 0–50%; right 1×–100× log)" in text

    def test_snr_rows_name_methods_and_overall(self, image_outputs: dict[str, Any]) -> None:
        table = _table(_build(image_outputs), "Metric", nth=5)
        assert [_label(r[0]) for r in table.rows] == [
            "Image SNR (tile quartile, dB)",
            "Image SNR (Otsu split)",
            "Transcript SNR (per tile)",
            "Negative-control spatial uniformity",
            "Overall",
        ]
        assert table.rows[3][2] == "Quadrant variance + Moran's I"
        method = table.rows[3][3]
        assert isinstance(method, str)
        assert method.endswith("(skipped (Moran disabled; quadrant summary only))")
        assert table.summary_rows == (4,)

    def test_neg_spatial_part_without_a_verdict_is_not_computed(
        self, image_outputs: dict[str, Any]
    ) -> None:
        # The shape evaluate writes when fewer than 2 quadrants have tiles and Moran is off.
        part = image_outputs["snr"]["components"]["SNR_roi_neg_spatial"]
        del part["verdict"]
        reason = "fewer than 2 quadrants have tiles, and no Moran's I value"
        part |= {"quadrant_verdict": "NOT_COMPUTED", "quadrant_spread_index": None}
        part["reason"] = reason
        row = _row(
            _table(_build(image_outputs), "Metric", nth=5), "Negative-control spatial uniformity"
        )
        assert isinstance(row[3], str)
        assert (row[1], row[3].endswith(f"({reason})")) == (Verdict("not_computed"), True)

    def test_prose_quotes_the_threshold_file(self, image_outputs: dict[str, Any]) -> None:
        cuts = copy.deepcopy(T)
        cuts["snr"]["neg_spatial"]["quadrant_spread_warn"] = 0.7
        cuts["slide_level"]["cluster_zone_fail"] = 0.2
        texts = _texts(_build(image_outputs, cuts))
        assert "Defaults: WARN > 0.7, FAIL > 1.0." in texts
        assert "Threshold: FAIL > 20%." in texts


class TestCellSection:
    def test_cell_rows_show_shares_and_columns(self, image_outputs: dict[str, Any]) -> None:
        table = _table(_build(image_outputs), "Metric", nth=6)
        assert table.rows[0] == (
            "Percentage of cells with low nuclear texture",
            "1.00% (10/1,000)",
            Verdict("pass"),
            Text("`is_low_nuclear_texture`"),
        )
        assert table.rows[4][1:3] == ("10.00% (100/1,000)", Verdict("pass"))

    def test_cluster_table_orders_by_size_and_flags_outliers(
        self, image_outputs: dict[str, Any]
    ) -> None:
        image_outputs["cells"]["cluster_ccfs_outliers"] = {
            "2": {"n_cells": 400, "pct_low_texture": 50.0}
        }
        blocks = _build(image_outputs)
        table = _table(blocks, "Cluster")
        assert [_label(r[0]) for r in table.rows] == ["C1", "C2"]
        assert table.rows[1][6] == Verdict("warn")
        outlier = table.rows[1][0]
        assert isinstance(outlier, Note)
        assert "Cluster outlier: low nuclear texture." in outlier.text
        bias = _table(blocks, "Metric", nth=8)
        assert bias.rows[1][1:3] == ("C2 (50% low-texture, n=400)", Verdict("warn"))

    def test_no_cell_segmentation_leaves_one_line(self, image_outputs: dict[str, Any]) -> None:
        image_outputs["cells"] = None
        blocks = _build(image_outputs)
        section = next(b for b in blocks if isinstance(b, Section) and b.anchor == "sec-4")
        assert [type(b) for b in section.blocks] == [Text, Text]


class TestReport:
    @pytest.fixture
    def outdir(self, tmp_path: Path, image_outputs: dict[str, Any]) -> Path:
        (tmp_path / "roi_qc_metrics.json").write_text(json.dumps(image_outputs["roi"]))
        (tmp_path / "intensity_assessment.json").write_text(json.dumps(image_outputs["intensity"]))
        (tmp_path / "image_qc_metrics.json").write_text(json.dumps(image_outputs["cells"]))
        (tmp_path / "figures").mkdir()
        for i, name in enumerate(FIGURES):
            (tmp_path / "figures" / f"{name}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([i]))
        write_grading(tmp_path, read_imageqc_thresholds(), "s1", cells=True)
        write_versions(tmp_path, VERSIONS_STEP, VERSIONED_DISTRIBUTIONS)
        write_manifest(
            tmp_path,
            IMAGEQC_MANIFEST_FILE,
            IMAGEQC_OUTPUT_FILES,
            IMAGEQC_OUTPUT_DIRS,
            full_outputs=False,
        )
        return tmp_path

    def test_report_shows_no_absolute_output_path(self, outdir: Path) -> None:
        html = report(outdir).read_text(encoding="utf-8")
        assert str(outdir) not in html
        assert f"<code>{outdir.name}</code>" in html

    def test_source_date_epoch_fixes_the_report_time(
        self, outdir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
        first = report(outdir).read_bytes()
        assert report(outdir).read_bytes() == first
        assert "1970-01-01" in first.decode("utf-8")

    def test_report_embeds_every_figure_byte_for_byte(self, outdir: Path) -> None:
        path = report(outdir, outdir / "bundle_y")
        html = path.read_text(encoding="utf-8")
        assert path == outdir / REPORT_FILE
        for name in FIGURES:
            data = base64.b64encode((outdir / "figures" / f"{name}.png").read_bytes()).decode()
            assert f'src="data:image/png;base64,{data}" alt="figures/{name}.png"' in html
        assert "<dt>Sample ID:</dt><dd>s1</dd>" in html

    def test_figures_are_in_report_order(self, outdir: Path) -> None:
        manifest = read_manifest(outdir, IMAGEQC_MANIFEST_FILE)
        assert manifest is not None
        outputs = load_outputs(outdir)
        blocks = build(
            outputs, outdir, PIXEL_SIZE_UM, "s", None, "o", TIME, VERSIONS, manifest.files
        )
        assert [b.alt for b in _walk(blocks) if isinstance(b, Figure)] == [
            f"figures/{n}.png" for n in FIGURES
        ]

    def test_band_width_comes_from_the_bundle_pixel_size(
        self, outdir: Path, tmp_path: Path
    ) -> None:
        html = report(outdir, _bundle(tmp_path, 0.5)).read_text(encoding="utf-8")
        assert "within ~100.0 µm of the outer tissue boundary" in html
        assert "<td>Tile size (µm)</td><td>17.5</td>" in html

    def test_bundle_without_a_pixel_size_leaves_sizes_unknown(
        self, outdir: Path, tmp_path: Path
    ) -> None:
        html = report(outdir, _bundle(tmp_path, None)).read_text(encoding="utf-8")
        assert "within ~— µm of the outer tissue boundary" in html
        assert "<td>Tile size (µm)</td><td>—</td>" in html

    def test_failed_analysis_renders_a_banner_and_the_default_band(
        self, outdir: Path, tmp_path: Path
    ) -> None:
        write_failure_status(outdir, read_imageqc_thresholds(), "s7", 3)
        html = report(outdir, _bundle(tmp_path, 0.2125)).read_text(encoding="utf-8")
        assert "<h2>⚠ Image QC FAILED — s7</h2>" in html
        assert "(exit code 3)" in html
        assert "within ~42.5 µm of the outer tissue boundary" in html

    def test_report_names_the_bundle_not_its_path(self, outdir: Path, tmp_path: Path) -> None:
        bundle = _bundle(tmp_path, 0.2125)
        html = report(outdir, bundle).read_text(encoding="utf-8")
        assert (str(bundle) in html, "<code>bundle_y</code>" in html) == (False, True)

    def test_sample_id_defaults_to_the_one_evaluate_recorded(self, outdir: Path) -> None:
        html = report(outdir, full_outputs=True).read_text(encoding="utf-8")
        general = (outdir / file_names("imageqc")[0]).read_text(encoding="utf-8")
        assert ("<dt>Sample ID:</dt><dd>s1</dd>" in html, "\ns1\t" in general) == (True, True)

    def test_a_failed_run_states_the_coverage_cut_of_its_threshold_file(
        self, outdir: Path, tmp_path: Path
    ) -> None:
        packaged = (files("savier") / "data" / "imageqc_thresholds.yaml").read_text()
        custom = tmp_path / "custom.yaml"
        custom.write_text(
            packaged.replace(
                "min_tissue_coverage_for_intensity_qc: 0.2",
                "min_tissue_coverage_for_intensity_qc: 0.35",
            )
        )
        write_failure_status(outdir, read_imageqc_thresholds(custom), "s7", 3)
        html = report(outdir).read_text(encoding="utf-8")
        assert "those at least 35% covered by DAPI tissue" in html
        assert "those at least 20% covered" not in html

    def test_the_report_shows_the_versions_that_evaluate_recorded(self, outdir: Path) -> None:
        # The versions recorded at analysis time, not those of the rendering environment.
        (outdir / VERSIONS_FILE).write_text(f"{VERSIONS_STEP}:\n  savier: 9.9.9\n  numpy: 0.0.1\n")
        html = report(outdir).read_text(encoding="utf-8")
        assert "savier=9.9.9; numpy=0.0.1" in html

    def test_outputs_without_a_versions_file_raise(self, outdir: Path) -> None:
        (outdir / VERSIONS_FILE).unlink()
        with pytest.raises(SavierError, match=f"{VERSIONS_FILE} is missing"):
            report(outdir)

    def test_a_grading_block_of_another_schema_raises(self, outdir: Path) -> None:
        roi = json.loads((outdir / ROI_METRICS_FILE).read_text())
        roi["grading"]["schema_version"] = 999
        (outdir / ROI_METRICS_FILE).write_text(json.dumps(roi))
        with pytest.raises(SavierError, match=f"{ROI_METRICS_FILE}: .*schema_version 999"):
            report(outdir)
        assert not (outdir / REPORT_FILE).exists()

    def test_a_failure_status_of_another_schema_raises(self, outdir: Path) -> None:
        write_failure_status(outdir, read_imageqc_thresholds(), "s7", 3)
        status = json.loads((outdir / STATUS_FILE).read_text())
        status["grading"]["schema_version"] = 999
        (outdir / STATUS_FILE).write_text(json.dumps(status))
        with pytest.raises(SavierError, match=f"{STATUS_FILE}: .*schema_version 999"):
            report(outdir)

    def test_no_sample_id_anywhere_raises(self, outdir: Path) -> None:
        (outdir / "image_qc_status.json").write_text(json.dumps({"status": "ok"}))
        with pytest.raises(SavierError, match="No sample id"):
            report(outdir)

    def test_report_reads_the_report_time_once(
        self, outdir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []

        def once() -> datetime:
            calls.append(1)
            return TIME

        monkeypatch.setattr("savier.imageqc.report.report_time", once)
        html = report(outdir).read_text(encoding="utf-8")
        assert (len(calls), "2026-01-01 00:00 UTC" in html) == (1, True)

    def test_header_and_metadata_state_the_report_time_in_utc(
        self, outdir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pacific = timezone(timedelta(hours=-8), "PST")
        late = datetime(2026, 11, 19, 23, 0, tzinfo=pacific)
        monkeypatch.setattr("savier.imageqc.report.report_time", lambda: late)
        html = report(outdir).read_text(encoding="utf-8")
        stamps = ("<dd>2026-11-20</dd>" in html, "<td>2026-11-20 07:00 UTC</td>" in html)
        assert (stamps, "PST" in html) == ((True, True), False)

    def test_review_texts_are_formatted_from_the_recorded_values(self, outdir: Path) -> None:
        roi = json.loads((outdir / "roi_qc_metrics.json").read_text())
        roi["morphology"]["min_tissue_coverage_for_qc"] = 0.3
        roi["grading"]["cuts"]["min_tissue_coverage"] = 0.3
        (outdir / "roi_qc_metrics.json").write_text(json.dumps(roi))
        html = report(outdir).read_text(encoding="utf-8")
        phrases = (
            "(tile coverage ≥ 0.3)",  # S4_2_EXPLAIN
            "(<code>roi_tissue_coverage</code> &lt; 0.5)",
            "across the tiles with more than 50% tissue coverage",
            "nor at a DAPI intensity below 50",
            "above 0 and below 30% count as blurry",
        )
        assert [p for p in phrases if p not in html] == []

    def test_failed_analysis_states_the_minimum_coverage(self, outdir: Path) -> None:
        write_failure_status(outdir, read_imageqc_thresholds(), "s7", 3)
        html = report(outdir).read_text(encoding="utf-8")
        phrases = ("(≥ 20% tissue coverage)", "(those at least 20% covered by DAPI tissue)")
        assert ([p for p in phrases if p not in html], "N/A covered" in html) == ([], False)

    def test_failed_analysis_has_no_intensity_table(self, outdir: Path) -> None:
        write_failure_status(outdir, read_imageqc_thresholds(), "s7", 3)
        outputs = load_outputs(outdir)
        blocks = build(outputs, outdir, PIXEL_SIZE_UM, "s7", None, "o", TIME, VERSIONS, frozenset())
        assert prose.INTENSITY_NOT_AVAILABLE in _texts(blocks)

    def test_failed_analysis_without_a_grading_shows_only_the_note(self, outdir: Path) -> None:
        (outdir / "image_qc_status.json").write_text(json.dumps({"status": "failed"}))
        html = report(outdir, sample_id="s7").read_text(encoding="utf-8")
        assert "<h2>⚠ Image QC FAILED — s7</h2>" in html
        assert "1. At-a-glance Sample Health" not in html

    def test_completed_analysis_without_a_grading_raises(
        self, outdir: Path, image_outputs: dict[str, Any]
    ) -> None:
        (outdir / "roi_qc_metrics.json").write_text(json.dumps(image_outputs["roi"]))
        with pytest.raises(KeyError, match="no grading block"):
            report(outdir)


def test_outlier_explanation_states_the_rule_evaluate_applies(
    image_outputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from savier.imageqc import outliers
    from savier.imageqc import report as report_module

    monkeypatch.setattr(report_module, "CLUSTER_OUTLIER_MIN_CELLS", 77)
    text = _texts(_build(image_outputs))
    assert "a cluster with at least 77 cells" in text
    assert f"exceeds {outliers.CLUSTER_OUTLIER_MAD_Z:g}" in text
    assert f"at least {outliers.CLUSTER_OUTLIER_FLOOR_PCT:g}%" in text
    assert "max(2×" not in text


def test_slide_snr_rows_show_their_verdicts(image_outputs: dict[str, Any]) -> None:
    image_outputs["snr"]["components"]["SNR_slide_plummer"] = {
        "status": "ok",
        "snr": 0.11,
        "verdict": "WARN",
    }
    image_outputs["snr"]["components"]["SNR_slide_spatialqm"] = {
        "status": "ok",
        "pct_genes_above_neg": 96.0,
        "verdict": "PASS",
    }
    table = _table(_build(image_outputs), "Metric", nth=6)
    assert table.rows == (
        (
            "Slide SNR (pooled-mean log ratio)",
            Verdict("warn"),
            "0.110",
            "PASS >= 0.12; WARN 0.1-0.12; FAIL < 0.1",
        ),
        (
            "Genes above negative controls (SpatialQM)",
            Verdict("pass"),
            "96.0%",
            "PASS >= 45%; WARN 35-45%; FAIL < 35%",
        ),
    )


def test_no_slide_snr_leaves_no_slide_table(image_outputs: dict[str, Any]) -> None:
    headings = [b.text for b in _walk(_build(image_outputs)) if isinstance(b, Heading)]
    assert "Slide-level SNR" not in headings


class TestManifestRule:
    """The report embeds what the run's manifest lists, and only that."""

    @pytest.fixture
    def outdir(self, tmp_path: Path, image_outputs: dict[str, Any]) -> Path:
        (tmp_path / "roi_qc_metrics.json").write_text(json.dumps(image_outputs["roi"]))
        (tmp_path / "image_qc_metrics.json").write_text(json.dumps(image_outputs["cells"]))
        (tmp_path / "figures").mkdir()
        for name in FIGURES:
            (tmp_path / "figures" / f"{name}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        write_grading(tmp_path, read_imageqc_thresholds(), "s1", cells=True)
        write_versions(tmp_path, VERSIONS_STEP, VERSIONED_DISTRIBUTIONS)
        return tmp_path

    def test_a_finished_run_without_a_manifest_raises(self, outdir: Path) -> None:
        with pytest.raises(SavierError, match=f"{IMAGEQC_MANIFEST_FILE} is missing"):
            report(outdir)

    def test_a_listed_figure_that_is_missing_raises(self, outdir: Path) -> None:
        write_manifest(
            outdir,
            IMAGEQC_MANIFEST_FILE,
            IMAGEQC_OUTPUT_FILES,
            IMAGEQC_OUTPUT_DIRS,
            full_outputs=False,
        )
        (outdir / "figures" / "snr_heatmap.png").unlink()
        with pytest.raises(SavierError, match="snr_heatmap.png: the run's manifest lists"):
            report(outdir)

    def test_a_figure_the_run_did_not_draw_says_so(self, outdir: Path) -> None:
        (outdir / "figures" / "snr_heatmap.png").unlink()
        write_manifest(
            outdir,
            IMAGEQC_MANIFEST_FILE,
            IMAGEQC_OUTPUT_FILES,
            IMAGEQC_OUTPUT_DIRS,
            full_outputs=False,
        )
        html = report(outdir).read_text(encoding="utf-8")
        assert "Figure not drawn in this run:</em> <code>figures/snr_heatmap.png</code>" in html

    def test_only_a_full_run_report_writes_the_multiqc_files(self, outdir: Path) -> None:
        write_manifest(
            outdir,
            IMAGEQC_MANIFEST_FILE,
            IMAGEQC_OUTPUT_FILES,
            IMAGEQC_OUTPUT_DIRS,
            full_outputs=False,
        )
        report(outdir)
        default = [name for name in file_names("imageqc") if (outdir / name).exists()]
        report(outdir, full_outputs=True)
        full = [name for name in file_names("imageqc") if (outdir / name).exists()]
        assert (default, full) == ([], list(file_names("imageqc")))

    def test_a_default_report_after_a_full_one_leaves_no_multiqc_file(self, outdir: Path) -> None:
        write_manifest(
            outdir,
            IMAGEQC_MANIFEST_FILE,
            IMAGEQC_OUTPUT_FILES,
            IMAGEQC_OUTPUT_DIRS,
            full_outputs=False,
        )
        report(outdir, full_outputs=True)
        report(outdir)
        assert sorted(outdir.glob("*_mqc.*")) == []


def test_the_report_embeds_exactly_the_expected_figures() -> None:
    import ast

    from savier.imageqc import report as report_module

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
