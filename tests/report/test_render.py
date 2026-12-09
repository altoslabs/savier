"""Tests for the block-based HTML report renderer."""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from savier.report import (
    Block,
    Callout,
    Code,
    Figure,
    Heading,
    Note,
    Section,
    Table,
    Tabs,
    Text,
    Verdict,
    render,
    report_time,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DATA_URI = re.compile(r'src="data:image/png;base64,([A-Za-z0-9+/=]+)"')


@pytest.fixture
def png_file(tmp_path: Path) -> Path:
    """A PNG-named file whose bytes cover every byte value."""
    path = tmp_path / "plot.png"
    path.write_bytes(PNG_SIGNATURE + bytes(range(256)) * 3)
    return path


def _html(
    tmp_path: Path, blocks: Sequence[Block], metadata: Mapping[str, object] | None = None
) -> str:
    out = render("Report", blocks, tmp_path / "report.html", metadata=metadata, toc_depth=6)
    return out.read_text(encoding="utf-8")


def _embedded_images(html: str) -> list[bytes]:
    return [base64.b64decode(payload) for payload in DATA_URI.findall(html)]


class TestBlocksRender:
    def test_render_writes_and_returns_the_output_path(self, tmp_path: Path) -> None:
        out = render("Title", [Text("x")], tmp_path / "r.html", toc_depth=6)
        assert out == tmp_path / "r.html"
        assert out.read_text(encoding="utf-8").startswith("<!doctype html>")

    def test_title_and_metadata_render_in_header(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [], metadata={"Sample": "s1", "Cells": 920})
        assert "<h1>Report</h1>" in html
        assert "<dt>Sample</dt><dd>s1</dd>" in html
        assert "<dt>Cells</dt><dd>920</dd>" in html

    def test_heading_renders_at_its_level(self, tmp_path: Path) -> None:
        assert "<h4>Detail</h4>" in _html(tmp_path, [Heading("Detail", 4)])

    def test_text_renders_paragraphs_bullets_and_inline_markup(self, tmp_path: Path) -> None:
        text = (
            "First line\ncontinues.\n\n- **bold** item\n- *italic* and `code`\n\n"
            "See [Section 2](#sec-2)."
        )
        html = _html(tmp_path, [Text(text)])
        assert "<p>First line continues.</p>" in html
        assert (
            "<ul><li><strong>bold</strong> item</li>\n"
            "<li><em>italic</em> and <code>code</code></li></ul>" in html
        )
        assert '<p>See <a href="#sec-2">Section 2</a>.</p>' in html

    def test_text_leaves_arithmetic_asterisks_alone(self, tmp_path: Path) -> None:
        assert "<p>2 * 3 * 4</p>" in _html(tmp_path, [Text("2 * 3 * 4")])

    def test_text_links_only_anchor_and_http_targets(self, tmp_path: Path) -> None:
        html = _html(
            tmp_path, [Text("[ok](https://example.org/a?b=1&c=2) [bad](javascript:alert(1))")]
        )
        assert '<a href="https://example.org/a?b=1&amp;c=2">ok</a>' in html
        assert "javascript:alert(1)" in html
        assert 'href="javascript' not in html

    def test_figure_embeds_png_bytes_unchanged(self, tmp_path: Path, png_file: Path) -> None:
        html = _html(tmp_path, [Figure(png_file, caption="Figure 1")])
        assert _embedded_images(html) == [png_file.read_bytes()]
        assert "<figcaption>Figure 1</figcaption>" in html

    def test_figure_alt_text_prefers_alt_then_caption_then_file_name(
        self, tmp_path: Path, png_file: Path
    ) -> None:
        html = _html(
            tmp_path,
            [
                Figure(png_file, caption="Cap", alt="figures/plot.png"),
                Figure(png_file, caption="Cap"),
                Figure(png_file),
            ],
        )
        assert re.findall(r'alt="([^"]*)"', html) == ["figures/plot.png", "Cap", "plot.png"]

    def test_missing_png_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            render("R", [Figure(tmp_path / "absent.png")], tmp_path / "r.html", toc_depth=6)
        assert not (tmp_path / "r.html").exists()

    def test_table_renders_columns_and_cells(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Table(("Metric", "Value"), (("Cells", "920"),), caption="Counts")])
        assert "<caption>Counts</caption>" in html
        assert "<th>Metric</th><th>Value</th>" in html
        assert "<tr><td>Cells</td><td>920</td></tr>" in html

    def test_verdict_table_renders_labels_with_verdict_classes(self, tmp_path: Path) -> None:
        rows = [
            ("A", "1", "pass"),
            ("B", "2", "warn"),
            ("C", "3", "fail"),
            ("D", "-", "not_available"),
            ("E", "-", "not_computed"),
        ]
        table = Table(
            ("Category", "Detail", "Status"), tuple((a, b, Verdict(v)) for a, b, v in rows)
        )
        html = _html(tmp_path, [table])
        assert "<th>Category</th><th>Detail</th><th>Status</th>" in html
        for verdict, label in [
            ("pass", "PASS"),
            ("warn", "WARN"),
            ("fail", "FAIL"),
            ("not_available", "N/A"),
            ("not_computed", "NOT_COMPUTED"),
        ]:
            assert f'<span class="badge k-{verdict}">{label}</span>' in html

    def test_callout_renders_kind_title_and_markup(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Callout("fail", "Analysis **failed**.", title="QC FAILED")])
        assert '<div class="callout k-fail">' in html
        assert (
            '<p class="callout-title">QC FAILED <span class="badge k-fail">FAIL</span></p>' in html
        )
        assert "<p>Analysis <strong>failed</strong>.</p>" in html

    def test_callout_without_verdict_kind_has_no_badge(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Callout("tip", "x", title="Help")])
        assert '<p class="callout-title">Help</p>' in html

    def test_collapsed_callout_is_one_details_element(self, tmp_path: Path) -> None:
        html = _html(
            tmp_path, [Callout("note", "Body", title="Metric explanation", collapsed=True)]
        )
        assert (
            '<details class="callout k-note"><summary>Metric explanation</summary>\n'
            "<p>Body</p>\n</details>" in html
        )
        assert html.count("<p>Body</p>") == 1

    def test_code_keeps_line_breaks_and_escapes(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Code("numpy: 2.1\n<tool>: 1.0")])
        assert "<pre><code>numpy: 2.1\n&lt;tool&gt;: 1.0</code></pre>" in html

    def test_heading_anchor_becomes_id(self, tmp_path: Path) -> None:
        assert '<h4 id="sec-4-4-a">4.4.a</h4>' in _html(
            tmp_path, [Heading("4.4.a", 4, "sec-4-4-a")]
        )

    def test_figure_width_limits_drawn_width(self, tmp_path: Path, png_file: Path) -> None:
        assert 'style="max-width: 65%"' in _html(tmp_path, [Figure(png_file, width_percent=65)])

    def test_object_that_is_not_a_block_raises(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="Not a report block"):
            render(
                "R",
                [Section("S", [cast(Block, "plain string")])],
                tmp_path / "r.html",
                toc_depth=6,
            )


class TestEscaping:
    PAYLOAD = "<script>alert('x')</script>"

    def test_script_in_text_is_escaped(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Text(self.PAYLOAD)])
        assert "<script>alert" not in html
        assert "&lt;script&gt;" in html

    def test_script_in_table_cell_is_escaped(self, tmp_path: Path) -> None:
        html = _html(
            tmp_path,
            [
                Table(("c",), ((self.PAYLOAD,),)),
                Table(("c",), ((Note(self.PAYLOAD, "v", "note"),),)),
            ],
        )
        assert "<script>alert" not in html
        assert html.count("&lt;script&gt;") == 2

    def test_script_in_title_metadata_and_section_is_escaped(self, tmp_path: Path) -> None:
        out = render(
            self.PAYLOAD,
            [Section(self.PAYLOAD, [Heading(self.PAYLOAD)])],
            tmp_path / "r.html",
            metadata={self.PAYLOAD: self.PAYLOAD},
            toc_depth=6,
        )
        assert "<script>alert" not in out.read_text(encoding="utf-8")


class TestSections:
    def test_nested_sections_produce_nested_table_of_contents(self, tmp_path: Path) -> None:
        blocks = [
            Section(
                "1. Overview", [Text("a"), Section("1.1 Detail", [Text("b")], anchor="sec-1-1")]
            ),
            Section("2. Focus", [Text("c")], anchor="sec-2"),
        ]
        html = _html(tmp_path, blocks)
        toc = html[html.index('<nav class="toc">') : html.index("</nav>")]
        assert re.search(
            r'<li><a href="#1-overview">1\. Overview</a>\s*<ul>\s*'
            r'<li><a href="#sec-1-1">1\.1 Detail</a>'
            r'\s*</li>\s*</ul>\s*</li>\s*<li><a href="#sec-2">2\. Focus</a>',
            toc,
        )
        assert '<section id="1-overview">\n<h2>1. Overview</h2>' in html
        assert '<section id="sec-1-1">\n<h3>1.1 Detail</h3>' in html

    def test_report_without_sections_has_no_table_of_contents(self, tmp_path: Path) -> None:
        assert '<nav class="toc">' not in _html(tmp_path, [Text("x")])

    def test_duplicate_anchor_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Duplicate"):
            render(
                "R", [Section("A"), Section("B", [Section("A")])], tmp_path / "r.html", toc_depth=6
            )

    def test_heading_anchor_that_repeats_a_section_anchor_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Duplicate"):
            render("R", [Section("A", [Heading("h", 4, "a")])], tmp_path / "r.html", toc_depth=6)


class TestText:
    def test_two_level_bullets_nest(self, tmp_path: Path) -> None:
        text = "- parent **one**\n  - child a\n  - child b\n- parent two"
        assert (
            "<ul><li>parent <strong>one</strong><ul><li>child a</li>\n<li>child b</li></ul></li>\n"
            "<li>parent two</li></ul>" in _html(tmp_path, [Text(text)])
        )

    def test_indented_bullet_without_parent_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no parent"):
            render("R", [Text("  - orphan")], tmp_path / "r.html", toc_depth=6)

    def test_quote_holds_markup_and_bullets(self, tmp_path: Path) -> None:
        text = "> **Note:** tissue mask <missing>\n>\n> - Hole mask: not generated"
        assert (
            "<blockquote><p><strong>Note:</strong> tissue mask &lt;missing&gt;</p>\n"
            "<ul><li>Hole mask: not generated</li></ul></blockquote>"
            in _html(tmp_path, [Text(text)])
        )

    def test_trailing_backslash_breaks_the_line(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Text("edge burden 4 %\\\nhole burden 0 %\nsame a\\ b line")])
        assert "<p>edge burden 4 %<br>hole burden 0 % same a\\ b line</p>" in html


class TestTableCells:
    def test_cells_draw_verdict_note_and_text_blocks(self, tmp_path: Path) -> None:
        rows = (
            (
                Note("Morphology", "Why: **edge** burden.", "warn"),
                Verdict("warn"),
                Text("[2.1](#sec-2-1)"),
            ),
        )
        html = _html(tmp_path, [Table(("Category", "Status", "Links"), rows)])
        assert (
            '<details class="note k-warn">'
            '<summary>Morphology<span class="chip k-warn">⚠▾</span></summary>' in html
        )
        assert '<div class="note-body"><p>Why: <strong>edge</strong> burden.</p></div>' in html
        assert '<span class="badge k-warn">WARN</span>' in html
        assert '<p><a href="#sec-2-1">2.1</a></p>' in html

    def test_note_body_is_written_once(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Table(("c",), ((Note("Label", "Body"),),))])
        assert '<summary>Label<span class="chip k-note">ⓘ▾</span></summary>' in html
        assert html.count("<p>Body</p>") == 1

    def test_print_opens_every_closed_details_element(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Text("x")])
        assert 'addEventListener("beforeprint"' in html
        assert 'querySelectorAll("details:not([open])")' in html

    def test_summary_rows_get_summary_class(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Table(("c",), (("part",), ("Overall",)), summary_rows=(1,))])
        assert '<tr><td>part</td></tr>\n<tr class="summary"><td>Overall</td></tr>' in html

    def test_table_without_columns_has_no_header(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Table((), (("Sample", Text("`s1`")), ("XOA version", "3.0")))])
        assert "<thead>" not in html
        assert "<tr><td>XOA version</td><td>3.0</td></tr>" in html

    def test_non_block_inside_a_cell_is_printed_as_text(self, tmp_path: Path) -> None:
        assert "<td>[1, 2]</td>" in _html(tmp_path, [Table(("c",), (([1, 2],),))])


class TestNoteCells:
    def test_note_turns_label_into_expandable_coloured_by_kind(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Table(("Metric",), ((Note("Focus", "Why: blur.", "fail"),),))])
        assert '<summary>Focus<span class="chip k-fail">✕▾</span></summary>' in html
        assert "<p>Why: blur.</p>" in html

    def test_note_kind_uses_the_neutral_chip(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Table(("Metric",), ((Note("Focus", "Info.", "note"),),))])
        assert '<span class="chip k-note">ⓘ▾</span>' in html


class TestTabs:
    def test_each_panel_gets_a_radio_label_and_print_label(self, tmp_path: Path) -> None:
        html = _html(
            tmp_path, [Tabs((("Linear scale", (Text("lin"),)), ("Log scale", (Text("log"),))))]
        )
        assert (
            '<input type="radio" name="tabs-1" id="tabs-1-1" checked>\n'
            '<label for="tabs-1-1">Linear scale</label>' in html
        )
        assert (
            '<input type="radio" name="tabs-1" id="tabs-1-2">\n'
            '<label for="tabs-1-2">Log scale</label>' in html
        )
        assert (
            '<div class="tab-panel"><p class="print-only print-title">Log scale</p>\n<p>log</p>'
            in html
        )

    def test_nested_and_sibling_tabs_get_distinct_groups(self, tmp_path: Path) -> None:
        inner = Tabs((("i1", (Text("x"),)), ("i2", (Text("y"),))))
        outer = Tabs((("o1", (inner,)), ("o2", (Text("z"),))))
        html = _html(tmp_path, [outer, Tabs((("s", (Text("w"),)),))])
        assert re.findall(r'name="(tabs-\d+)" id="\1-(\d+)"', html) == [
            ("tabs-1", "1"),
            ("tabs-2", "1"),
            ("tabs-2", "2"),
            ("tabs-1", "2"),
            ("tabs-3", "1"),
        ]

    def test_bad_block_inside_a_panel_raises(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="Not a report block"):
            render("R", [Tabs((("a", (cast(Block, "text"),)),))], tmp_path / "r.html", toc_depth=6)

    def test_print_media_shows_every_panel_and_hides_the_tab_controls(self, tmp_path: Path) -> None:
        html = _html(tmp_path, [Text("x")])
        print_css = html[html.index("@media print") : html.index("</style>")]
        assert ".tabs > input, .tabs > label, .chip { display: none; }" in print_css
        assert ".print-only, .tabs > .tab-panel { display: block; }" in print_css


def test_end_to_end_report_from_image_qc_outputs(tmp_path: Path) -> None:
    outdir = tmp_path / "image"
    (outdir / "figures").mkdir(parents=True)
    pngs = []
    for i, name in enumerate(["focus_map", "blur_tiles", "cell_texture"]):
        path = outdir / "figures" / f"{name}.png"
        path.write_bytes(PNG_SIGNATURE + bytes([i]) * 64 + bytes(range(256)))
        pngs.append(path)
    metrics = pd.DataFrame(
        {
            "cell_id": [f"cell-{i}" for i in range(12)],
            "transcript_counts": list(range(100, 112)),
            "cell_area": [40.0 + 0.5 * i for i in range(12)],
            "CCFS_DAPI": [0.1 * i for i in range(12)],
            "is_near_edge": [i % 4 == 0 for i in range(12)],
        }
    )
    columns = ["cell_id", "transcript_counts", "cell_area", "CCFS_DAPI", "is_near_edge"]
    shown = metrics[columns].head(10).copy()
    shown["cell_area"] = shown["cell_area"].map("{:.2f}".format)
    shown["CCFS_DAPI"] = shown["CCFS_DAPI"].map("{:.3f}".format)
    near_edge = f"{metrics['is_near_edge'].mean():.1%}"
    blocks: list[Block] = [
        Callout("note", "**Sample ID:** sample_a"),
        Section(
            "1. At-a-glance Sample Health",
            [
                Callout(
                    "note",
                    "- **Morphology** — edge / hole burden (see [Section 2](#sec-2)).\n"
                    "  - edge burden\n  - hole burden",
                    title="Metric explanation",
                    collapsed=True,
                ),
                Table(
                    ("Category", "Status", "Detail", "Links"),
                    (
                        ("Cells", Verdict("pass"), str(len(metrics)), Text("[Section 2](#sec-2)")),
                        (
                            Note(
                                "Morphology",
                                f"**Morphology** is **WARN**. Why: {near_edge} near edge.",
                                "warn",
                            ),
                            Verdict("warn"),
                            f"{near_edge} of cells near the tissue edge",
                            Text("[Section 2](#sec-2)"),
                        ),
                        ("Overall", Verdict("warn"), "worst of the rows above", ""),
                    ),
                    summary_rows=(2,),
                ),
                Table(
                    ("Metric", "Value", "Status", "Detail"),
                    (
                        ("Cells", str(len(metrics)), Verdict("pass"), "all cells have transcripts"),
                        (
                            Note("Near edge", "Why: **edge** cells.", "warn"),
                            near_edge,
                            Verdict("warn"),
                            "edge burden",
                        ),
                    ),
                ),
                Callout(
                    "warn", "> **Note:** edge cells are flagged, not removed.", title="Edge burden"
                ),
            ],
            anchor="sec-1",
        ),
        Section(
            "2. Cell metrics",
            [
                Table(
                    tuple(shown.columns),
                    tuple(shown.itertuples(index=False, name=None)),
                    caption="First 10 cells",
                ),
                Heading("2.a Figures", 4, anchor="sec-2-a"),
                Tabs(tuple((path.stem, (Figure(path, width_percent=88),)) for path in pngs[:2])),
                Figure(pngs[2], caption=pngs[2].stem, width_percent=65),
            ],
            anchor="sec-2",
        ),
        Section(
            "3. Report metadata",
            [
                Table(
                    (),
                    (
                        ("Bundle", Text(f"`{outdir}`")),
                        ("Versions", Code("savier: test\njinja2: 3.1")),
                    ),
                )
            ],
            anchor="sec-3",
        ),
    ]
    out = render(
        "Image QC: sample",
        blocks,
        tmp_path / "report.html",
        metadata={"Bundle": "sample_a"},
        toc_depth=6,
    )
    html = out.read_text(encoding="utf-8")
    assert _embedded_images(html) == [path.read_bytes() for path in pngs]
    assert f"<td>{shown['cell_id'].iloc[0]}</td>" in html
    assert '<a href="#sec-2">2. Cell metrics</a>' in html
    assert html.count('type="radio" name="tabs-1"') == 2


def test_toc_depth_limits_the_table_of_contents(tmp_path: Path) -> None:
    blocks = [Section("Top", [Section("Inner", [Text("x")])])]
    out = render("T", blocks, tmp_path / "r.html", toc_depth=1)
    nav = out.read_text(encoding="utf-8").split("<nav", 1)[1].split("</nav>", 1)[0]
    assert '<a href="#top">Top</a>' in nav
    assert "Inner" not in nav


class TestReportTime:
    def test_source_date_epoch_is_read_as_utc_seconds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "86400")
        assert report_time() == datetime(1970, 1, 2, tzinfo=UTC)

    def test_a_malformed_source_date_epoch_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "yesterday")
        with pytest.raises(ValueError, match="SOURCE_DATE_EPOCH.*'yesterday'"):
            report_time()

    def test_without_source_date_epoch_it_is_now_with_a_time_zone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
        before = datetime.now(UTC)
        stamp = report_time()
        assert stamp.tzinfo is not None
        assert before <= stamp <= datetime.now(UTC)
