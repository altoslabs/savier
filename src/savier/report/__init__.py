"""Self-contained HTML reports built from a list of blocks.

Build the report in Python and pass it to :func:`render`::

    from savier.report import Figure, Section, Table, Text, Verdict, render

    render(
        "Image QC",
        [
            Section("Summary", [Table(["Metric", "Status"], [["Focus", Verdict("warn")]])]),
            Section("Figures", [Text("See **Figure 1**."), Figure(png_path, "Figure 1")]),
        ],
        out_dir / "report.html",
        metadata={"Sample": "sample_1"},
        toc_depth=1,
    )
"""

from savier.report.blocks import (
    CALLOUT_KINDS,
    NOTE_KINDS,
    VERDICTS,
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
)
from savier.report.page import check_grading_schema, footer, report_sample_id, write_report
from savier.report.render import render, report_time

__all__ = [
    "CALLOUT_KINDS",
    "NOTE_KINDS",
    "VERDICTS",
    "Block",
    "Callout",
    "Code",
    "Figure",
    "Heading",
    "Note",
    "Section",
    "Table",
    "Tabs",
    "Text",
    "Verdict",
    "check_grading_schema",
    "footer",
    "render",
    "report_sample_id",
    "report_time",
    "write_report",
]
