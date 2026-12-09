"""Blocks that both QC reports build the same way: section links, collapsed callouts and the
texts of a cell without a value."""

from __future__ import annotations

from savier.report.blocks import Callout, Text

__all__ = [
    "DASH",
    "NA",
    "NOT_AVAILABLE_TEXT",
    "explanation_callout",
    "interpretation_callout",
    "section_link",
]

#: A table cell that no value applies to, and the per-cell and cluster cells.
DASH = "—"
#: A focus, intensity, p99 or signal-to-noise value that the outputs do not hold.
NA = "N/A"
#: A morphology share, the tiles in focus or the focus score median that the outputs do not
#: hold.
NOT_AVAILABLE_TEXT = "not available"


def section_link(anchor: str) -> Text:
    """A link to the section with *anchor* (``sec-2-1``), labelled "Section 2.1"."""
    label = "Section " + anchor.removeprefix("sec-").replace("-", ".")
    return Text(f"[{label}](#{anchor})")


def explanation_callout(title: str, text: str) -> Callout:
    """A collapsed note that explains a metric."""
    return Callout("note", text, title=title, collapsed=True)


def interpretation_callout(title: str, text: str) -> Callout:
    """A collapsed tip that helps to read a metric."""
    return Callout("tip", text, title=title, collapsed=True)
