"""Render a list of report blocks to one self-contained HTML file."""

from __future__ import annotations

import base64
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape

from savier.report.blocks import (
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
from savier.writing import write_text

TEMPLATE_NAME = "template.html.j2"

_TYPE_NAMES: dict[type, str] = {
    Heading: "heading",
    Text: "text",
    Code: "code",
    Figure: "figure",
    Verdict: "verdict",
    Note: "note",
    Table: "table",
    Callout: "callout",
    Tabs: "tabs",
    Section: "section",
}

_VERDICT_LABELS = {
    "pass": "PASS",
    "warn": "WARN",
    "fail": "FAIL",
    "not_available": "N/A",
    "not_computed": "NOT_COMPUTED",
}

# Applied in order to text that is already HTML-escaped, so each pattern only adds tags.
_INLINE_RULES = (
    (re.compile(r"`([^`]+)`"), r"<code>\1</code>"),
    (re.compile(r"\*\*(.+?)\*\*"), r"<strong>\1</strong>"),
    (re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])"), r"<em>\1</em>"),
    (re.compile(r"\[([^\]]+)\]\((#[\w.:-]+|https?://[^\s)]+)\)"), r'<a href="\2">\1</a>'),
)
_QUOTE_MARK = re.compile(r"^\s*> ?")


def _inline(line: str) -> str:
    html = str(escape(line))
    for pattern, replacement in _INLINE_RULES:
        html = pattern.sub(replacement, html)
    return html


def _line_kind(line: str) -> str:
    stripped = line.strip()
    if not stripped:
        return "blank"
    if stripped.startswith(">"):
        return "quote"
    return "bullet" if stripped.startswith("- ") else "paragraph"


def _paragraph(lines: Iterable[str]) -> str:
    # Source lines join with a space, or with a line break after a trailing backslash.
    html = ""
    for line in (line.strip() for line in lines):
        html += _inline(line[:-1]) + "<br>" if line.endswith("\\") else _inline(line) + " "
    return html.rstrip(" ")


def _bullets(lines: Iterable[str]) -> str:
    # An indented bullet becomes a child of the closest unindented bullet above it. Items
    # are separated by a line break.
    items: list[tuple[str, list[str]]] = []
    for line in lines:
        item = _inline(line.strip()[2:])
        if line[0].isspace():
            if not items:
                raise ValueError(f"Indented bullet has no parent bullet: {line!r}")
            items[-1][1].append(item)
        else:
            items.append((item, []))
    html = []
    for item, children in items:
        nested = "\n".join(f"<li>{child}</li>" for child in children)
        html.append(f"<li>{item}<ul>{nested}</ul></li>" if children else f"<li>{item}</li>")
    return "<ul>" + "\n".join(html) + "</ul>"


def markup(text: str) -> Markup:
    """Convert :class:`~savier.report.blocks.Text` markup to escaped HTML."""
    parts = []
    for kind, group in groupby(text.splitlines(), key=_line_kind):
        lines = list(group)
        if kind == "bullet":
            parts.append(_bullets(lines))
        elif kind == "quote":
            inner = "\n".join(_QUOTE_MARK.sub("", line) for line in lines)
            parts.append(f"<blockquote>{markup(inner)}</blockquote>")
        elif kind == "paragraph":
            parts.append(f"<p>{_paragraph(lines)}</p>")
    return Markup("\n".join(parts))


def png_data_uri(path: Path) -> str:
    """Return the file's bytes as a ``data:image/png;base64,`` URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _is_block(value: object) -> bool:
    return type(value) in _TYPE_NAMES


def _sections(blocks: Sequence[Block]) -> list[Section]:
    return [block for block in blocks if isinstance(block, Section)]


def _children(block: object) -> list[object]:
    if isinstance(block, Section):
        return list(block.blocks)
    if isinstance(block, Tabs):
        return [child for _, panel in block.panels for child in panel]
    if isinstance(block, Table):
        return [cell for row in block.rows for cell in row if _is_block(cell)]
    return []


def _check(blocks: Iterable[object], anchors: set[str]) -> None:
    # Walks the whole tree, cells and tab panels included, before anything is drawn.
    for block in blocks:
        if not _is_block(block):
            raise TypeError(f"Not a report block: {block!r}")
        if isinstance(block, Section | Heading) and block.anchor:
            if block.anchor in anchors:
                raise ValueError(f"Duplicate anchor {block.anchor!r}")
            anchors.add(block.anchor)
        _check(_children(block), anchors)


def _environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["block_type"] = lambda block: _TYPE_NAMES[type(block)]
    env.filters["is_block"] = _is_block
    env.filters["markup"] = markup
    env.filters["png_data_uri"] = png_data_uri
    env.filters["sections"] = _sections
    env.filters["verdict_label"] = _VERDICT_LABELS.__getitem__
    env.globals["VERDICTS"] = VERDICTS
    return env


def report_time() -> datetime:
    """The time a report states: ``SOURCE_DATE_EPOCH`` in UTC when it is set, else now.

    Raises:
        ValueError: If ``SOURCE_DATE_EPOCH`` is not an integer number of seconds.
    """
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is None:
        return datetime.now().astimezone()
    try:
        seconds = int(epoch)
    except ValueError as error:
        raise ValueError(
            f"SOURCE_DATE_EPOCH must be an integer number of seconds, got {epoch!r}"
        ) from error
    return datetime.fromtimestamp(seconds, UTC)


def render(
    title: str,
    blocks: Sequence[Block],
    out_html: Path,
    metadata: Mapping[str, object] | None = None,
    *,
    toc_depth: int,
) -> Path:
    """Write ``blocks`` as one HTML page to ``out_html`` and return that path.

    ``metadata`` is printed as key/value pairs under the title. Every value is printed
    with ``str()``. The table of contents lists sections down to ``toc_depth`` levels
    of nesting (1: the top-level sections only). Raises ``FileNotFoundError`` for a
    missing figure, ``TypeError`` for an object that is not a block, and ``ValueError``
    for two sections or headings with one anchor.
    """
    blocks = tuple(blocks)
    _check(blocks, set())
    html = (
        _environment()
        .get_template(TEMPLATE_NAME)
        .render(title=title, blocks=blocks, metadata=dict(metadata or {}), toc_depth=toc_depth)
    )
    out_html = Path(out_html)
    write_text(out_html, html)
    return out_html
