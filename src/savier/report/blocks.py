"""Report building blocks.

A report is a list of blocks. Each block is an immutable value that the renderer draws
with one template macro. All text and numbers are printed exactly as given, so format
numbers before you put them in a block.

A table cell is either a plain value, printed with ``str()``, or a block. Use
:class:`Text` for links or code in a cell, :class:`Verdict` for a coloured status, and
:class:`Note` for a label that opens an explanation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

VERDICTS = ("pass", "warn", "fail", "not_available", "not_computed")
CALLOUT_KINDS = (*VERDICTS, "note", "tip")
NOTE_KINDS = ("note", "warn", "fail")


def _require(value: str, allowed: tuple[str, ...], what: str) -> None:
    if value not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {value!r}")


def _require_anchor(anchor: str) -> None:
    if anchor and not re.fullmatch(r"[\w.:-]+", anchor):
        raise ValueError(f"Anchor must be letters, digits, '_', '.', ':' or '-', got {anchor!r}")


@dataclass(frozen=True)
class Heading:
    """A heading at ``level`` 1-6 that does not open a table-of-contents entry.

    A non-empty ``anchor`` makes the heading a link target (``#anchor``).
    """

    text: str
    level: int = 3
    anchor: str = ""

    def __post_init__(self) -> None:
        if not 1 <= self.level <= 6:
            raise ValueError(f"Heading level must be 1-6, got {self.level}")
        _require_anchor(self.anchor)


@dataclass(frozen=True)
class Text:
    """Prose in a small safe markup.

    Blank lines separate paragraphs. Lines that start with ``- `` form a bullet list, and
    ``  - `` (indented) under a bullet forms a second level. Lines that start with ``>``
    form a quote, which can hold the same markup. A line that ends with ``\\`` ends with a
    line break instead of a space. Inline: ``**bold**``, ``*italic*``,
    ```code```, and ``[label](target)`` where the target starts with ``#``, ``http://``
    or ``https://``. All other text is escaped.
    """

    text: str


@dataclass(frozen=True)
class Code:
    """Preformatted text, shown in a monospace font with its line breaks kept."""

    text: str


@dataclass(frozen=True)
class Figure:
    """A PNG file embedded byte-for-byte in the page.

    ``width_percent`` limits the drawn width to that share of the page width. ``alt`` is
    the image's alternative text; without it the caption, or else the file name, is used.
    """

    path: Path
    caption: str | None = None
    width_percent: int | None = None
    alt: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if self.path.suffix.lower() != ".png":
            raise ValueError(f"Figure must be a .png file, got {self.path}")
        if self.width_percent is not None and not 1 <= self.width_percent <= 100:
            raise ValueError(f"width_percent must be 1-100, got {self.width_percent}")


@dataclass(frozen=True)
class Verdict:
    """A coloured status badge.

    The verdict is ``pass``, ``warn``, ``fail``, ``not_available`` or ``not_computed``.
    """

    verdict: str

    def __post_init__(self) -> None:
        _require(self.verdict, VERDICTS, "Verdict")


@dataclass(frozen=True)
class Note:
    """A label with a coloured chip that opens an explanation in :class:`Text` markup.

    ``kind`` (``note``, ``warn`` or ``fail``) sets the chip colour and icon. In print the
    explanation is always shown.
    """

    label: str
    text: str
    kind: str = "note"

    def __post_init__(self) -> None:
        _require(self.kind, NOTE_KINDS, "Note kind")


@dataclass(frozen=True)
class Table:
    """A table of cells.

    With ``columns=()`` the table has no header row. Rows whose index is in
    ``summary_rows`` are drawn bold below a divider.
    """

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    caption: str | None = None
    summary_rows: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "rows", tuple(tuple(row) for row in self.rows))
        object.__setattr__(self, "summary_rows", tuple(self.summary_rows))
        width = len(self.columns) if self.columns else len(self.rows[0]) if self.rows else 0
        for row in self.rows:
            if len(row) != width:
                raise ValueError(f"Row {row!r} has {len(row)} cells, expected {width}")
        for index in self.summary_rows:
            if not 0 <= index < len(self.rows):
                raise ValueError(f"Summary row {index} is outside the {len(self.rows)} rows")


@dataclass(frozen=True)
class Callout:
    """A coloured box of :class:`Text` markup.

    ``kind`` is one of :data:`VERDICTS`, ``note`` or ``tip``; a verdict kind shows its
    badge after the title. With ``collapsed=True`` the
    box shows only its title until it is opened; in print the body is always shown.
    """

    kind: str
    text: str
    title: str | None = None
    collapsed: bool = False

    def __post_init__(self) -> None:
        _require(self.kind, CALLOUT_KINDS, "Callout kind")
        if self.collapsed and self.title is None:
            raise ValueError("A collapsed Callout needs a title")


@dataclass(frozen=True)
class Tabs:
    """Panels of blocks, one visible at a time, chosen by ``label``.

    ``panels`` is a sequence of ``(label, blocks)``. In print every panel is shown under
    its label.
    """

    panels: tuple[tuple[str, tuple[Block, ...]], ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "panels", tuple((label, tuple(blocks)) for label, blocks in self.panels)
        )
        if not self.panels:
            raise ValueError("Tabs needs at least one panel")


@dataclass(frozen=True)
class Section:
    """A titled group of blocks that gets a table-of-contents entry.

    Nested sections become nested entries. ``anchor`` is the link target
    (``#anchor``); when it is empty, a slug of the title is used.
    """

    title: str
    blocks: Sequence[Block] = field(default_factory=tuple)
    anchor: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(self.blocks))
        if not self.anchor:
            slug = re.sub(r"[^a-z0-9]+", "-", self.title.lower()).strip("-")
            object.__setattr__(self, "anchor", slug)
        if not self.anchor:
            raise ValueError(f"Section {self.title!r} needs an anchor")
        _require_anchor(self.anchor)


Block = Heading | Text | Code | Figure | Verdict | Note | Table | Callout | Tabs | Section
