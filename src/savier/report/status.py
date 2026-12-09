"""Table cells and tables for QC verdicts."""

from __future__ import annotations

from collections.abc import Sequence

from savier.report.blocks import Note, Table, Verdict
from savier.verdicts import FAIL, NOT_AVAILABLE, NOT_COMPUTED, PASS, WARN

__all__ = ["caveat", "status_cell", "status_table"]

_BADGES = {
    PASS: "pass",
    WARN: "warn",
    FAIL: "fail",
    NOT_AVAILABLE: "not_available",
    NOT_COMPUTED: "not_computed",
}


def status_cell(status: str) -> Verdict | str:
    """Return a coloured badge for a verdict label, or *status* itself for any other text."""
    return Verdict(_BADGES[status]) if status in _BADGES else status


def caveat(label: str, status: str, body: str) -> Note | str:
    """Return *label* with an expandable explanation when *status* is WARN or FAIL.

    *body* is :class:`~savier.report.blocks.Text` markup. For any other status the plain
    label is returned.
    """
    if status not in (WARN, FAIL):
        return label
    return Note(label, body, _BADGES[status])


def status_table(
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    status_columns: Sequence[str] = ("Status",),
    summary_rows: Sequence[int] = (),
) -> Table:
    """Return a :class:`~savier.report.blocks.Table` with badges in the *status_columns*.

    Each string cell of a status column passes through :func:`status_cell`; every other cell is
    kept as given.
    """
    marked = {columns.index(name) for name in status_columns}
    cells = tuple(
        tuple(
            status_cell(cell) if index in marked and isinstance(cell, str) else cell
            for index, cell in enumerate(row)
        )
        for row in rows
    )
    return Table(tuple(columns), cells, summary_rows=tuple(summary_rows))
