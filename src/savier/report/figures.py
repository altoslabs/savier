"""Figures that an analysis wrote to its output directory."""

from __future__ import annotations

from collections.abc import Set
from pathlib import Path

from savier.exceptions import SavierError
from savier.report.blocks import Figure, Text

__all__ = ["FIGURE_WIDTH_PERCENT", "output_figure"]

#: The width of an embedded figure, as a percentage of the page width.
FIGURE_WIDTH_PERCENT = 88


def output_figure(
    outdir: Path, relative: str, width_percent: int = FIGURE_WIDTH_PERCENT, *, drawn: Set[str]
) -> Figure | Text:
    """Embed the PNG ``outdir / relative`` when the run drew it.

    *drawn* is the set of files that the run's manifest lists (:class:`savier.layout.Manifest`);
    it is empty for a failed run, which has no manifest. A figure that is not in it gives
    a line of text in its place. The figure's alternative text is *relative*.

    Raises:
        SavierError: If *drawn* lists the figure but the file is missing.
    """
    if relative not in drawn:
        return Text(f"*Figure not drawn in this run:* `{relative}`")
    path = Path(outdir) / relative
    if not path.is_file():
        raise SavierError(f"{path}: the run's manifest lists this figure, but the file is missing")
    return Figure(path, width_percent=width_percent, alt=relative)
