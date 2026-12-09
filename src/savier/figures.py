"""The one writer of the figure files that savier produces."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from savier.writing import atomic_path

__all__ = ["save_figure", "save_png_and_pdf"]

#: The PDF info entries that hold a date. ``None`` removes an entry, so two runs write the
#: same bytes.
PDF_DATE_KEYS = {"CreationDate": None, "ModDate": None}


def save_figure(fig: Figure, path: str | os.PathLike[str], **kwargs: Any) -> None:
    """Save *fig* to *path* with ``fig.savefig``, atomically (:func:`~savier.writing.atomic_path`).

    A PDF gets no date entries in its info dictionary. Other formats are saved with the
    arguments as given.
    """
    fmt = kwargs.get("format") or Path(path).suffix.lstrip(".")
    if fmt.lower() == "pdf":
        kwargs["metadata"] = {**kwargs.get("metadata", {}), **PDF_DATE_KEYS}
    with atomic_path(path) as temporary:
        fig.savefig(temporary, **kwargs)


def save_png_and_pdf(
    fig: Figure, stem: Path, *, dpi: int, tight_png: bool = True, pdf: bool
) -> None:
    """Save *fig* as ``<stem>.png`` at *dpi*, and as ``<stem>.pdf`` too when *pdf*.

    The PDF is cropped to the drawn area (``bbox_inches="tight"``); the PNG only when
    *tight_png*.
    """
    png_kwargs = {"bbox_inches": "tight"} if tight_png else {}
    save_figure(fig, stem.parent / f"{stem.name}.png", dpi=dpi, **png_kwargs)
    if pdf:
        save_figure(fig, stem.parent / f"{stem.name}.pdf", dpi=dpi, bbox_inches="tight")
