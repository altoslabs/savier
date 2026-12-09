"""Atomic output files: a file appears under its name only when it is complete."""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["atomic_path", "write_csv", "write_text"]


@contextmanager
def atomic_path(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Yield a temporary path next to *path*; on success, move it to *path*.

    The caller writes the whole file to the yielded path. The temporary file is in the
    same directory, so :func:`os.replace` moves it in one step, and has the same
    suffix, so a writer that picks the format from the suffix (matplotlib) picks the
    right one. The temporary file is made with mode 0o666, which the process umask
    reduces, as for ``open()``. On success it replaces *path*. On an error the temporary
    file is deleted, *path* is left as it was, and the error propagates.
    """
    path = Path(path)
    temporary = path.parent / f".{path.name}.{secrets.token_hex(8)}{path.suffix}"
    os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    try:
        yield temporary
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_csv(frame: pd.DataFrame, path: str | os.PathLike[str], **kwargs: Any) -> None:
    """Write *frame* to *path* with ``frame.to_csv(..., **kwargs)``, atomically."""
    with atomic_path(path) as temporary:
        frame.to_csv(temporary, **kwargs)


def write_text(path: str | os.PathLike[str], text: str) -> None:
    """Write *text* to *path* as UTF-8, atomically."""
    with atomic_path(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
