"""Log format of the two analyses."""

from __future__ import annotations

import logging


def configure_logging() -> None:
    """Send INFO and above to stderr as ``YYYY-mm-dd HH:MM:SS [LEVEL] message``.

    A root logger that already has a handler is left as it is.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
