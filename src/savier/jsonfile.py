"""The one writer of the JSON files that savier produces."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from savier.writing import write_text

__all__ = ["write_json"]

#: ``"token"`` writes a non-finite float as the bare ``NaN`` / ``Infinity`` tokens that
#: Python's json module reads; ``"null"`` writes it as ``null``, so any strict JSON
#: parser accepts the file.
NanPolicy = Literal["token", "null"]


def _checked(value: Any, where: str, nan: NanPolicy) -> Any:
    """*value* with its non-finite floats as ``None`` under the ``"null"`` policy.

    Raises:
        TypeError: If a value is not a JSON type; the message names its key path.
    """
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return None if nan == "null" and not math.isfinite(value) else value
    if isinstance(value, Mapping):
        return {key: _checked(item, f"{where}.{key}", nan) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return [_checked(item, f"{where}[{i}]", nan) for i, item in enumerate(value)]
    raise TypeError(f"{where}: a {type(value).__name__} is not a JSON value")


def write_json(path: str | Path, obj: Any, *, nan: NanPolicy, newline: bool = False) -> None:
    """Write *obj* to *path* as JSON indented by two spaces.

    *nan* says how a non-finite float is written (see :data:`NanPolicy`); *newline*
    ends the file with a line break.

    Raises:
        TypeError: If *obj* holds a value that is not a JSON type; the message names
            the file and the key path of the value.
    """
    path = Path(path)
    data = _checked(obj, path.name, nan)
    text = json.dumps(data, indent=2, allow_nan=nan == "token")
    write_text(path, text + "\n" if newline else text)
