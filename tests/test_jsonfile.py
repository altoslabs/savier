"""Tests of savier.jsonfile."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from savier.jsonfile import write_json

DATA = {
    "a": 1,
    "b": [1.5, float("nan"), float("inf")],
    "c": {"d": None, "e": True, 3: "x"},
    "t": (1, 2),
    "f": np.float64(0.1),
    "s": "µm — ⚠",
}


def test_token_policy_writes_what_json_dump_wrote(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    write_json(path, DATA, nan="token")
    with open(tmp_path / "ref.json", "w") as f:
        json.dump(DATA, f, indent=2)
    assert path.read_bytes() == (tmp_path / "ref.json").read_bytes()


def test_null_policy_writes_non_finite_values_as_null(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    write_json(path, DATA, nan="null")
    parsed = json.loads(path.read_text(), parse_constant=lambda name: pytest.fail(name))
    assert parsed["b"] == [1.5, None, None]


def test_null_policy_matches_the_snr_writer_it_replaces(tmp_path: Path) -> None:
    def clean(v: object) -> object:
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [clean(x) for x in v]
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v

    write_json(tmp_path / "a.json", DATA, nan="null")
    expected = json.dumps(clean(DATA), indent=2, allow_nan=False)
    assert (tmp_path / "a.json").read_text(encoding="utf-8") == expected


def test_newline_ends_the_file_with_a_line_break(tmp_path: Path) -> None:
    write_json(tmp_path / "a.json", {"a": 1}, nan="token", newline=True)
    assert (tmp_path / "a.json").read_text() == '{\n  "a": 1\n}\n'


@pytest.mark.parametrize("value", [np.int64(3), Path("x"), b"raw", {1, 2}])
def test_a_value_that_is_not_json_raises_and_names_its_key(tmp_path: Path, value: object) -> None:
    with pytest.raises(TypeError, match=r"a\.json\.outer\.inner\[1\]"):
        write_json(tmp_path / "a.json", {"outer": {"inner": [0, value]}}, nan="token")
    assert not (tmp_path / "a.json").exists()
