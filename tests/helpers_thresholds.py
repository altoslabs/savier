"""Write a threshold YAML for the tests that load a custom thresholds file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def write_threshold_file(tmp_path: Path, section: str, tree: dict[str, Any]) -> Path:
    """Write ``{section: tree}`` to ``tmp_path/custom.yaml`` and return the path."""
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump({section: tree}, sort_keys=False), encoding="utf-8")
    return path
