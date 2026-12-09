"""Tests of savier.imageqc.geometry."""

from __future__ import annotations

import subprocess
import sys

from savier.imageqc import geometry


def test_importing_geometry_loads_no_array_library() -> None:
    code = (
        "import sys; import savier.imageqc.geometry; "
        "print(sorted(m for m in ('numpy', 'pandas', 'matplotlib') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_the_mask_scales_are_the_values_the_outputs_record() -> None:
    assert geometry.MASK_DOWNSAMPLE == 8
    assert geometry.EDGE_DISTANCE_THRESHOLD_PX_DS == -25.0
    assert geometry.HOLE_DISTANCE_THRESHOLD_PX_DS == -25.0
    assert geometry.FOCUS_NORM_THRESHOLD == -1.0
    assert geometry.MAJORITY_TISSUE_COVERAGE == 0.5


def test_all_names_every_constant() -> None:
    constants = {name for name in vars(geometry) if name.isupper()}
    assert set(geometry.__all__) == constants
