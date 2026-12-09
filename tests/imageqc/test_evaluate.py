"""Tests of savier.imageqc.evaluate."""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from savier.exceptions import BundleError, SavierError, ThresholdConfigError
from savier.imageqc import backend
from savier.thresholds import Thresholds
from tests.helpers_fake_cupy import FakeOom, fake_cupy
from tests.helpers_thresholds import write_threshold_file
from tests.helpers_zarr import holds_open

imageqc_evaluate = importlib.import_module("savier.imageqc.evaluate")


class TestRunCliExitCodes:
    @pytest.fixture(autouse=True)
    def _cupy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(backend, "HAS_CUPY", True)
        monkeypatch.setattr(backend, "cp", fake_cupy(), raising=False)

    @staticmethod
    def _raising(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
        """Make :func:`evaluate` raise *error*; it keeps its signature."""
        real = imageqc_evaluate.evaluate

        @functools.wraps(real)
        def evaluate(*args: Any, **kwargs: Any) -> None:
            raise error

        monkeypatch.setattr(imageqc_evaluate, "evaluate", evaluate)

    def _status(self, outdir: Path) -> dict[str, Any]:
        return json.loads((outdir / "image_qc_status.json").read_text())

    def test_gpu_oom_exits_with_the_retry_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._raising(monkeypatch, FakeOom("Out of memory allocating 4,929,198,080 bytes"))
        with pytest.raises(SystemExit) as exc_info:
            imageqc_evaluate.run_cli(tmp_path / "bundle_a", tmp_path / "out")
        assert exc_info.value.code == imageqc_evaluate.EXIT_GPU_OOM
        status = self._status(tmp_path / "out")
        assert (status["status"], status["sample_id"], status["exit_code"]) == (
            "failed",
            "bundle_a",
            imageqc_evaluate.EXIT_GPU_OOM,
        )

    def test_other_errors_are_reraised_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._raising(monkeypatch, ValueError("no tissue tiles"))
        with pytest.raises(ValueError):
            imageqc_evaluate.run_cli(tmp_path / "b", tmp_path / "out", sample_id="s1")
        status = self._status(tmp_path / "out")
        assert (status["sample_id"], status["exit_code"]) == ("s1", imageqc_evaluate.EXIT_ERROR)
        assert "grading" in status

    def test_arguments_reach_evaluate_with_the_thresholds_read_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[inspect.BoundArguments] = []
        real = imageqc_evaluate.evaluate

        @functools.wraps(real)
        def evaluate(*args: Any, **kwargs: Any) -> None:
            seen.append(inspect.signature(real).bind(*args, **kwargs))

        monkeypatch.setattr(imageqc_evaluate, "evaluate", evaluate)
        imageqc_evaluate.run_cli(tmp_path / "b", tmp_path / "out", roi_size=7)
        (bound,) = seen
        assert (bound.args[:2], bound.arguments["roi_size"]) == (
            (tmp_path / "b", tmp_path / "out"),
            7,
        )
        assert isinstance(bound.arguments["thresholds"], Thresholds)


def test_imageqc_evaluate_raises_on_a_missing_thresholds_file(tmp_path: Path) -> None:
    with pytest.raises(ThresholdConfigError, match="cannot read"):
        imageqc_evaluate.evaluate(tmp_path, tmp_path / "out", thresholds=tmp_path / "absent.yaml")


def test_imageqc_evaluate_raises_on_a_partial_thresholds_file(tmp_path: Path) -> None:
    partial = write_threshold_file(tmp_path, "imageqc", {"lap_sigma": 1.0})
    with pytest.raises(ThresholdConfigError, match="missing leaves: roi_intensity_threshold"):
        imageqc_evaluate.evaluate(tmp_path, tmp_path / "out", thresholds=partial)


@pytest.mark.parametrize("roi_size", [0, -35])
def test_a_non_positive_roi_size_raises(tmp_path: Path, roi_size: int) -> None:
    with pytest.raises(ValueError, match="roi_size must be positive"):
        imageqc_evaluate.evaluate(tmp_path, tmp_path / "out", roi_size=roi_size)


def test_moran_without_its_extra_raises_before_the_bundle_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The bundle does not exist: the error names the missing extra, not the bundle.
    monkeypatch.setitem(sys.modules, "esda.moran", None)
    with pytest.raises(SavierError, match="spatial-stats"):
        imageqc_evaluate.evaluate(tmp_path / "absent", tmp_path / "out", snr_with_moran=True)


def test_a_missing_bundle_directory_raises_naming_it(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match=f"directory not found: {tmp_path / 'absent'}$"):
        imageqc_evaluate.evaluate(tmp_path / "absent", tmp_path / "out")


def test_a_bundle_without_morphology_images_raises_naming_the_directory(tmp_path: Path) -> None:
    (tmp_path / "morphology_focus").mkdir()
    with pytest.raises(BundleError, match=f"{tmp_path / 'morphology_focus'} has no morphology"):
        imageqc_evaluate.evaluate(tmp_path, tmp_path / "out")


def _evaluate_module() -> ModuleType:
    return importlib.import_module("savier.imageqc.evaluate")


def _evaluate_synthetic(tmp_path: Path) -> Path:
    from tests.imageqc.bundle import write_bundle

    outdir = tmp_path / "out"
    _evaluate_module().evaluate(
        write_bundle(tmp_path / "bundle"), outdir, device="cpu", sample_id="synthetic"
    )
    return outdir


def test_a_failing_snr_step_fails_evaluate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from savier.imageqc.snr import summary

    def _broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the image SNR broke")

    monkeypatch.setattr(summary, "compute_image_snr_from_roi_df", _broken)
    with pytest.raises(RuntimeError, match="the image SNR broke"):
        _evaluate_synthetic(tmp_path)


def test_a_failing_cell_data_load_fails_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _broken(*args: Any, **kwargs: Any) -> None:
        raise KeyError("cells.parquet has no cell_id")

    monkeypatch.setattr(_evaluate_module(), "load_spatial_data", _broken)
    with pytest.raises(KeyError, match="cells.parquet has no cell_id"):
        _evaluate_synthetic(tmp_path)


def test_evaluate_closes_the_cell_mask_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _evaluate_module()
    real = module.load_spatial_data
    loads: list[Any] = []

    def _recording(*args: Any, **kwargs: Any) -> Any:
        loads.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "load_spatial_data", _recording)
    _evaluate_synthetic(tmp_path)
    assert len(loads) == 1
    assert not holds_open(tmp_path / "bundle" / "cells.zarr.zip"), (
        "the cells.zarr.zip handle is still open"
    )


def test_an_outdir_of_molecule_qc_raises_and_keeps_its_files(tmp_path: Path) -> None:
    from savier.exceptions import OutputDirectoryError
    from savier.imageqc.evaluate import run_cli

    outdir = tmp_path / "out"
    (outdir / "figures").mkdir(parents=True)
    (outdir / "molecule_qc_metrics.json").write_text("{}")
    (outdir / "figures" / "quality_by_fov.png").write_bytes(b"png")
    with pytest.raises(OutputDirectoryError, match="molecule QC outputs"):
        run_cli(tmp_path / "bundle", outdir)
    assert sorted(p.relative_to(outdir).as_posix() for p in outdir.rglob("*")) == [
        "figures",
        "figures/quality_by_fov.png",
        "molecule_qc_metrics.json",
    ]


def test_a_thresholds_file_edited_mid_run_does_not_change_the_grading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from savier.imageqc.snr import summary
    from savier.thresholds import read_imageqc_thresholds

    config = read_imageqc_thresholds().config
    path = write_threshold_file(tmp_path, "imageqc", config)
    original = path.read_bytes()
    edited = dict(config, min_tissue_coverage_for_intensity_qc=0.35)
    real = summary.compute_image_snr_from_roi_df

    def _edit_then_run(*args: Any, **kwargs: Any) -> Any:
        write_threshold_file(tmp_path, "imageqc", edited)
        return real(*args, **kwargs)

    monkeypatch.setattr(summary, "compute_image_snr_from_roi_df", _edit_then_run)
    from tests.imageqc.bundle import write_bundle

    outdir = tmp_path / "out"
    _evaluate_module().evaluate(
        write_bundle(tmp_path / "bundle"), outdir, device="cpu", sample_id="s", thresholds=path
    )
    assert path.read_bytes() != original, "the edit did not happen"
    grading = json.loads((outdir / "roi_qc_metrics.json").read_text())["grading"]
    assert grading["thresholds"]["sha256"] == hashlib.sha256(original).hexdigest()
    assert grading["cuts"]["min_tissue_coverage"] == 0.2


@pytest.mark.parametrize("wheel", ["cupy-cuda12x", "cupy-cuda13x", "cupy"])
def test_a_gpu_run_records_the_cupy_distribution_that_is_installed(
    wheel: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from savier.report import versions

    monkeypatch.setattr(versions, "packages_distributions", lambda: {"cupy": [wheel]})
    recorded = imageqc_evaluate._recorded_distributions(gpu=True, moran=False)
    assert [name for name in recorded if name.startswith("cupy")] == [wheel]


def test_a_cpu_run_records_no_cupy_distribution() -> None:
    recorded = imageqc_evaluate._recorded_distributions(gpu=False, moran=True)
    assert not any(name.startswith("cupy") for name in recorded)
    assert recorded[-2:] == ("esda", "libpysal")


def test_a_gpu_run_without_cupy_metadata_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from savier.exceptions import SavierError
    from savier.report import versions

    monkeypatch.setattr(versions, "packages_distributions", lambda: {})
    with pytest.raises(SavierError, match="no installed distribution provides it"):
        imageqc_evaluate._recorded_distributions(gpu=True, moran=False)
