"""Tests of savier.imageqc.backend."""

from __future__ import annotations

from typing import cast

import pytest

from savier.imageqc import backend

resolve_available_gpus = backend.resolve_available_gpus


def test_cpu_returns_no_devices_even_when_gpus_are_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [0, 1, 2, 3])
    assert resolve_available_gpus("cpu") == []


def test_gpu_raises_when_no_device_is_usable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [])
    with pytest.raises(RuntimeError, match="no usable CUDA device"):
        resolve_available_gpus("gpu")


def test_gpu_returns_the_devices_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [0, 1])
    assert resolve_available_gpus("gpu") == [0, 1]


def test_auto_falls_back_to_cpu_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [])
    assert resolve_available_gpus("auto") == []


def test_auto_uses_gpus_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [0])
    assert resolve_available_gpus("auto") == [0]


@pytest.mark.parametrize("selector", ["", "tpu", "GPU", None])
def test_unknown_selector_raises_value_error(selector: str | None) -> None:
    with pytest.raises(ValueError, match="device must be one of"):
        # None is deliberately outside the declared parameter type.
        resolve_available_gpus(cast(str, selector))


def test_max_gpus_caps_the_device_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [0, 1, 2, 3])
    assert resolve_available_gpus("auto", max_gpus=1) == [0]
    assert resolve_available_gpus("auto", max_gpus=2) == [0, 1]


@pytest.mark.parametrize("no_cap", [0, None])
def test_zero_or_none_max_gpus_means_no_cap(
    monkeypatch: pytest.MonkeyPatch, no_cap: int | None
) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [0, 1, 2])
    assert resolve_available_gpus("auto", max_gpus=no_cap) == [0, 1, 2]


def test_cap_larger_than_the_device_count_is_harmless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [0])
    assert resolve_available_gpus("auto", max_gpus=8) == [0]


def test_cap_is_applied_to_an_explicit_gpu_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "detect_gpu_ids", lambda: [0, 1, 2, 3])
    assert resolve_available_gpus("gpu", max_gpus=2) == [0, 1]


def test_detect_gpu_ids_logs_why_cupy_is_not_importable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    monkeypatch.setattr(backend, "HAS_CUPY", False)
    monkeypatch.setattr(backend, "CUPY_IMPORT_ERROR", ImportError("libcuda.so.1 not found"))
    with caplog.at_level(logging.INFO):
        assert backend.detect_gpu_ids() == []
    assert "ImportError: libcuda.so.1 not found" in caplog.text
