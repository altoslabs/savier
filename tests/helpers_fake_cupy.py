"""A stand-in for the ``cupy`` module that has only ``cuda.memory.OutOfMemoryError``."""

from __future__ import annotations

import types


class FakeOom(Exception):
    pass


def fake_cupy() -> types.SimpleNamespace:
    memory = types.SimpleNamespace(OutOfMemoryError=FakeOom)
    return types.SimpleNamespace(cuda=types.SimpleNamespace(memory=memory))
