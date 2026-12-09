from collections.abc import Sequence
from typing import Any

from cupy import ndarray

def uniform_filter(
    input: ndarray,
    size: int | Sequence[int] = 3,
    output: ndarray | None = None,
    mode: str = "reflect",
    cval: float = 0.0,
    origin: int | Sequence[int] = 0,
    axes: Sequence[int] | None = None,
) -> ndarray: ...
def gaussian_laplace(
    input: ndarray,
    sigma: float | Sequence[float],
    output: ndarray | None = None,
    mode: str = "reflect",
    cval: float = 0.0,
    *,
    axes: Sequence[int] | None = None,
    **kwargs: Any,
) -> ndarray: ...
def laplace(
    input: ndarray,
    output: ndarray | None = None,
    mode: str = "reflect",
    cval: float = 0.0,
    *,
    axes: Sequence[int] | None = None,
) -> ndarray: ...
