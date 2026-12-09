from collections.abc import Sequence
from typing import Any

import numpy
from cupy import cuda as cuda
from cupy.cuda.memory import MemoryPool
from numpy import float32 as float32
from numpy import float64 as float64
from numpy.typing import ArrayLike, DTypeLike, NDArray
from typing_extensions import disjoint_base

class ndarray:
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> numpy.dtype[Any]: ...
    def astype(
        self,
        dtype: DTypeLike,
        order: str = ...,
        casting: str | None = ...,
        subok: bool | None = ...,
        copy: bool = ...,
    ) -> ndarray: ...
    def reshape(self, *shape: int, order: str = ...) -> ndarray: ...
    def __getitem__(self, key: object) -> ndarray: ...
    def __setitem__(self, key: object, value: _Operand) -> None: ...
    def __add__(self, other: _Operand, /) -> ndarray: ...
    def __sub__(self, other: _Operand, /) -> ndarray: ...
    def __mul__(self, other: _Operand, /) -> ndarray: ...
    def __truediv__(self, other: _Operand, /) -> ndarray: ...
    def __pow__(self, value: _Operand, mod: None = None, /) -> ndarray: ...
    def __invert__(self, /) -> ndarray: ...

_Operand = ndarray | float

@disjoint_base
class ufunc:
    def __call__(
        self,
        *args: _Operand,
        out: ndarray | None = ...,
        dtype: DTypeLike = ...,
        casting: str = ...,
    ) -> ndarray: ...

maximum: ufunc
isfinite: ufunc

def array(
    obj: ArrayLike | ndarray,
    dtype: DTypeLike | None = None,
    copy: bool = True,
    order: str = "K",
    subok: bool = False,
    ndmin: int = 0,
    *,
    blocking: bool = False,
) -> ndarray: ...
def asarray(
    a: ArrayLike | ndarray,
    dtype: DTypeLike | None = None,
    order: str | None = None,
    *,
    copy: bool | None = None,
    blocking: bool = False,
) -> ndarray: ...
def asnumpy(
    a: ArrayLike | ndarray,
    stream: None = None,
    order: str = "C",
    out: NDArray[Any] | None = None,
    *,
    blocking: bool = True,
) -> NDArray[Any]: ...
def stack(
    tup: Sequence[ndarray],
    axis: int = 0,
    out: ndarray | None = None,
    *,
    dtype: DTypeLike | None = None,
    casting: str = "same_kind",
) -> ndarray: ...
def get_default_memory_pool() -> MemoryPool: ...
