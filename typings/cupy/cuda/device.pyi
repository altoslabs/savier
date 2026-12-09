from types import TracebackType

from typing_extensions import disjoint_base

@disjoint_base
class Device:
    def __init__(self, device: int | None = None) -> None: ...
    def __enter__(self) -> Device: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
    @property
    def id(self) -> int: ...
    @property
    def mem_info(self) -> tuple[int, int]: ...
