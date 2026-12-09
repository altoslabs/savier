from typing_extensions import disjoint_base

class OutOfMemoryError(MemoryError):
    def __init__(self, size: int, total: int, limit: int = 0) -> None: ...

@disjoint_base
class MemoryPool:
    def free_all_blocks(self, stream: None = None) -> None: ...
