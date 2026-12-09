"""Local FFN execution is separate from the layer's weight owner."""
from typing import Protocol


class FFNExecutor(Protocol):
    def execute(self, layer_id: int, mlp, hidden): ...


class LocalFFNExecutor:
    def execute(self, layer_id: int, mlp, hidden):
        return mlp(hidden)
