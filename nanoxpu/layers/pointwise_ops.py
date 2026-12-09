"""Model-facing pointwise operator contracts; weights/cache remain with their owner."""
from typing import Protocol


class PointwiseOps(Protocol):
    def silu_mul(self, x): ...
    def rms(self, x, weight, eps): ...
    def add_rms(self, x, residual, weight, eps): ...
    def rope(self, positions, query, key, cache): ...


def bind_pointwise(model, ops: PointwiseOps):
    for module in model.modules():
        if hasattr(module, "pointwise_ops"):
            module.pointwise_ops = ops
