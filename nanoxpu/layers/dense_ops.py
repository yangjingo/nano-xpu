"""Dense operator and TP collective contracts; independent of tensor libraries."""
from typing import Protocol


class DenseOps(Protocol):
    def linear(self, x, weight, bias=None): ...
    def embedding(self, x, weight): ...


class Collective(Protocol):
    def barrier(self) -> None: ...
    def rank(self) -> int: ...
    def size(self) -> int: ...
    def all_reduce(self, tensor) -> None: ...
    def gather(self, tensor, outputs, dst: int) -> None: ...


class TorchDense:
    def __init__(self, functional):
        self.functional = functional

    def linear(self, x, weight, bias=None):
        return self.functional.linear(x, weight, bias)

    def embedding(self, x, weight):
        return self.functional.embedding(x, weight)


class TorchCollective:
    def __init__(self, dist):
        self.dist = dist

    def barrier(self):
        self.dist.barrier()

    def rank(self):
        return self.dist.get_rank()

    def size(self):
        return self.dist.get_world_size()

    def all_reduce(self, tensor):
        self.dist.all_reduce(tensor)

    def gather(self, tensor, outputs, dst):
        self.dist.gather(tensor, outputs, dst)


def bind_dense(model, dense: DenseOps, collective: Collective, *, assign=setattr):
    """Bind once after loading; reject incompatible TP weight shards."""
    modules = [m for m in model.modules() if hasattr(m, "dense_ops")]
    for m in modules:
        if m.tp_rank != collective.rank() or m.tp_size != collective.size():
            raise ValueError("collective topology does not match loaded weights")
    for m in modules:
        assign(m, "dense_ops", dense)
        assign(m, "collective", collective)
