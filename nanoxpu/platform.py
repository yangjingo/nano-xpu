"""Existing CUDA startup/close boundary; other device operations are not abstracted yet."""
from typing import Protocol


class PlatformLifecycle(Protocol):
    def start(self, config, rank: int) -> None: ...
    def close(self) -> None: ...


class CUDAPlatform:
    def __init__(self, torch, dist):
        self.torch, self.dist = torch, dist

    def start(self, config, rank):
        self.dist.init_process_group("nccl", f"tcp://localhost:{config.distributed_port}",
                                     world_size=config.tensor_parallel_size, rank=rank)
        self.torch.cuda.set_device(rank)

    def close(self):
        self.torch.cuda.synchronize()
        self.dist.destroy_process_group()
