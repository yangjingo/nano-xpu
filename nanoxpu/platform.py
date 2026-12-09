"""Existing CUDA startup/close boundary; other device operations are not abstracted yet."""
from typing import Protocol


class PlatformLifecycle(Protocol):
    def start(self, config, rank: int) -> None: ...
    def close(self) -> None: ...


class CUDAPlatform:
    def __init__(self, torch, dist):
        self.torch, self.dist = torch, dist
        self.initialized = False
        self.device_selected = False

    def start(self, config, rank):
        self.dist.init_process_group("nccl", f"tcp://localhost:{config.distributed_port}",
                                     world_size=config.tensor_parallel_size, rank=rank)
        self.initialized = True
        self.torch.cuda.set_device(rank)
        self.device_selected = True

    def close(self):
        if self.device_selected:
            self.torch.cuda.synchronize()
        if self.initialized:
            self.dist.destroy_process_group()
            self.initialized = False
        self.device_selected = False
