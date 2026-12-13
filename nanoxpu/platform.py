"""Platform lifecycle and device resource operations."""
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


class DeviceOps(Protocol):
    def memory_info(self): ...
    def memory_stats(self): ...
    def empty(self, *shape, **kwargs): ...
    def zeros(self, *shape, **kwargs): ...
    def upload(self, value, dtype): ...
    def empty_cache(self): ...
    def reset_peak(self): ...
    def synchronize(self): ...
    def new_graph(self): ...
    def capture(self, graph, pool): ...
    def stream(self): ...
    def event(self): ...


class CUDADeviceOps:
    def __init__(self, torch):
        self.torch = torch

    def memory_info(self):
        return self.torch.cuda.mem_get_info()

    def memory_stats(self):
        return self.torch.cuda.memory_stats()

    def empty(self, *shape, **kwargs):
        return self.torch.empty(*shape, **kwargs)

    def zeros(self, *shape, **kwargs):
        return self.torch.zeros(*shape, **kwargs)

    def upload(self, value, dtype):
        return self.torch.tensor(value, dtype=dtype, pin_memory=True).cuda(non_blocking=True)

    def empty_cache(self):
        self.torch.cuda.empty_cache()

    def reset_peak(self):
        self.torch.cuda.reset_peak_memory_stats()

    def synchronize(self):
        self.torch.cuda.synchronize()

    def new_graph(self):
        return self.torch.cuda.CUDAGraph()

    def capture(self, graph, pool):
        return self.torch.cuda.graph(graph, pool)

    def stream(self):
        return self.torch.cuda.Stream()

    def event(self):
        return self.torch.cuda.Event()
