"""Rank-local physical KV storage. Logical block ownership stays in Scheduler."""
from nanoxpu.platform import CUDADeviceOps


def kv_capacity(config, free, total, peak, current, world_size):
    hf = config.hf_config
    heads = hf.num_key_value_heads // world_size
    dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
    block_bytes = 2 * hf.num_hidden_layers * config.kvcache_block_size * heads * dim * hf.dtype.itemsize
    count = int(total * config.gpu_memory_utilization - (total - free) - peak + current) // block_bytes
    if count <= 0:
        raise ValueError("insufficient physical KV capacity")
    return count, (2, hf.num_hidden_layers, count, config.kvcache_block_size, heads, dim)


class PagedKVPool:
    def __init__(self, torch, config, model, world_size, device=None, *, fixed_blocks=None, cpu_blocks=None):
        self.torch, self.config, self.model, self.world_size = torch, config, model, world_size
        self.device = CUDADeviceOps(torch) if device is None else device
        self.cache = None
        self.attached = []
        self.allocation_epoch = 0
        self.fixed_blocks = fixed_blocks
        self.cpu_blocks = cpu_blocks

    def storage_token(self):
        return (self.allocation_epoch, self.cache.data_ptr() if self.cache is not None else None)

    def start(self):
        if self.cache is not None:
            raise RuntimeError("KV already allocated")
        if self.cpu_blocks is None:
            free, total = self.device.memory_info()
            stats = self.device.memory_stats()
            count, shape = kv_capacity(self.config, free, total, stats["allocated_bytes.all.peak"],
                                       stats["allocated_bytes.all.current"], self.world_size)
        else:
            hf = self.config.hf_config
            count = self.cpu_blocks
            dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
            shape = (2, hf.num_hidden_layers, count, self.config.kvcache_block_size, hf.num_key_value_heads, dim)
        if self.fixed_blocks is not None:
            if not 0 < self.fixed_blocks <= count:
                raise ValueError("candidate cannot preserve logical KV capacity")
            count = self.fixed_blocks
            shape = (shape[0], shape[1], count, *shape[3:])
        layers = [m for m in self.model.modules() if hasattr(m, "k_cache") and hasattr(m, "v_cache")]
        if len(layers) != shape[1]:
            raise ValueError("KV layout does not match model layers")
        self.cache = self.device.empty(*shape)
        self.allocation_epoch += 1
        for i, layer in enumerate(layers):
            self.attached.append((layer, layer.k_cache, layer.v_cache))
            layer.k_cache = self.cache[0, i]
            layer.v_cache = self.cache[1, i]
        self.config.num_kvcache_blocks = count

    def close(self):
        if self.cache is not None:
            self.device.synchronize()
            for layer, original_k, original_v in self.attached:
                layer.k_cache, layer.v_cache = original_k, original_v
            self.attached.clear()
            self.cache = None
