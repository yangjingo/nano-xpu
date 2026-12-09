"""Rank-local physical KV storage. Logical block ownership stays in Scheduler."""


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
    def __init__(self, torch, config, model, world_size):
        self.torch, self.config, self.model, self.world_size = torch, config, model, world_size
        self.cache = None
        self.attached = []

    def start(self):
        if self.cache is not None:
            raise RuntimeError("KV already allocated")
        cuda = self.torch.cuda
        free, total = cuda.mem_get_info()
        stats = cuda.memory_stats()
        count, shape = kv_capacity(self.config, free, total, stats["allocated_bytes.all.peak"],
                                   stats["allocated_bytes.all.current"], self.world_size)
        layers = [m for m in self.model.modules() if hasattr(m, "k_cache") and hasattr(m, "v_cache")]
        if len(layers) != shape[1]:
            raise ValueError("KV layout does not match model layers")
        self.cache = self.torch.empty(*shape)
        for i, layer in enumerate(layers):
            self.attached.append(layer)
            layer.k_cache = self.cache[0, i]
            layer.v_cache = self.cache[1, i]
        self.config.num_kvcache_blocks = count

    def close(self):
        if self.cache is not None:
            self.torch.cuda.synchronize()
            for layer in self.attached:
                layer.k_cache = layer.v_cache = None
            self.attached.clear()
            self.cache = None
