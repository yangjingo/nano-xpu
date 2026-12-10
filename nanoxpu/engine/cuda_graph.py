"""CUDA graph artifact. All bound model/KV dependencies must outlive it."""
from nanoxpu.utils.context import set_context, reset_context
from nanoxpu.platform import CUDADeviceOps


def graph_buckets(max_bs):
    if max_bs <= 0:
        raise ValueError("graph batch capacity must be positive")
    sizes = [x for x in (1, 2, 4, 8) if x <= max_bs]
    sizes.extend(range(16, max_bs + 1, 16))
    return sorted(set(sizes + [max_bs]))


class CUDAGraphRunner:
    def __init__(self, torch, model, config, device=None, *, check_capture=None):
        self.torch, self.model, self.config = torch, model, config
        self.device = CUDADeviceOps(torch) if device is None else device
        self.buckets = graph_buckets(min(config.max_num_seqs, 512))
        self.graphs = {}
        self.check_capture = check_capture
        self.pool = None
        self.vars = None

    def capture(self):
        torch, config, model = self.torch, self.config, self.model
        max_bs = self.buckets[-1]
        max_blocks = (config.max_model_len + config.kvcache_block_size - 1) // config.kvcache_block_size
        with torch.inference_mode():
            v = self.vars = dict(
                input_ids=self.device.zeros(max_bs, dtype=torch.int64),
                positions=self.device.zeros(max_bs, dtype=torch.int64),
                slot_mapping=self.device.zeros(max_bs, dtype=torch.int32),
                context_lens=self.device.zeros(max_bs, dtype=torch.int32),
                block_tables=self.device.zeros(max_bs, max_blocks, dtype=torch.int32),
                outputs=self.device.zeros(max_bs, config.hf_config.hidden_size),
            )
            try:
                for bs in reversed(self.buckets):
                    graph = self.device.new_graph()
                    set_context(False, slot_mapping=v["slot_mapping"][:bs], context_lens=v["context_lens"][:bs],
                                block_tables=v["block_tables"][:bs])
                    v["outputs"][:bs] = model(v["input_ids"][:bs], v["positions"][:bs])
                    with self.device.capture(graph, self.pool):
                        v["outputs"][:bs] = model(v["input_ids"][:bs], v["positions"][:bs])
                    if self.pool is None:
                        self.pool = graph.pool()
                    self.graphs[bs] = graph
                    self.device.synchronize()
            finally:
                reset_context()

    def supports(self, size):
        return 0 < size <= self.buckets[-1] and bool(self.graphs)

    def replay(self, input_ids, positions, context):
        if self.check_capture is not None:
            self.check_capture()
        bs = input_ids.size(0)
        if not self.supports(bs):
            raise ValueError("batch outside captured graph capacity")
        v = self.vars
        graph = self.graphs[next(x for x in self.buckets if x >= bs)]
        v["input_ids"][:bs] = input_ids
        v["positions"][:bs] = positions
        v["slot_mapping"].fill_(-1)
        v["slot_mapping"][:bs] = context.slot_mapping
        v["context_lens"].zero_()
        v["context_lens"][:bs] = context.context_lens
        v["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
        graph.replay()
        return v["outputs"][:bs]

    def close(self):
        if self.vars is not None:
            self.device.synchronize()
            self.graphs.clear()
            self.vars = None
            self.pool = None
