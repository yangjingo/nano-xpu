"""Warmup is an initialization logic atom, not a request in the live scheduler."""
from nanoxpu.engine.sequence import Sequence
from nanoxpu.engine.step import bind_step_executor


class WorkerWarmup:
    def __init__(self, config, rank, device, batch, model, sampler, inference_mode):
        self.config, self.device = config, device
        self.step = bind_step_executor(rank, batch, model, sampler, inference_mode)

    def run(self):
        self.device.empty_cache()
        self.device.reset_peak()
        budget, max_len = self.config.max_num_batched_tokens, self.config.max_model_len
        if getattr(self.config, "device", "cuda") == "cpu":
            budget = min(budget, 16)
        length = min(budget, max_len)
        if length <= 0:
            raise ValueError("warmup requires positive token capacity")
        count = min(budget // length, self.config.max_num_seqs)
        seqs = [Sequence([0] * length) for _ in range(count)]
        for seq in seqs:
            seq.num_scheduled_tokens = length
        self.step(seqs, True)
        self.device.synchronize()
        self.device.empty_cache()
