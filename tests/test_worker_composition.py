from contextlib import nullcontext
from types import SimpleNamespace
from nanoxpu.engine.step import bind_step_executor
from nanoxpu.engine.warmup import WorkerWarmup
from nanoxpu.atom_catalog import cuda_execution_plan


def test_step_and_warmup_consume_only_declared_provider_objects():
    events = []
    class Device:
        def empty_cache(self): events.append("empty")
        def reset_peak(self): events.append("peak")
        def synchronize(self): events.append("sync")
    class Batch:
        def prepare_prefill(self, seqs):
            events.append(("prefill", len(seqs)))
            return "ids", "positions"
        def prepare_decode(self, seqs): return "decode", "positions"
        def prepare_sample(self, seqs): return "temperatures"
    class Model:
        def forward(self, ids, positions): return "hidden"
        def logits(self, hidden):
            assert hidden == "hidden"
            return "logits"
    def sampler(logits, temperatures):
        assert logits == "logits" and temperatures == "temperatures"
        return SimpleNamespace(tolist=lambda: [42])
    device, batch, model = Device(), Batch(), Model()
    cfg = SimpleNamespace(max_num_batched_tokens=4, max_model_len=4, max_num_seqs=1)
    WorkerWarmup(cfg, 0, device, batch, model, sampler, nullcontext).run()
    assert events == ["empty", "peak", ("prefill", 1), "sync", "empty"]
    step = bind_step_executor(0, batch, model, sampler, nullcontext)
    assert step([], True) == [42]
    plan = cuda_execution_plan()
    assert "exec.warmup@1" in next(a for a in plan.atoms if a.id == "physical_kv").requires
