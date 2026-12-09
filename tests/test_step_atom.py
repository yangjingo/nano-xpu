from types import SimpleNamespace

import pytest

from nanoxpu.engine.step import execute_step
from nanoxpu.atom_catalog import cuda_execution_plan


@pytest.mark.parametrize("rank,prefill", [(0, True), (1, False)])
def test_step_metadata_sampling_and_reset(rank, prefill):
    calls = []
    def prepare(seqs):
        calls.append("prefill" if prefill else "decode")
        return "ids", "pos"
    def temps(seqs):
        calls.append("temps")
        return "t"
    def run(ids, pos, p):
        calls.append(("run", ids, pos, p))
        return "logits"
    def sample(logits, t):
        calls.append(("sample", logits, t))
        return SimpleNamespace(tolist=lambda: [42])
    result = execute_step([], prefill, rank, prepare, prepare, temps, run, sample,
                          lambda: calls.append("reset"))
    assert result == ([42] if rank == 0 else None)
    assert calls[-1] == "reset"
    assert ("sample", "logits", "t") in calls if rank == 0 else "temps" not in calls
    assert any(a.id == "sampler" for a in cuda_execution_plan().atoms)


def test_step_failure_resets_context():
    events = []
    def fail(*args):
        raise RuntimeError("failure")
    with pytest.raises(RuntimeError):
        execute_step([], True, 0, fail, fail, fail, fail, fail, lambda: events.append("reset"))
    assert events == ["reset"]


def test_bound_step_has_same_semantics_and_depends_on_graph_only_when_enabled():
    from nanoxpu.engine.step import StepExecutor
    events = []
    step = StepExecutor(0, lambda _: ("ids", "pos"), lambda _: ("d", "p"),
                        lambda _: "temp", lambda *args: args,
                        lambda logits, temps: SimpleNamespace(tolist=lambda: [logits, temps]),
                        lambda: events.append("reset"))
    assert step([], True) == [("ids", "pos", True), "temp"]
    assert events == ["reset"]
    eager = next(a for a in cuda_execution_plan(True).atoms if a.id == "step")
    graph = next(a for a in cuda_execution_plan(False).atoms if a.id == "step")
    assert "exec.graph@1" not in eager.requires and "exec.graph@1" in graph.requires
