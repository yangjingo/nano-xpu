"""Host composition test with actual Scheduler and a CPU fake runner."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import multiprocessing as mp

from nanoxpu.sampling_params import SamplingParams


def test_host_atom_plan_executes_step_and_closes_owned_runner(tmp_path, monkeypatch):
    calls = []

    class Runner:
        def __init__(self, config, rank, events, **options):
            assert options["selected_plan"].identity == selected.identity
            assert options["providers"][0].atom == alternate
            config.num_kvcache_blocks = 16
            calls.append(("start", rank))
            self.platform_atoms = SimpleNamespace(ready=True)

        def call(self, name, *args):
            calls.append(name)
            if name == "run":
                return [42] * len(args[0])

        def plan_change(self, target, base_identity):
            return {"affected_atoms": ["step"]}

        def apply_atoms(self, target, *, base_identity, verify, empty):
            assert empty() and verify({})
            calls.append("apply")
            return {"action": "empty_apply"}

        def runtime_snapshot(self):
            return {"rank": 0}

    tokenizer = SimpleNamespace(eos_token_id=-1, encode=lambda prompt: [1, 2],
                                decode=lambda ids: str(ids))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(multiprocessing=mp))
    monkeypatch.setitem(sys.modules, "torch.multiprocessing", mp)
    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda *a: SimpleNamespace(max_position_embeddings=4096)),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)))
    monkeypatch.setitem(sys.modules, "nanoxpu.engine.model_runner", SimpleNamespace(ModelRunner=Runner))
    path = Path(__file__).parents[1] / "nanoxpu/engine/llm_engine.py"
    spec = importlib.util.spec_from_file_location("test_host_llm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from dataclasses import replace
    from nanoxpu.atom_catalog import cuda_execution_plan, CUDA_GQA, host_plan
    from nanoxpu.engine.host_step import HostStep
    from nanoxpu.atoms import Bound, resolve
    from nanoxpu.atom_registry import Provider
    default = cuda_execution_plan(False)
    alternate = replace(CUDA_GQA, impl="test.registered_gqa")
    selected = resolve(tuple(alternate if a.id == alternate.id else a for a in default.atoms), default.capabilities)
    host_default = host_plan()
    alternate_step = replace(next(a for a in host_default.atoms if a.id == "host_step"), impl="test.host_step")
    selected_host = resolve(tuple(alternate_step if a.id == "host_step" else a for a in host_default.atoms))
    llm = module.LLMEngine(str(tmp_path), tensor_parallel_size=1,
                           host_providers=(Provider(alternate_step, lambda d: Bound(HostStep(d["host.scheduler@1"], d["host.runner@1"]))),),
                           worker_manifest=selected.public_dict(),
                           worker_providers=(Provider(alternate, lambda _: Bound(object())),))
    try:
        snap = llm.inspect_atoms()
        assert {a["status"] for a in snap["host"]["atoms"]} == {"ACTIVE"}
        original_scheduler = llm.scheduler
        original_blocks = llm.scheduler.block_manager
        sched_base = llm.scheduler.atom_plan.identity
        assert llm.apply_scheduler_profile("greedy", base_identity=sched_base)["action"] == "empty_policy_rebind"
        assert llm.scheduler.block_manager is original_blocks
        assert llm.apply_host_atoms(selected_host, base_identity=host_default.identity, verify=lambda _: True)["action"] == "empty_apply"
        assert llm.scheduler is original_scheduler
        assert llm.apply_worker_atoms(selected, base_identity=selected.identity, verify=lambda _: True)["action"] == "empty_apply"
        llm.add_request("test", SamplingParams(max_tokens=1))
        import pytest
        with pytest.raises(RuntimeError, match="empty healthy host"):
            llm.apply_worker_atoms(selected, base_identity=selected.identity, verify=lambda _: True)
        outputs, count = llm.step()
        assert count == 2 and outputs[0][1] == [42]
        assert llm.is_finished()
    finally:
        llm.exit()
    assert calls == [("start", 0), "apply", "run", "exit"]
    assert llm.host_atoms.closed and not llm.workers.processes
