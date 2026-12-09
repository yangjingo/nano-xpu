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
        def __init__(self, config, rank, events):
            config.num_kvcache_blocks = 16
            calls.append(("start", rank))

        def call(self, name, *args):
            calls.append(name)
            if name == "run":
                return [42] * len(args[0])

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
    llm = module.LLMEngine(str(tmp_path), tensor_parallel_size=1)
    try:
        snap = llm.inspect_atoms()
        assert {a["status"] for a in snap["host"]["atoms"]} == {"ACTIVE"}
        llm.add_request("test", SamplingParams(max_tokens=1))
        outputs, count = llm.step()
        assert count == 2 and outputs[0][1] == [42]
        assert llm.is_finished()
    finally:
        llm.exit()
    assert calls == [("start", 0), "run", "exit"]
    assert llm.host_atoms.closed and not llm.workers.processes
