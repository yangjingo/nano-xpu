"""Host composition test with actual Scheduler and a CPU fake runner."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import multiprocessing as mp

from nanoxpu.sampling_params import SamplingParams
from nanoxpu.execution_epoch import StepEpoch


def test_host_atom_plan_executes_step_and_closes_owned_runner(tmp_path, monkeypatch):
    calls = []

    class Runner:
        block_close = False

        def __init__(self, config, rank, events, **options):
            assert options["selected_plan"].identity == selected.identity
            assert options["providers"][0].atom == alternate
            self.providers = options["providers"]
            config.num_kvcache_blocks = 16
            calls.append(("start", rank))
            self.platform_atoms = SimpleNamespace(ready=True, epoch=0, plan=selected)
            self.step_epoch = StepEpoch(config.engine_generation, 0)

        def call(self, name, *args):
            if name == "exit" and self.block_close:
                self.block_close = False
                raise RuntimeError("worker still in use")
            calls.append(name)
            if name == "run":
                self.step_epoch.next().require(args[2])
                self.step_epoch = args[2]
                return [42] * len(args[0])

        def plan_change(self, target, base_identity):
            return {"affected_atoms": ["step"]}

        def change_factories(self, target, providers):
            return {p.atom.id: p.factory for p in providers}

        def apply_atoms(self, target, *, base_identity, verify, empty, base_epoch=None):
            assert base_epoch == 0
            assert empty() and verify({})
            calls.append("apply")
            return {"action": "empty_apply"}

        def inspect_group(self):
            return [{"rank": 0, "generation": self.step_epoch.generation, "completed_steps": self.step_epoch.number,
                     "ready": True, "change_failed": False,
                     "instance_id": "worker", "epoch": 0, "plan_identity": selected.identity, "atoms": []}]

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
        def profile_read():
            record, = llm.inspect_config()["reads"]["plan_build"]["scheduler"]
            atom = next(a for a in llm.scheduler.runtime_snapshot()["atoms"] if a["id"] == "scheduler")
            assert record["instance"] == atom["instance_id"] and not atom["config"]["unused"]
            return record
        fcfs = profile_read()
        import pytest
        pending = llm.prepare_change("scheduler", "greedy", base_identity=sched_base)
        assert pending.scope == "scheduler" and "prefill" in pending.affected and pending.step.number == 0
        with pytest.raises(RuntimeError, match="already prepared"):
            llm.prepare_change("scheduler", "greedy", base_identity=sched_base)
        llm.abort_change(pending)
        with pytest.raises(ValueError, match="stale or foreign"):
            llm.execute_change(pending)
        assert llm.scheduler.atom_plan.identity == sched_base
        assert llm.apply_scheduler_profile("greedy", base_identity=sched_base)["action"] == "empty_policy_rebind"
        greedy = profile_read()
        assert greedy["instance"] != fcfs["instance"] and greedy["value_hash"] != fcfs["value_hash"]
        assert llm.scheduler.block_manager is original_blocks
        old_step = llm.host_step.get()
        for scope, entity, attribute, target, identity in (
            ("host", llm, "host_providers", selected_host, host_default.identity),
            ("worker", llm.model_runner, "providers", selected, selected.identity),
        ):
            pending = llm.prepare_change(scope, target, base_identity=identity,
                                         verify=lambda _: pytest.fail("unprepared factory executed"))
            original = getattr(entity, attribute)
            setattr(entity, attribute, (replace(original[0], factory=lambda _: pytest.fail("factory swapped")),))
            with pytest.raises(RuntimeError, match="prepared provider changed"):
                llm.execute_change(pending)
            setattr(entity, attribute, original)
            assert llm.host_step.get() is old_step and llm.apply_healthy()
        assert llm.apply_host_atoms(selected_host, base_identity=host_default.identity, verify=lambda _: True)["action"] == "empty_apply"
        with pytest.raises(RuntimeError, match="stale service reference: consumer"):
            old_step.run()
        assert llm.scheduler is original_scheduler
        assert llm.apply_worker_atoms(selected, base_identity=selected.identity, verify=lambda _: True)["action"] == "empty_apply"
        stale = llm.prepare_change("host", host_default, base_identity=selected_host.identity,
                                   verify=lambda _: pytest.fail("stale candidate executed"))
        config = llm.apply_config("max_num_seqs", 1, base_epoch=1)
        with pytest.raises(RuntimeError, match="stale change safe point"):
            llm.execute_change(stale)
        stale = llm.prepare_change("worker", selected, base_identity=selected.identity,
                                   verify=lambda _: pytest.fail("stale candidate executed"))
        llm.add_request("test", SamplingParams(max_tokens=1))
        # Live hooks are also allowed between request admission and execution.
        assert llm.apply_config("max_num_seqs", 1, base_epoch=2) == config
        assert config["epoch"] == 2 and llm.scheduler.max_num_seqs == 1
        with pytest.raises(ValueError, match="stale config epoch"):
            llm.apply_config("max_num_seqs", 2, base_epoch=1)
        for key in ("device", "enforce_eager", "kvcache_block_size", "gpu_memory_utilization", "distributed_port"):
            assert config["bindings"][key]["mode"] == "startup"
            with pytest.raises(ValueError, match="replacement worker"):
                llm.apply_config(key, 1, base_epoch=2)
        assert llm.inspect_config() == config
        with pytest.raises(RuntimeError, match="already prepared"):
            llm.apply_worker_atoms(selected, base_identity=selected.identity, verify=lambda _: True)
        outputs, count = llm.step()
        assert count == 2 and outputs[0][1] == [42]
        assert llm.is_finished()
        with pytest.raises(RuntimeError, match="stale change safe point"):
            llm.execute_change(stale)
        llm.add_request("another", SamplingParams(max_tokens=1))
        assert llm.apply_config("max_num_seqs", 2, base_epoch=2)["epoch"] == 3
        assert llm.scheduler.max_num_seqs == 2
        with pytest.raises(RuntimeError, match="empty healthy host"):
            llm.apply_worker_atoms(selected, base_identity=selected.identity, verify=lambda _: True)
        assert llm.step()[0][0][1] == [42]
        assert llm.inspect_atoms()["scheduler"]["completed_steps"] == 2
        llm.model_runner.step_epoch = llm.model_runner.step_epoch.next()
        with pytest.raises(RuntimeError, match="step epoch mismatch"):
            llm.apply_scheduler_profile("fcfs", base_identity=llm.scheduler.atom_plan.identity)
        assert not llm.apply_healthy()
        llm.model_runner.block_close = True
        with pytest.raises(RuntimeError, match="still in use"):
            llm.exit()
        assert not llm._closed and not llm.host_atoms.closed and llm.model_runner is not None
        states = {a["id"]: a["status"] for a in llm.host_atoms.snapshot()["atoms"]}
        assert states["host_runner"] == states["host_workers"] == "CLEANUP_REQUIRED"
        assert states["host_step"] == "DISPOSED"
        with pytest.raises(RuntimeError, match="admission is closed"):
            llm.add_request("closed", SamplingParams(max_tokens=1))
    finally:
        llm.exit()
    llm.exit()
    assert calls == [("start", 0), "apply", "run", "run", "exit"]
    assert llm.host_atoms.closed and not llm.workers.processes
    assert llm.host_context_store.reads_snapshot()["plan_build"] == {}


def test_recover_group_requires_stopped_coordinator_and_matching_txid(tmp_path, monkeypatch):
    import pytest
    from nanoxpu.change_journal import ChangeJournal, process_stamp
    from nanoxpu.atom_catalog import cpu_execution_plan
    monkeypatch.setenv("NANO_XPU_STATE_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(multiprocessing=mp))
    monkeypatch.setitem(sys.modules, "torch.multiprocessing", mp)
    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=None))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=None))
    monkeypatch.setitem(sys.modules, "nanoxpu.engine.model_runner", SimpleNamespace(ModelRunner=None))
    path = Path(__file__).parents[1] / "nanoxpu/engine/llm_engine.py"
    spec = importlib.util.spec_from_file_location("test_recovery", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    journal = ChangeJournal.for_instance("worker")
    base = cpu_execution_plan()
    journal.begin("tx", base.identity, base.identity, generation="old",
                  processes=[process_stamp()], plans=[base.public_dict()] * 2, base_epoch=2, target_epoch=3)
    recover = module.LLMEngine.recover_group
    with pytest.raises(ValueError, match="unresolved apply"):
        recover("model", instance_id="worker", txid="wrong", verify=lambda *_: True)
    with pytest.raises(RuntimeError, match="still alive"):
        recover("model", instance_id="worker", txid="tx", verify=lambda *_: True)
    assert journal.read()["phase"] == "pending"


def test_host_restart_acceptance_uses_durable_plan_and_real_constructor(tmp_path, monkeypatch):
    """Use actual Host composition and CPU fake device runner, not a model claim."""
    import pytest
    from nanoxpu.atoms import resolve
    from nanoxpu.atom_catalog import cuda_execution_plan, CUDA_GQA
    from nanoxpu.change_journal import ChangeJournal
    from nanoxpu.source_snapshot import stage_provider
    from nanoxpu.engine.identity import new_identity
    state = tmp_path / "state"
    monkeypatch.setenv("NANO_XPU_STATE_DIR", str(state))
    # Simulated old process proof: the real process-witness behavior has its
    # own spawn test; this case exercises the Host wiring with CPU providers.
    import nanoxpu.change_journal as journal_module
    monkeypatch.setattr(journal_module, "require_stopped", lambda _: None)
    base = cuda_execution_plan(False)
    source = tmp_path / "provider.py"
    source.write_text("from nanoxpu.atoms import Bound\ndef build(deps): return Bound('candidate')\n")
    provider = stage_provider(CUDA_GQA, source, state / "provider-snapshots")
    target = resolve(tuple(provider.atom if a.id == provider.atom.id else a for a in base.atoms), base.capabilities)
    instance = new_identity()
    first_generation = new_identity()
    journal = ChangeJournal.for_instance(instance)
    journal.begin("restart", base.identity, target.identity, generation=first_generation,
                  plans=(base.public_dict(), target.public_dict()), mode="restart", base_epoch=4, target_epoch=5)
    calls = []

    class Runner:
        def __init__(self, config, rank, events, **options):
            self.config, self.plan = config, options["selected_plan"]
            self.step_epoch = StepEpoch(config.engine_generation, 0)
            self.platform_atoms = SimpleNamespace(ready=True, plan=self.plan, epoch=options["initial_epoch"])
            config.num_kvcache_blocks = 16
            calls.append(("start", self.plan.identity))
            for provider in options["providers"]:
                assert provider.factory.verified_code() is not None
        def inspect_group(self):
            return [{"rank": 0, "generation": self.config.engine_generation, "completed_steps": self.step_epoch.number,
                     "change_failed": False,
                     "plan_identity": self.plan.identity, "ready": True, "epoch": self.platform_atoms.epoch}]
        def call(self, name, *args):
            if name == "exit":
                calls.append(("exit", self.plan.identity))
            elif name == "run":
                self.step_epoch.next().require(args[2])
                self.step_epoch = args[2]
                return [42] * len(args[0])

    tokenizer = SimpleNamespace(eos_token_id=-1, encode=lambda _: [1, 2], decode=str)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(multiprocessing=mp))
    monkeypatch.setitem(sys.modules, "torch.multiprocessing", mp)
    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda *a: SimpleNamespace(max_position_embeddings=4096)),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)))
    monkeypatch.setitem(sys.modules, "nanoxpu.engine.model_runner", SimpleNamespace(ModelRunner=Runner))
    path = Path(__file__).parents[1] / "nanoxpu/engine/llm_engine.py"
    spec = importlib.util.spec_from_file_location("test_host_restart", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    options = dict(instance_id=instance, tensor_parallel_size=1)
    with pytest.raises(RuntimeError, match="explicit verified restart"):
        module.LLMEngine(str(tmp_path), **options)
    assert calls == []
    with pytest.raises(RuntimeError, match="verification rejected"):
        module.LLMEngine(str(tmp_path), **options, engine_generation=new_identity(), restart_candidate=True,
                         recovery_stopped=lambda: True, recovery_verify=lambda *_: False)
    assert journal.recovery_target() == base.identity
    assert calls == [("start", target.identity), ("exit", target.identity)]
    llm = module.LLMEngine(str(tmp_path), **options, engine_generation=new_identity(),
                           restart_candidate=True, recovery_stopped=lambda: True,
                           recovery_verify=lambda runner, reports: runner.plan == target)
    try:
        assert journal.read()["phase"] == "resumed"
        assert journal.recovery_target() == target.identity
        assert llm.model_runner.platform_atoms.epoch == 5
        llm.add_request("test", SamplingParams(max_tokens=1))
        assert llm.step()[0][0][1] == [42]
    finally:
        llm.exit()
