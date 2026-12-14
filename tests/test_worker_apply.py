"""Exercise the actual ModelRunner change entry with CPU-only device providers."""
from dataclasses import replace
from types import ModuleType, SimpleNamespace
import runpy
import sys

import pytest

from nanoxpu.atoms import Bound, Bindings, resolve
from nanoxpu.atom_catalog import CUDA_GQA, cuda_execution_plan
from nanoxpu.atom_registry import Provider


def load_runner(monkeypatch, events):
    def install(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module
    f = install("torch.nn.functional")
    nn = install("torch.nn", functional=f)
    dist = install("torch.distributed")
    install("torch", nn=nn, distributed=dist, get_default_dtype=lambda: "old",
            set_default_device=lambda d: events.append(("device", d)),
            set_default_dtype=lambda d: events.append(("dtype", d)))
    install("nanoxpu.vendor.torch_ops", TorchPointwise=object)
    install("nanoxpu.models.qwen3", Qwen3ForCausalLM=object)
    install("nanoxpu.layers.sampler", Sampler=object)
    install("nanoxpu.utils.loader", load_model=lambda *_: None)
    return runpy.run_module("nanoxpu.engine.model_runner", run_name="_worker_apply_test")["ModelRunner"]


def fixture(monkeypatch, reject_fence=False):
    events = []
    cls = load_runner(monkeypatch, events)
    runner = cls.__new__(cls)
    # The class is allocated without native construction; all factories below
    # are actual Bindings with the production CUDA dependency plan.
    runner.rank, runner.world_size, runner.change_failed = 0, 1, False
    runner.config = SimpleNamespace(num_kvcache_blocks=8, hf_config=SimpleNamespace(dtype="bf16"), engine_generation="g1")
    runner._change_capacity = None
    runner.default_plan = cuda_execution_plan(False)
    target_atom = replace(CUDA_GQA, impl="cpu.new_gqa")
    target = resolve(tuple(target_atom if a.id == target_atom.id else a for a in runner.default_plan.atoms),
                     runner.default_plan.capabilities)
    weight = object()

    def sync():
        events.append("fence")
        if reject_fence:
            raise RuntimeError("device fence failed")

    def factory(atom):
        def create(deps):
            value = object()
            if atom.id == "cuda_device":
                value = SimpleNamespace(synchronize=sync)
            elif atom.id == "cuda_gqa":
                value = "old"
            elif atom.id == "model_weights":
                value = weight
            elif atom.id == "model_exec":
                value = deps["attention.gqa@1"]
            elif atom.id == "cuda_graph":
                value = deps["model.exec@1"]
            elif atom.id == "step":
                graph = deps["exec.graph@1"]
                value = lambda seqs, is_prefill: [graph]
            return Bound(value, close=lambda: events.append(("close", atom.id)),
                         start=lambda: events.append(("start", atom.id)))
        return create

    runner.default_factories = {a.id: factory(a) for a in runner.default_plan.atoms}
    runner.providers = (Provider(target_atom, lambda _: Bound("new")),)
    from nanoxpu.context import ConfigStore
    runner.context_store = ConfigStore(())
    runner.builtin_locks = {CUDA_GQA: SimpleNamespace(spec=SimpleNamespace(op="gqa"), identity="fixture-gqa-lock")}
    runner.platform_atoms = Bindings(runner.default_plan, runner.default_factories, config_store=runner.context_store).start()
    runner.step_executor = runner.platform_atoms.reference("exec.step@1")
    events.clear()
    return runner, target, weight, events


def test_worker_apply_rejects_stale_base_epoch_before_mutation(monkeypatch):
    runner, target, weight, _ = fixture(monkeypatch)
    base = runner.platform_atoms.plan.identity
    with pytest.raises(ValueError, match="stale worker epoch"):
        runner.apply_atoms(target, base_identity=base, base_epoch=1,
                           verify=lambda _: True, empty=lambda: True)
    assert runner.platform_atoms.epoch == 0
    assert runner.platform_atoms.plan.identity == base
    assert runner.platform_atoms.get("model.weights@1") is weight
    runner.platform_atoms.close()


def test_execute_consumes_exact_prepared_factories_and_rejects_step_drift(monkeypatch):
    runner, target, _, events = fixture(monkeypatch)
    runtime = runner.platform_atoms
    base = runtime.plan.identity
    assert runner._prepare_change(target, base, runner.providers, lambda: True, 0)
    assert events == ["fence"]
    runner.completed_steps = 1
    with pytest.raises(RuntimeError, match="epoch"):
        runner._apply_local(lambda _: True, lambda: True)
    runner._discard_preparation()
    assert runtime.ready and runtime.plan.identity == base
    assert runner._prepare_change(target, base, runner.providers, lambda: True, 0)
    runner.providers = ()
    runner._apply_local(lambda v: v["attention.gqa@1"] == "new", lambda: True)
    assert runtime.plan == target and runtime.epoch == 1
    runtime.close()


def test_ambiguous_durable_commit_never_reinstalls_the_base(tmp_path, monkeypatch):
    from nanoxpu.change_journal import ChangeJournal
    from nanoxpu.engine.rank_change import ChangeUncertain
    runner, target, weight, _ = fixture(monkeypatch)
    runner.change_journal = journal = ChangeJournal(tmp_path / "uncertain.json")
    decide = journal.decide
    def lost(txid, decision):
        decide(txid, decision)
        raise OSError("lost acknowledgement after durable write")
    journal.decide = lost
    runtime = runner.platform_atoms
    with pytest.raises(ChangeUncertain):
        runner.apply_atoms(target, base_identity=runtime.plan.identity, empty=lambda: True, verify=lambda _: True)
    assert journal.read()["decision"] == "commit" and journal.read()["identity"] == target.identity
    assert runtime.plan == target and not runtime.ready and not runner.apply_healthy()
    assert runtime._values["model.weights@1"] is weight and runner.step_executor is None
    assert runtime._values["attention.gqa@1"] == "new"
    runtime.close()


def test_worker_apply_rebuilds_graph_preserves_weights_and_refreshes_step(monkeypatch):
    runner, target, weight, events = fixture(monkeypatch)
    old = runner.platform_atoms.plan.identity
    previous_step = runner.step_executor
    assert runner.run([], False, runner.step_epoch.next()) == ["old"]
    report = runner.apply_atoms(target, base_identity=old,
                                verify=lambda values: values["exec.graph@1"] == "new", empty=lambda: True)
    assert runner.run([], False, runner.step_epoch.next()) == ["new"]
    with pytest.raises(RuntimeError, match="stale service reference"):
        previous_step([], False)
    assert runner.platform_atoms.get("model.weights@1") is weight
    assert "model_weights" in report["retained_state"]
    assert report["invalidate_artifacts"] == ["cuda_graph"]
    assert events.index(("close", "cuda_graph")) < events.index(("close", "model_exec"))
    assert runner.config.num_kvcache_blocks == 8
    runner.platform_atoms.close()


def test_worker_apply_rolls_back_and_rebinds_previous_step(monkeypatch):
    runner, target, weight, _ = fixture(monkeypatch)
    old = runner.platform_atoms.plan.identity
    with pytest.raises(ValueError, match="verification failed"):
        runner.apply_atoms(target, base_identity=old, verify=lambda _: False, empty=lambda: True)
    assert runner.apply_healthy(old) and runner.run([], False, runner.step_epoch.next()) == ["old"]
    assert runner.platform_atoms.get("model.weights@1") is weight
    runner.platform_atoms.close()


def test_worker_fence_failure_never_reopens_execution(monkeypatch):
    runner, target, _, _ = fixture(monkeypatch, reject_fence=True)
    with pytest.raises(RuntimeError, match="fence failed"):
        runner.apply_atoms(target, base_identity=runner.platform_atoms.plan.identity,
                           verify=lambda _: True, empty=lambda: True)
    assert not runner.apply_healthy()
    with pytest.raises(RuntimeError, match="unavailable"):
        runner.run([], False, runner.step_epoch.next())


def test_actual_worker_stages_and_commits_local_source_with_journal(tmp_path, monkeypatch):
    from nanoxpu.change_journal import ChangeJournal
    from nanoxpu.engine.rank_change import ChangeRejected
    monkeypatch.setenv("NANO_XPU_STATE_DIR", str(tmp_path / "state"))
    runner, _, weight, _ = fixture(monkeypatch)
    runner.config.engine_generation = "g1"
    runner.change_journal = ChangeJournal(tmp_path / "decision.json")
    source = tmp_path / "op.py"
    source.write_text("from nanoxpu.atoms import Bound\ndef build(deps): return Bound('snapshot')\n")
    base = runner.platform_atoms.plan.identity
    target = runner.stage_source("cuda_gqa", source)
    assert runner.run([], False, runner.step_epoch.next()) == ["old"]
    with pytest.raises(ChangeRejected):
        runner.apply_atoms(target, base_identity=base, verify=lambda _: False, empty=lambda: True)
    assert runner.run([], False, runner.step_epoch.next()) == ["old"]
    assert runner.change_journal.read()["decision"] == "abort"
    runner.apply_atoms(target, base_identity=base, verify=lambda _: True, empty=lambda: True)
    assert runner.run([], False, runner.step_epoch.next()) == ["snapshot"]
    assert runner.change_journal.selected_plan() == target
    assert runner.platform_atoms.get("model.weights@1") is weight
    runner.platform_atoms.close()


def test_worker_preflight_rejects_edited_snapshot_before_quiescence(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.setenv("NANO_XPU_STATE_DIR", str(tmp_path / "state"))
    runner, _, _, events = fixture(monkeypatch)
    source = tmp_path / "provider.py"
    source.write_text("from nanoxpu.atoms import Bound\ndef build(deps): return Bound('snapshot')\n")
    base = runner.platform_atoms.plan.identity
    target = runner.stage_source("cuda_gqa", source)
    Path(runner.providers[-1].factory.path).write_text("raise RuntimeError('edited')")
    with pytest.raises(ValueError, match="digest mismatch"):
        runner.plan_change(target, base)
    assert not events and runner.apply_healthy(base)
    runner.platform_atoms.close()


def test_tp_collective_bearing_change_plans_restart_instead_of_unsafe_apply(monkeypatch):
    runner, target, _, _ = fixture(monkeypatch)
    runner.world_size = 2
    base = runner.platform_atoms.plan.identity
    report = runner.plan_change(target, base)
    assert report["action"] == "restart_group" and report["operations"] == ["restart_group"]
    assert "physical_kv" in report["affected_atoms"] and "cuda_graph" in report["affected_atoms"]
    with pytest.raises(ValueError, match="group restart"):
        runner.apply_atoms(target, base_identity=base, verify=lambda _: True, empty=lambda: True)
    assert runner.apply_healthy(base) and runner.run([], False, runner.step_epoch.next()) == ["old"]
    runner.platform_atoms.close()


def test_worker_source_package_changes_helper_without_reallocating_weights(tmp_path, monkeypatch):
    from nanoxpu.change_journal import ChangeJournal
    from nanoxpu.engine.rank_change import ChangeRejected
    monkeypatch.setenv("NANO_XPU_STATE_DIR", str(tmp_path / "state"))
    runner, _, weight, _ = fixture(monkeypatch)
    runner.config.engine_generation = "g1"
    runner.change_journal = ChangeJournal(tmp_path / "decision.json")
    package = tmp_path / "provider"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from nanoxpu.atoms import Bound\nfrom .helper import name\n"
        "def build(deps): return Bound(name)\n")
    helper = package / "helper.py"
    helper.write_text("name = 'first'\n")
    base = runner.platform_atoms.plan.identity
    first = runner.stage_source("cuda_gqa", package)
    runner.apply_atoms(first, base_identity=base, verify=lambda _: True, empty=lambda: True)
    assert runner.run([], False, runner.step_epoch.next()) == ["first"]
    helper.write_text("name = 'second'\n")
    second = runner.stage_source("cuda_gqa", package)
    with pytest.raises(ChangeRejected):
        runner.apply_atoms(second, base_identity=first.identity, verify=lambda _: False, empty=lambda: True)
    assert runner.run([], False, runner.step_epoch.next()) == ["first"]
    runner.apply_atoms(second, base_identity=first.identity, verify=lambda _: True, empty=lambda: True)
    assert runner.run([], False, runner.step_epoch.next()) == ["second"]
    assert runner.platform_atoms.get("model.weights@1") is weight
    assert runner.change_journal.selected_plan() == second
    runner.platform_atoms.close()


def test_group_inspect_rejects_rank_at_earlier_step(monkeypatch):
    from nanoxpu.engine.rank_change import ChangeUncertain
    runner, _, _, _ = fixture(monkeypatch)
    runner.config.engine_generation = "generation"
    runner.run([], False, runner.step_epoch.next())
    assert runner.runtime_snapshot()["completed_steps"] == 1
    runner.world_size = 2
    peer_snapshot = dict(runner.runtime_snapshot(), rank=1, completed_steps=0)
    reply = []
    runner.write_shm = lambda method, txid: reply.append((txid, "snapshot", peer_snapshot))
    runner.change_peers = [SimpleNamespace(poll=lambda _: True, recv=lambda: reply.pop())]
    with pytest.raises(ChangeUncertain, match="do not match"):
        runner.inspect_group()
    assert not runner.apply_healthy()


def test_rank_command_rejects_stale_skipped_and_wrong_generation_before_dispatch(monkeypatch):
    from nanoxpu.execution_epoch import StepEpoch
    runner, _, _, _ = fixture(monkeypatch)
    runner.world_size = 2
    dispatches = []
    runner.write_shm = lambda *args: dispatches.append(args)
    step = StepEpoch("g1", 1)
    assert runner.call("run", [], False, step) == ["old"]
    assert dispatches == [("run", [], False, step)]
    for invalid in (None, step, StepEpoch("g1", 3), StepEpoch("old", 2), ("g1", 2)):
        with pytest.raises(RuntimeError, match="step epoch mismatch"):
            runner.call("run", [], False, invalid)
    assert len(dispatches) == 1 and runner.step_epoch == step
    with pytest.raises(ValueError, match="invalid execution"):
        StepEpoch("g1", True)
    runner.rank = 1
    with pytest.raises(RuntimeError, match="step epoch mismatch"):
        runner.call("run", [], False, step)
    runner.step_executor = lambda *_: (_ for _ in ()).throw(RuntimeError("native failure"))
    with pytest.raises(RuntimeError, match="native failure"):
        runner.call("run", [], False, step.next())
    assert runner.step_epoch == step
    runner.platform_atoms.close()
