from types import SimpleNamespace
import pytest

from nanoxpu.atoms import Atom, Bound, Bindings, resolve
from nanoxpu.context import ConfigDecl, ConfigStore, ResourceLeases, RuntimeFlags, observe_values


def declarations():
    return (
        ConfigDecl("limit", "scheduler", int, 8, "live", ("scheduler",),
                   validator=lambda v: 1 <= v <= 8),
        ConfigDecl("policy", "scheduler", str, "fcfs", "plan", ("scheduler",)),
        ConfigDecl("device", "worker", str, "cpu", "startup", ("worker",)),
    )


def test_config_reads_binding_actions_and_instance_hooks():
    store = ConfigStore(declarations())
    seen = []
    assert store.read("limit", reader="scheduler", instance="s1", phase="startup") == 8
    undo = store.on_config("limit", reader="scheduler", instance="s1", handler=seen.append)
    assert store.read("policy", reader="scheduler", instance="s1", phase="plan_build",
                      plan_id="scheduler-plan") == "fcfs"
    live = store.stage({"limit": 4}, base_epoch=0)
    assert store.commit(live).epoch == 1 and seen == [4]
    plan = store.stage({"policy": "greedy"}, base_epoch=1)
    assert plan.rebuild_plans == ("scheduler-plan",)
    assert store.commit(plan, apply=lambda actions: True).epoch == 2
    startup = store.stage({"device": "cuda"}, base_epoch=2)
    assert startup.startup_units == ("worker",)
    with pytest.raises(RuntimeError, match="requires Unit/plan actions"):
        store.commit(startup)
    store.abort(startup)
    undo()
    assert store.audit_reader("scheduler")["unused"] == []


def test_disposed_unit_forgets_config_reads_hooks_and_staged_candidates():
    store = ConfigStore(declarations())
    atom = Atom("scheduler", "logic", "scheduler", ("scheduler@1",))
    def make(deps):
        context = deps.context
        assert context.config("limit") == 8
        context.on_config("limit", lambda value: None)
        with context.plan_scope("plan-1"):
            assert context.config("policy") == "fcfs"
        return Bound("scheduler")

    runtime = Bindings(resolve((atom,)), {"scheduler": make}, config_store=store).start()
    candidate = store.stage({"limit": 4}, base_epoch=0)
    assert candidate.hooks and "plan-1" in store.plan_reads
    runtime.close()

    assert store.reads_snapshot() == {"runtime": (), "startup": (), "plan_build": {}}
    assert store.hooks == {}
    assert store.audit_reader("scheduler")["unused"] == ["limit", "policy"]
    with pytest.raises(ValueError, match="stale or foreign config candidate"):
        store.commit(candidate)

    plan = store.stage({"policy": "greedy"}, base_epoch=0)
    assert plan.rebuild_plans == ("scheduler",)


def test_config_hook_failure_rolls_back_prior_hooks_and_does_not_advance_epoch():
    store = ConfigStore(declarations())
    values = []
    for instance in ("a", "b"):
        store.read("limit", reader="scheduler", instance=instance)
    store.on_config("limit", reader="scheduler", instance="a", handler=values.append)
    def fail(value):
        if value == 4:
            raise RuntimeError("hook failed")
    store.on_config("limit", reader="scheduler", instance="b", handler=fail)
    candidate = store.stage({"limit": 4}, base_epoch=0)
    with pytest.raises(RuntimeError, match="hook failed"):
        store.commit(candidate)
    assert values == [4, 8]
    assert store.epoch == 0 and store.values["limit"] == 8


def test_context_factory_exposes_only_declared_dependencies_and_unwinds_effects():
    state = Atom("state", "state", "state", ("state@1",), owner="test")
    logic = Atom("logic", "logic", "logic", ("logic@1",), ("state@1",))
    plan = resolve((state, logic))
    store = ConfigStore((ConfigDecl("limit", "logic", int, 8, "live", ("logic",)),))
    values, released = [], []
    def make(deps):
        assert deps.context.config("limit") == 8
        deps.context.on_config("limit", values.append)
        deps.context.effect(lambda: (released.append("effect"), lambda: released.append("undo"))[1])
        assert deps.context.use("state@1") == "state"
        assert deps.context.reference("state@1").get() == "state"
        return Bound("logic")
    runtime = Bindings(plan, {"state": lambda _: Bound("state"), "logic": make},
                       config_store=store).start()
    store.commit(store.stage({"limit": 4}, base_epoch=0))
    assert values == [4]
    runtime.close()
    assert released == ["effect", "undo"]
    with pytest.raises(KeyError):
        runtime._contexts["logic"].use("missing@1")


def test_flags_capture_values_and_resources_release_in_reverse():
    flags = RuntimeFlags()
    flags.set("mode", "eager")
    observed = []
    with observe_values(observed.append):
        assert flags.get("mode") == "eager"
    assert observed[0].source == "flag" and observed[0].value == "eager"
    flags.set("mode", "graph")
    assert observed[0].current() == "graph"
    class Stream:
        def __init__(self): self.closed = 0
        def close(self): self.closed += 1
    stream = Stream()
    leases = ResourceLeases(lambda _: stream)
    first, release_a = leases.lease_stream("a", "compute")
    second, release_b = leases.lease_stream("b", "compute")
    assert first is second is stream and not stream.closed
    release_a()
    assert not stream.closed
    release_b()
    release_b()
    assert stream.closed == 1
    buf = SimpleNamespace(closed=False, close=lambda: setattr(buf, "closed", True))
    value, release = leases.lease_buffer("a", "scratch", lambda: buf)
    release()
    release()
    assert value.closed


def test_all_units_share_one_runtime_flag_namespace():
    state = Atom("state", "state", "state", ("state@1",), owner="test")
    logic = Atom("logic", "logic", "logic", ("logic@1",), ("state@1",))
    plan = resolve((state, logic))
    def bind_state(deps):
        deps.context.flags.set("dispatch_mode", "cpu")
        return Bound("state")
    def bind_logic(deps):
        assert deps.context.flags.get("dispatch_mode") == "cpu"
        return Bound("logic")
    runtime = Bindings(plan, {"state": bind_state, "logic": bind_logic}).start()
    assert runtime.flags.snapshot()["dispatch_mode"] == "cpu"
    runtime.close()


def test_live_change_without_hook_requires_reader_reload_action():
    store = ConfigStore((ConfigDecl("limit", "scheduler", int, 8, "live", ("scheduler",)),))
    candidate = store.stage({"limit": 4}, base_epoch=0)
    assert candidate.reload_units == ("scheduler",)
    with pytest.raises(RuntimeError, match="requires Unit/plan actions"):
        store.commit(candidate)
    assert store.values["limit"] == 8 and store.epoch == 0


def test_config_hook_requires_a_prior_read_and_inspect_exposes_read_provenance():
    store = ConfigStore(declarations())
    with pytest.raises(ValueError, match="prior declared read"):
        store.on_config("limit", reader="scheduler", instance="s1", handler=lambda _: None)
    store.read("limit", reader="scheduler", instance="s1", phase="startup")
    store.on_config("limit", reader="scheduler", instance="s1", handler=lambda _: None)
    report = store.inspect()
    assert report["reads"]["startup"][0]["key"] == "limit"
    assert report["bindings"]["limit"]["owner"] == "scheduler"
