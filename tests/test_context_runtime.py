from types import SimpleNamespace
import pytest

from nanoxpu.atoms import Atom, Bound, Bindings, resolve
from nanoxpu.context import ConfigDecl, ConfigStore, ResourceLeases, RuntimeFlags, observe_values


@pytest.mark.parametrize("dynamic", [True, False])
def test_failed_fence_retains_resource_leases_and_scoped_flags_until_retry(dynamic):
    from nanoxpu.unit_runtime import UnitRuntime
    flags, resources = RuntimeFlags(), ResourceLeases()
    flags.set("backend", "base")
    atom = Atom("executor", "logic", "test", ("executor@1",))
    released, contexts = [], []
    def make(d):
        ctx = d.context
        contexts.append(ctx)
        ctx.flags.set("backend", "candidate")
        ctx.lease_buffer("scratch", lambda: SimpleNamespace(close=lambda: released.append("buffer")))
        def close():
            released.append("fence")
            if released.count("fence") == 1:
                raise RuntimeError("fence failed")
        return Bound("running", close)
    if dynamic:
        runtime = UnitRuntime(flags=flags, resources=resources)
        runtime.register(atom, make)
    else:
        runtime = Bindings(resolve((atom,)), {"executor": make}, flags=flags, resources=resources).start()
    with pytest.raises(RuntimeError, match="fence failed"):
        runtime.close()
    assert released == ["fence"] and flags.get("backend") == "candidate"
    assert resources.held_by(contexts[0].instance) == ["buffer:scratch"]
    runtime.close()
    assert released == ["fence", "fence", "buffer"]
    assert flags.get("backend") == "base" and not resources.held_by(contexts[0].instance)
    with pytest.raises(RuntimeError, match="disposed"):
        contexts[0].lease_buffer("late", lambda: pytest.fail("allocated after disposal"))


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
    assert not runtime.flags.snapshot()


def test_old_release_cannot_free_reacquired_buffer_or_shared_stream():
    leases = ResourceLeases(lambda _: object())
    _, shared = leases.lease_stream("peer", "compute")
    _, old = leases.lease_stream("a", "compute")
    _, first = leases.lease_buffer("a", "cache", object)
    old()
    first()
    _, new = leases.lease_stream("a", "compute")
    _, second = leases.lease_buffer("a", "cache", object)
    old()
    first()
    shared()
    assert leases.held_by("a") == ["buffer:cache", "stream:compute@0"]
    new()
    second()
    assert not leases.streams and not leases.buffers


def test_live_hooks_must_cover_every_observed_instance_including_late_readers():
    store = ConfigStore(declarations())
    called = []
    store.read("limit", reader="scheduler", instance="a")
    remove = store.on_config("limit", reader="scheduler", instance="a", handler=called.append)
    candidate = store.stage({"limit": 2}, base_epoch=0)
    store.read("limit", reader="scheduler", instance="b")
    with pytest.raises(ValueError, match="stale"):
        store.commit(candidate)
    with pytest.raises(RuntimeError, match="split live"):
        store.stage({"limit": 2}, base_epoch=0)
    store.on_config("limit", reader="scheduler", instance="b", handler=called.append)
    candidate = store.stage({"limit": 2}, base_epoch=0)
    remove()
    with pytest.raises(ValueError, match="stale"):
        store.commit(candidate)
    assert not called and store.values["limit"] == 8


def test_old_unregister_cannot_retire_a_reinstalled_identical_handler():
    store = ConfigStore(declarations())
    seen = []
    handler = seen.append
    store.read("limit", reader="scheduler", instance="a")
    old = store.on_config("limit", reader="scheduler", instance="a", handler=handler)
    old()
    current = store.on_config("limit", reader="scheduler", instance="a", handler=handler)
    candidate = store.stage({"limit": 4}, base_epoch=0)
    old()
    assert store.commit(candidate).epoch == 1 and seen == [4]
    current()
    assert not store.hooks


def test_config_rollback_failure_blocks_use_but_allows_disposal():
    store = ConfigStore(declarations())
    atom = Atom("scheduler", "logic", "scheduler", ("scheduler@1",))
    def build(deps):
        deps.context.config("limit")
        def broken(_):
            raise RuntimeError("unrecoverable")
        deps.context.on_config("limit", broken)
        return Bound(object())
    runtime = Bindings(resolve((atom,)), {"scheduler": build}, config_store=store).start()
    with pytest.raises(RuntimeError, match="rollback failed"):
        store.commit(store.stage({"limit": 2}, base_epoch=0))
    with pytest.raises(RuntimeError, match="poisoned"):
        store.inspect()
    runtime.close()
    assert not store.hooks and not store.startup_reads


def test_candidate_flags_cannot_escape_rollback_or_replace_another_writer():
    from dataclasses import replace
    original = Atom("op", "logic", "old", ("op@1",))
    target = resolve((replace(original, impl="new"),))
    def bind(name):
        def create(deps):
            deps.context.flags.set("op", name)
            return Bound(name)
        return create
    b = Bindings(resolve((original,)), {"op": bind("old")}).start()
    def reject(_):
        assert b.flags.get("op") == "new"
        return False
    with pytest.raises(ValueError, match="verification failed"):
        b.apply(target, base_identity=b.plan.identity, replacements={"op": bind("new")},
                quiesce=lambda: True, verify=reject)
    assert b.flags.get("op") == "old"
    other = Bindings(resolve((original,)), {"op": bind("foreign")}, flags=b.flags)
    with pytest.raises(RuntimeError, match="already owned"):
        other.start()
    assert b.flags.get("op") == "old"
    b.close()
    assert b.flags.get("op") is None


def test_failed_lease_release_retries_only_unfinished_work():
    atom = Atom("op", "logic", "test", ("op@1",))
    calls = []
    def release():
        calls.append("lease")
        if calls.count("lease") == 1:
            return False
    def build(deps):
        deps.context.lease_buffer("pages", lambda: SimpleNamespace(close=release))
        return Bound("active", lambda: calls.append("consumer"))
    b = Bindings(resolve((atom,)), {"op": build}).start()
    with pytest.raises(RuntimeError, match="release not confirmed"):
        b.close()
    assert b.resources.buffers
    b.close()
    assert calls == ["consumer", "lease", "lease"] and not b.resources.buffers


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
