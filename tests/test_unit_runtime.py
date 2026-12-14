import pytest

from nanoxpu.atoms import Atom, Bound, resolve
from nanoxpu.unit_runtime import UnitRuntime, UnitSpec


def test_prepared_shards_start_only_on_owner_and_invalidate_after_registry_change():
    from threading import get_ident
    rt, calls = UnitRuntime(), []
    def factory(d):
        calls.append((d.context.unit_id, get_ident()))
        return Bound(d.context.unit_id)
    a = UnitSpec(Atom("a", "logic", "a", ("a@1",)), factory)
    b = UnitSpec(Atom("b", "logic", "b", ("b@1",), ("a@1",)), factory)
    with pytest.raises(ValueError, match="missing contracts"):
        rt.prepare([[b]])
    with pytest.raises(ValueError, match="duplicate"):
        rt.prepare([[a], [a]])
    ticket = rt.prepare([[b], [a]])
    assert not calls and not rt.services and not rt.registry_epoch
    rt.abort(ticket)
    with pytest.raises(ValueError, match="foreign"):
        rt.execute(ticket)
    ticket = rt.prepare([[b], [a]])
    rt.register(Atom("z", "logic", "z", ("z@1",)), lambda _: Bound(42))
    with pytest.raises(RuntimeError, match="stale"):
        rt.execute(ticket)
    assert not calls
    result = rt.execute(rt.prepare([[b], [a]], expected_epoch=1))
    assert result["registry_epoch"] == 2 and result["load_order"] == ("z", "a", "b")
    assert calls == [("a", get_ident()), ("b", get_ident())]
    rt.close()


def test_batch_failure_restores_prior_pending_and_unrelated_references():
    rt, closed = UnitRuntime(), []
    rt.register(Atom("x", "logic", "x", ("x@1",)), lambda _: Bound(1))
    ref = rt.reference("x@1")
    rt.register(Atom("wait", "logic", "wait", ("w@1",), ("a@1",)),
                lambda _: Bound("wait", lambda: closed.append("wait")))
    a = UnitSpec(Atom("a", "logic", "a", ("a@1",)), lambda _: Bound("a", lambda: closed.append("a")))
    b = UnitSpec(Atom("b", "logic", "b", ("b@1",), ("w@1",)), lambda _: rt.unregister("x"))
    with pytest.raises(RuntimeError, match="nested"):
        rt.execute(rt.prepare([[b], [a]]))
    assert closed == ["wait", "a"]
    assert rt.states == {"x": "ACTIVE", "wait": "PENDING"} and ref.get() == 1
    assert rt.snapshot()["services"] == ["x@1"]
    rt.execute(rt.prepare([[a]]))
    assert rt.use("w@1") == "wait"
    rt.close()


def test_background_compile_does_not_execute_and_owner_rechecks_bytes(tmp_path, monkeypatch):
    from pathlib import Path
    from threading import get_ident
    from nanoxpu.source_snapshot import SnapshotFactory, stage_provider

    atom = Atom("a", "logic", "a", ("a@1",))
    source = tmp_path / "candidate.py"
    source.write_text("raise AssertionError('executed during prepare')\n", encoding="utf-8")
    provider = stage_provider(atom, source, tmp_path / "objects")
    rt, calls = UnitRuntime(), []
    verify = SnapshotFactory.verified_code
    def traced(self):
        calls.append(get_ident())
        return verify(self)
    monkeypatch.setattr(SnapshotFactory, "verified_code", traced)
    batch = rt.prepare([[UnitSpec(provider.atom, provider.factory)]])
    assert len(calls) == 1 and calls[0] != get_ident()
    Path(provider.factory.path).write_text("raise AssertionError('changed')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        rt.execute(batch)
    assert calls[-1] == get_ident()
    assert not rt.specs and not rt.owned and not rt.services
    rt.close()


def test_registry_epoch_is_monotonic_and_reported_by_runtime_snapshots():
    runtime = UnitRuntime()
    provider = Atom("provider", "state", "provider", ("provider@1",), owner="test")
    plan = resolve((provider,))

    assert runtime.snapshot()["registry_epoch"] == 0

    runtime.register(provider, lambda _: Bound("provider"), expected_epoch=0)
    assert runtime.snapshot()["registry_epoch"] == 1
    assert runtime.plan_snapshot(plan)["registry_epoch"] == 1

    with pytest.raises(RuntimeError, match="stale Unit registry epoch"):
        runtime.unregister("provider", expected_epoch=0)
    assert runtime.snapshot()["registry_epoch"] == 1

    runtime.unregister("provider", expected_epoch=1)
    assert runtime.snapshot()["registry_epoch"] == 2

    runtime.close()
    assert runtime.registry_epoch == 3


def test_batch_failed_fence_keeps_provider_owned_and_blocks_dispatch():
    rt, closed = UnitRuntime(), []
    def fail():
        raise RuntimeError("start")
    def fence():
        if not closed:
            raise RuntimeError("not fenced")
        closed.append("b")
    a = UnitSpec(Atom("a", "logic", "a", ("a@1",)), lambda _: Bound("a", lambda: closed.append("a")))
    b = UnitSpec(Atom("b", "logic", "b", ("b@1",), ("a@1",)), lambda _: Bound(None, fence, fail))
    with pytest.raises(RuntimeError, match="still owned"):
        rt.execute(rt.prepare([[b], [a]]))
    with pytest.raises(RuntimeError, match="close required"):
        rt.use("a@1")
    with pytest.raises(RuntimeError, match="not fenced"):
        rt.close()
    assert not closed and rt.owned.keys() == {"a", "b"}
    closed.append("fenced")
    rt.close()
    assert closed == ["fenced", "b", "a"]


def test_registry_epoch_advances_for_failed_registration_and_retry():
    runtime = UnitRuntime()
    attempts = []
    atom = Atom("unit", "logic", "unit", ("unit@1",))

    def factory(_):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("initialization failed")
        return Bound("ready")

    assert runtime.register(atom, factory, expected_epoch=0) == "FAILED"
    assert runtime.registry_epoch == 1
    with pytest.raises(RuntimeError, match="stale Unit registry epoch"):
        runtime.retry_failed("unit", expected_epoch=0)
    assert runtime.states["unit"] == "FAILED"
    assert runtime.retry_failed("unit", expected_epoch=1) == "ACTIVE"
    assert runtime.registry_epoch == 2
    runtime.close()
    assert runtime.registry_epoch == 3


def test_pending_units_activate_when_missing_provider_arrives():
    runtime = UnitRuntime()
    events = []
    consumer = Atom("consumer", "logic", "consumer", ("consumer@1",), ("provider@1",))
    provider = Atom("provider", "state", "provider", ("provider@1",), owner="test")
    assert runtime.register(consumer, lambda d: Bound(("consumer", d.context.use("provider@1")))) == "PENDING"
    assert runtime.get("consumer@1") is None
    assert runtime.register(provider, lambda _: Bound("provider", lambda: events.append("provider"))) == "ACTIVE"
    assert runtime.snapshot()["states"] == {"consumer": "ACTIVE", "provider": "ACTIVE"}
    ref = runtime.reference("consumer@1")
    assert ref.get() == ("consumer", "provider")
    runtime.close()
    assert events == ["provider"]


def test_provider_removal_unloads_dependents_then_reactivates_them_on_reprovide():
    runtime = UnitRuntime()
    events = []
    provider = Atom("provider", "state", "v1", ("provider@1",), owner="test")
    consumer = Atom("consumer", "logic", "consumer", ("consumer@1",), ("provider@1",))
    runtime.register(consumer, lambda d: Bound(d["provider@1"], lambda: events.append("consumer-close")))
    runtime.register(provider, lambda _: Bound("v1", lambda: events.append("provider-close")))
    stale = runtime.reference("consumer@1")
    provider_ref = runtime.reference("provider@1")
    runtime.unregister("provider")
    assert events == ["consumer-close", "provider-close"]
    assert runtime.states["consumer"] == "PENDING"
    with pytest.raises(RuntimeError, match="stale Unit service"):
        stale.get()
    with pytest.raises(RuntimeError, match="stale Unit service"):
        provider_ref.get()
    runtime.register(provider, lambda _: Bound("v2"))
    assert runtime.use("consumer@1") == "v2"
    runtime.close()


def test_unit_service_reference_is_invalidated_when_consumer_generation_is_replaced():
    runtime = UnitRuntime()
    provider = Atom("provider", "state", "provider", ("provider@1",), owner="test")
    consumer = Atom("consumer", "logic", "consumer", ("consumer@1",), ("provider@1",))
    references = []

    runtime.register(provider, lambda _: Bound("provider"))

    def make_consumer(deps):
        reference = deps.context.reference("provider@1")
        references.append(reference)
        return Bound(reference)

    runtime.register(consumer, make_consumer)
    old = references[-1]
    assert old.get() == "provider"

    # Removing only the consumer leaves the provider generation untouched.
    runtime.unregister("consumer")
    with pytest.raises(RuntimeError, match="stale Unit service reference: consumer"):
        old.get()

    runtime.register(consumer, make_consumer)
    current = references[-1]
    assert current.get() == "provider"
    with pytest.raises(RuntimeError, match="stale Unit service reference: consumer"):
        old.get()
    runtime.close()


def test_failed_unit_is_cleaned_and_explicitly_retryable():
    runtime = UnitRuntime()
    attempts, events = [], []
    atom = Atom("unit", "logic", "unit", ("unit@1",))
    def factory(_):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("init")
        return Bound("ready", lambda: events.append("close"))
    assert runtime.register(atom, factory) == "FAILED"
    assert runtime.get("unit@1") is None
    assert runtime.retry_failed("unit") == "ACTIVE"
    assert runtime.use("unit@1") == "ready"
    runtime.close()
    assert events == ["close"]


def test_unit_dependency_close_failure_keeps_provider_owned():
    runtime = UnitRuntime()
    fail = [True]
    provider = Atom("provider", "state", "provider", ("provider@1",), owner="test")
    consumer = Atom("consumer", "logic", "consumer", ("consumer@1",), ("provider@1",))
    runtime.register(provider, lambda _: Bound("value"))
    def close():
        if fail[0]:
            raise RuntimeError("not fenced")
    runtime.register(consumer, lambda _: Bound("consumer", close))
    with pytest.raises(RuntimeError, match="not fenced"):
        runtime.unregister("provider")
    assert runtime.states["provider"] == "ACTIVE"
    assert runtime.states["consumer"] == "UNLOADING"
    fail[0] = False
    runtime.unregister("provider")
    assert runtime.states.get("consumer") == "PENDING"
    runtime.close()


def test_failed_start_retains_dependency_until_cleanup_succeeds():
    runtime = UnitRuntime(raise_on_failure=True)
    provider = Atom("provider", "state", "provider", ("provider@1",), owner="test")
    consumer = Atom("consumer", "logic", "consumer", ("consumer@1",), ("provider@1",))
    closed = []
    allow_close = False
    def fail_start():
        raise RuntimeError("start failed")
    def close_consumer():
        if not allow_close:
            raise RuntimeError("not fenced")
        closed.append("consumer")
    runtime.register(provider, lambda _: Bound("live", lambda: closed.append("provider")))
    with pytest.raises(RuntimeError, match="cleanup is still owned"):
        runtime.register(consumer, lambda _: Bound(None, close_consumer, fail_start))
    with pytest.raises(RuntimeError, match="not fenced"):
        runtime.close()
    assert not closed and runtime.states["provider"] == "ACTIVE"
    allow_close = True
    runtime.close()
    assert closed == ["consumer", "provider"]
