import pytest

from nanoxpu.atoms import Atom, Bound, resolve
from nanoxpu.unit_runtime import UnitRuntime


def test_registry_epoch_is_monotonic_and_reported_by_runtime_snapshots():
    runtime = UnitRuntime()
    provider = Atom("provider", "state", "provider", ("provider@1",), owner="test")
    plan = resolve((provider,))

    assert runtime.snapshot()["registry_epoch"] == 0
    assert runtime.plan_snapshot(plan)["registry_epoch"] == 0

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
