from dataclasses import replace
import pytest

from nanoxpu.atoms import Atom, Bound, Bindings, resolve


STATE = Atom("state", "state", "test.state", ("state@1",), owner="cpu")
LOGIC = Atom("logic", "logic", "test.old", ("logic@1",), ("state@1",))
GRAPH = Atom("graph", "artifact", "test.graph", ("graph@1",), ("logic@1",), owner="cpu")


def runtime():
    events = []
    state = object()
    def factory(name, value):
        return Bound(value, close=lambda: events.append("close:" + name),
                     start=lambda: events.append("start:" + name))
    old = resolve((STATE, LOGIC, GRAPH))
    bindings = Bindings(old, {
        "state": lambda _: factory("state", state),
        "logic": lambda d: factory("old", ("old", d["state@1"])),
        "graph": lambda d: factory("graph", d["logic@1"]),
    }).start()
    new = resolve((STATE, replace(LOGIC, impl="test.new"), GRAPH))
    return bindings, new, state, events, factory


def test_empty_apply_retains_state_rebuilds_artifact_and_instance_identity():
    b, new, state, events, factory = runtime()
    before = {a["id"]: a["instance_id"] for a in b.snapshot()["atoms"]}
    report = b.apply(new, base_identity=b.plan.identity,
                     replacements={"logic": lambda d: factory("new", ("new", d["state@1"]))},
                     quiesce=lambda: True, verify=lambda d: d["graph@1"] == ("new", state))
    after = {a["id"]: a["instance_id"] for a in b.snapshot()["atoms"]}
    assert report["retained_state"] == ["state"]
    assert report["invalidate_artifacts"] == ["graph"]
    assert before["state"] == after["state"]
    assert before["logic"] != after["logic"] and before["graph"] != after["graph"]
    assert events[-4:] == ["close:graph", "close:old", "start:new", "start:graph"]
    assert b.get("state@1") is state
    b.close()
    assert events[-3:] == ["close:graph", "close:new", "close:state"]


def test_prepare_never_unloads_and_execute_consumes_only_its_own_ticket():
    b, target, state, events, _ = runtime()
    other, *_ = runtime()
    base = b.plan.identity
    before = b.snapshot()
    changes = {"logic": lambda d: Bound(("v2", d["state@1"]))}
    def prepare():
        return b.prepare(target, base_identity=base, replacements=changes, base_epoch=0)
    cancelled = prepare()
    assert cancelled.affected == {"logic", "graph"}
    assert b.get("graph@1") == ("old", state) and b.snapshot() == before
    with pytest.raises(RuntimeError, match="unavailable"):
        prepare()
    with pytest.raises(ValueError, match="foreign"):
        other.execute(cancelled, quiesce=lambda: True, verify=lambda _: True)
    b.abort(cancelled)
    with pytest.raises(ValueError, match="stale"):
        b.execute(cancelled, quiesce=lambda: True, verify=lambda _: True)
    refused = prepare()
    with pytest.raises(RuntimeError, match="quiescence"):
        b.execute(refused, quiesce=lambda: False, verify=lambda _: True)
    assert b.snapshot() == before and events == ["start:state", "start:old", "start:graph"]
    pending = prepare()
    changes.clear()
    result = b.execute(pending, quiesce=lambda: True, verify=lambda d: d["graph@1"] == ("v2", state))
    assert result["epoch"] == 1
    with pytest.raises(ValueError, match="stale"):
        b.execute(pending, quiesce=lambda: True, verify=lambda _: True)
    b.close()
    other.close()


def test_rejected_candidate_reconstructs_old_logic_and_keeps_state():
    b, new, state, events, factory = runtime()
    old = b.plan.identity
    with pytest.raises(ValueError, match="verification failed"):
        b.apply(new, base_identity=old,
                replacements={"logic": lambda d: factory("new", ("new", d["state@1"]))},
                quiesce=lambda: True, verify=lambda d: False)
    assert b.ready and b.plan.identity == old and b.get("graph@1") == ("old", state)
    assert events[-4:] == ["close:graph", "close:new", "start:old", "start:graph"]
    b.close()


def test_partial_candidate_cleanup_failure_stays_unavailable_and_keeps_state():
    b, new, state, events, _ = runtime()
    def fail():
        raise RuntimeError("not fenced")
    with pytest.raises(RuntimeError, match="not fenced"):
        b.apply(new, base_identity=b.plan.identity,
                replacements={"logic": lambda _: Bound(None, close=fail, start=lambda: None)},
                quiesce=lambda: True, verify=lambda d: False)
    assert not b.ready and "close:state" not in events
    with pytest.raises(RuntimeError):
        b.get("state@1")


def test_state_rebuild_requires_explicit_authorization_and_busy_refuses():
    b, new, state, events, factory = runtime()
    base = b.plan.identity
    with pytest.raises(RuntimeError, match="quiescence"):
        b.apply(new, base_identity=base, replacements={"logic": lambda _: factory("new", None)},
                quiesce=lambda: False, verify=lambda _: True)
    assert b.ready and events == ["start:state", "start:old", "start:graph"]
    candidate = resolve((replace(STATE, impl="test.newstate"), LOGIC, GRAPH))
    with pytest.raises(ValueError, match="empty rebuild"):
        b.apply(candidate, base_identity=base, replacements={"state": lambda _: Bound(object())},
                quiesce=lambda: True, verify=lambda _: True)
    assert b.get("state@1") is state
    b.close()


@pytest.mark.parametrize("update", [{"owner": "other"}, {"impl": "other"}, {"kind": "logic", "owner": ""}])
def test_authorization_cannot_override_state_owner_or_layout_change(update):
    b, _, state, events, _ = runtime()
    candidate = resolve((replace(STATE, **update), LOGIC, GRAPH))
    with pytest.raises(ValueError, match="requires restart"):
        b.prepare(candidate, base_identity=b.plan.identity, replacements={"state": lambda _: Bound(object())},
                  rebuild_empty_state=("state",))
    assert b.get("state@1") is state and b.epoch == 0
    assert events == ["start:state", "start:old", "start:graph"]
    b.close()


def test_compatible_state_rebuild_is_explicit_and_reported_with_its_owner():
    upstream = Atom("op", "logic", "old", ("op@1",))
    state = replace(STATE, requires=("op@1",))
    original = resolve((upstream, state, LOGIC, GRAPH))
    target = resolve((replace(upstream, impl="new"), state, LOGIC, GRAPH))
    factories = {a.id: lambda _: Bound(object()) for a in original.atoms}
    b = Bindings(original, factories).start()
    old = b.get("state@1")
    change = dict(base_identity=original.identity, replacements={"op": lambda _: Bound(object())})
    with pytest.raises(ValueError, match="empty rebuild"):
        b.prepare(target, **change)
    result = b.apply(target, **change, quiesce=lambda: True, verify=lambda _: True, rebuild_empty_state=("state",))
    assert b.get("state@1") is not old and not result["retained_state"]
    assert result["state_actions"] == {
        "state": {"owner": "cpu", "kind": "state", "action": "rebuild_empty"},
        "graph": {"owner": "cpu", "kind": "artifact", "action": "invalidate_rebuild"}}
    b.close()
