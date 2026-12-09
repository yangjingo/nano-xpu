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
