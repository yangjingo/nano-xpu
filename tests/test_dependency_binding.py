from dataclasses import replace
from nanoxpu.atoms import Atom, Bound, Bindings, resolve, change_plan
from nanoxpu.atom_manifest import parse_manifest
import pytest


def test_startup_order_does_not_invalidate_independent_transport():
    step = Atom("step", "logic", "old", ("step@1",))
    channel = Atom("channel", "state", "channel", ("channel@1",), ("step@1",),
                   owner="worker", startup_only=("step@1",))
    old = resolve((channel, step))
    target = resolve((channel, replace(step, impl="new")))
    assert parse_manifest(target.public_dict()) == target
    assert change_plan(old, target)["affected_atoms"] == ["step"]
    events = []
    resource = object()
    runtime = Bindings(old, {
        "step": lambda _: Bound("old", lambda: events.append("old")),
        "channel": lambda _: Bound(resource, lambda: events.append("channel")),
    }).start()
    report = runtime.apply(target, base_identity=old.identity,
                           replacements={"step": lambda _: Bound("new", lambda: events.append("new"))},
                           quiesce=lambda: True, verify=lambda _: True)
    assert report["retained_state"] == ["channel"]
    assert runtime.get("channel@1") is resource
    runtime.close()
    assert events == ["old", "channel", "new"]


def test_startup_only_cannot_declare_undeclared_edge():
    with pytest.raises(ValueError, match="startup-only"):
        Atom("a", "logic", "impl", ("a@1",), startup_only=("missing@1",))
