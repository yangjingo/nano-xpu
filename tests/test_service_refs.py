from dataclasses import replace
import pytest
from nanoxpu.atoms import Atom, Bound, Bindings, resolve


@pytest.mark.parametrize("accept", [True, False])
def test_retained_provider_does_not_keep_disposed_consumer_handle_alive(accept):
    state = Atom("state", "state", "cache", ("kv@1",), owner="scheduler")
    logic = Atom("logic", "logic", "old", ("op@1",), ("kv@1",))
    target = resolve((state, replace(logic, impl="new")))
    refs = []
    def factory(deps):
        ref = deps.context.reference("kv@1")
        refs.append(ref)
        return Bound(ref)
    b = Bindings(resolve((state, logic)), {"state": lambda _: Bound(42), "logic": factory}).start()
    provider = b.reference("kv@1")
    previous = b.get("op@1")
    assert previous.get() == 42
    def apply():
        b.apply(target, base_identity=b.plan.identity, replacements={"logic": factory},
                quiesce=lambda: True, verify=lambda values: values["op@1"].get() == 42 and accept)
    if accept:
        apply()
    else:
        with pytest.raises(ValueError, match="verification failed"):
            apply()
    assert b.get("op@1").get() == provider.get() == 42
    for stale in refs[:-1]:
        with pytest.raises(RuntimeError, match="stale service reference: consumer"):
            stale.get()
    b.close()


def test_dependency_instances_and_stale_handles_across_reload_and_rollback():
    state = Atom("state", "state", "state", ("state@1",), owner="test")
    logic = Atom("logic", "logic", "old", ("logic@1",), ("state@1",))
    user = Atom("user", "logic", "user", ("user@1",), ("logic@1",))
    base = resolve((state, logic, user))
    target = resolve((state, replace(logic, impl="new"), user))
    obj = object()
    b = Bindings(base, {"state": lambda _: Bound(obj),
                        "logic": lambda _: Bound(lambda: "old"),
                        "user": lambda d: Bound(d["logic@1"])}).start()
    stable, obsolete = b.reference("state@1"), b.reference("user@1")
    before = {a["id"]: a for a in b.snapshot()["atoms"]}
    args = dict(base_identity=base.identity, replacements={"logic": lambda _: Bound(lambda: "new")},
                quiesce=lambda: True)
    with pytest.raises(ValueError, match="verification failed"):
        b.apply(target, **args, verify=lambda _: False)
    assert stable.get() is obj
    with pytest.raises(RuntimeError, match="stale service reference"):
        obsolete()
    assert b.reference("user@1")() == "old"
    b.apply(target, **args, verify=lambda _: True)
    after = {a["id"]: a for a in b.snapshot()["atoms"]}
    assert after["state"]["instance_id"] == before["state"]["instance_id"]
    assert after["logic"]["dependency_instances"]["state@1"] == after["state"]["instance_id"]
    assert after["user"]["dependency_instances"]["logic@1"] == after["logic"]["instance_id"]
    assert b.reference("user@1")() == "new"
    b.close()
    with pytest.raises(RuntimeError, match="stale service reference"):
        stable.get()
