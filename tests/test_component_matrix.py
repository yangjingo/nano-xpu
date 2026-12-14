"""Every declared placement, synthetic resources only. Not a device or numeric gate."""
from dataclasses import replace

import pytest

from nanoxpu.atom_inventory import contracts, scope_plans
from nanoxpu.atom_registry import Provider, bind_registered
from nanoxpu.atoms import Bound, resolve

PLANS = scope_plans()
ROWS = contracts()["units"]


def test_startup_only_warmup_is_not_an_online_cpu_operator():
    warmup = ROWS["worker/cpu/tp1:warmup"]["registered_replacement"]
    assert warmup["action"] == "restart_group"
    assert "physical_kv" not in warmup["affected_atoms"]
    assert ROWS["worker/cpu/tp1:cpu_gqa"]["registered_replacement"]["state_actions"]["physical_kv"] == {
        "action": "retain_candidate", "kind": "state", "owner": "model-runner"}


def instances(runtime):
    rows = {a["id"]: a for a in runtime.snapshot()["atoms"]}
    result = {key: row["instance_id"] for key, row in rows.items()}
    assert len(set(result.values())) == len(rows) and None not in result.values()
    for atom in runtime.plan.atoms:
        row = rows[atom.id]
        assert row["status"] == "ACTIVE"
        for c in set(atom.requires) - set(atom.startup_only) - set(atom.by_value):
            provider = next(p for p in runtime.plan.atoms if c in p.provides)
            assert row["dependency_instances"][c] == result[provider.id]
    return result


@pytest.mark.parametrize("key", sorted(ROWS))
def test_each_registered_slot_reject_restore_commit_and_restart(key):
    row = ROWS[key]
    plan = PLANS[row["scope"]]
    contract = row["registered_replacement"]
    original = next(a for a in plan.atoms if a.id == row["definition"]["id"])
    alternative = replace(original, impl="test.independent")
    target = resolve([alternative if a == original else a for a in plan.atoms], plan.capabilities)
    owned = {}

    def factory(atom, fail=False):
        def build(deps):
            assert set(deps) == set(atom.requires)
            for c in atom.requires:
                assert deps[c] is owned[c]
            value = (atom.impl, object())
            def start():
                assert not set(atom.provides) & owned.keys()
                owned.update(dict.fromkeys(atom.provides, value))
                if fail:
                    raise RuntimeError("candidate rejected")
            def close():
                for c in atom.provides:
                    assert owned.pop(c) is value
            return Bound(value, close, start)
        return build

    factories = {a.id: factory(a) for a in plan.atoms}
    def start(selected, fail=False):
        provider = Provider(alternative, factory(alternative, fail))
        return bind_registered(plan, factories, selected=selected, alternatives=(provider,)).start()

    runtime = start(plan)
    initial = instances(runtime)
    ref = runtime.reference(original.provides[0])
    expected = set(contract["affected_atoms"])
    assert original.id in expected and set(original.tests) <= set(contract["required_tests"])
    if contract["action"] in ("empty_apply", "empty_policy_rebind"):
        def prepare():
            return runtime.prepare(target, base_identity=plan.identity, base_epoch=0,
                                   replacements={original.id: factory(alternative)}, rebuild_empty_state=("physical_kv",))
        prepared = prepare()
        assert prepared.affected == expected and initial == instances(runtime)
        with pytest.raises(ValueError, match="verification failed"):
            runtime.execute(prepared, quiesce=lambda: True, verify=lambda _: False)
        restored = instances(runtime)
        assert runtime.plan == plan and runtime.epoch == 0
        assert {k for k in restored if initial[k] != restored[k]} == expected
        assert runtime.get(original.provides[0])[0] == original.impl
        result = runtime.execute(prepare(), quiesce=lambda: True,
                                 verify=lambda values: values[original.provides[0]][0] == alternative.impl)
        assert runtime.plan == target and result["epoch"] == 1
        assert result["state_actions"] == contract["state_actions"]
        assert {k for k, v in instances(runtime).items() if restored[k] != v} == expected
    else:
        assert contract["action"] in ("cold_restart", "restart_group")
        assert all(s["action"] == "restart" for s in contract["state_actions"].values())
        assert ref.get()[0] == original.impl
    runtime.close()
    assert not owned
    with pytest.raises(RuntimeError):
        ref.get()
    with pytest.raises(RuntimeError, match="candidate rejected"):
        start(target, fail=True)
    assert not owned
    for chosen in (plan, target):
        fresh = start(chosen)
        assert not set(initial.values()) & set(instances(fresh).values())
        expected_impl = original.impl if chosen == plan else alternative.impl
        assert fresh.get(original.provides[0])[0] == expected_impl
        fresh.close()
        assert not owned
