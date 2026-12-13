import json
from dataclasses import replace
from threading import Thread
import pytest

from nanoxpu.atoms import Atom, Bound, Bindings, resolve, change_plan, candidate_identity
from nanoxpu.atom_catalog import BLOCKS, PREFILL, REQUESTS, DECODE, SCHEDULER, scheduler_plan, CUDA_PLATFORM, cuda_platform_plan
from nanoxpu.cli import main
from nanoxpu.engine.policy import FCFSPrefill, PrefillSnapshot, checked_admission


def test_resolve_identity_and_reject_invalid_graphs():
    p = scheduler_plan()
    assert p.identity == resolve(tuple(reversed(p.atoms))).identity
    assert [a.id for a in p.atoms][-1] == "scheduler"
    with pytest.raises(ValueError, match="duplicate provider"):
        resolve((BLOCKS, replace(BLOCKS, id="other")))
    with pytest.raises(ValueError, match="missing contracts"):
        resolve((SCHEDULER, PREFILL))
    with pytest.raises(ValueError, match="cyclic"):
        resolve((replace(BLOCKS, requires=("sched.step@1",)), PREFILL, REQUESTS, DECODE, SCHEDULER))
    with pytest.raises(ValueError, match="capability"):
        resolve((replace(PREFILL, capabilities=("npu",)),))


def test_change_propagates_to_artifact():
    graph = Atom("graph", "artifact", "test.graph", ("graph@1",), ("sched.step@1",), owner="runner")
    old = resolve(scheduler_plan().atoms + (graph,))
    new = resolve(tuple(replace(a, impl="test.candidate") if a.id == PREFILL.id else a for a in old.atoms))
    change = change_plan(old, new)
    assert change["affected_atoms"] == ["graph", "prefill", "scheduler"]
    assert change["invalidate_artifacts"] == ["graph"]
    assert change["retained_state"] == []
    assert change["unchanged_state_candidates"] == ["blocks", "requests"]
    assert change_plan(old, old)["action"] == "no_change"


def test_bindings_cleanup_failure_keeps_dependencies_and_can_retry():
    events = []
    fail = [True]
    def close_sched():
        if fail[0]:
            raise RuntimeError("not fenced")
        events.append("scheduler")
    b = Bindings(scheduler_plan(), {
        "requests": lambda _: Bound(None),
        "decode": lambda _: Bound(None),
        "blocks": lambda _: Bound("pool", lambda: events.append("blocks")),
        "prefill": lambda _: Bound("policy", lambda: events.append("prefill")),
        "scheduler": lambda deps: Bound((deps["kv.blocks@1"], deps["sched.prefill@1"]), close_sched),
    }).start()
    assert b.get("sched.step@1") == ("pool", "policy")
    with pytest.raises(RuntimeError, match="not fenced"):
        b.close()
    assert events == []
    fail[0] = False
    b.close()
    assert events == ["scheduler", "prefill", "blocks"]
    b.close()


def test_init_failure_unwinds():
    events = []
    def fail(_):
        raise RuntimeError("init failure")
    b = Bindings(scheduler_plan(), {
        "requests": lambda _: Bound(None),
        "decode": lambda _: Bound(None),
        "blocks": lambda _: Bound(None, lambda: events.append("blocks")),
        "prefill": lambda _: Bound(None, lambda: events.append("prefill")),
        "scheduler": fail,
    })
    with pytest.raises(RuntimeError, match="init failure"):
        b.start()
    assert events == ["prefill", "blocks"]
    assert b.closed


def test_owner_thread_and_inspection(capsys):
    b = Bindings(scheduler_plan(), {a.id: lambda _: Bound(None) for a in scheduler_plan().atoms}).start()
    errors = []
    def other():
        try:
            b.close()
        except RuntimeError as exc:
            errors.append(str(exc))
    t = Thread(target=other)
    t.start()
    t.join()
    assert errors and b.ready
    b.close()
    main(["inspect", "atoms"])
    obj = json.loads(capsys.readouterr().out)
    assert obj["scope"] == "builtin-scheduler"
    assert obj["plan_identity"] == scheduler_plan().identity


def test_policy_snapshot_validation():
    assert checked_admission(FCFSPrefill(), PrefillSnapshot(4, 10, 0)) == 4
    assert checked_admission(FCFSPrefill(), PrefillSnapshot(4, 10, 1)) == 0
    class Invalid:
        def admit(self, snapshot):
            return 5
    with pytest.raises(ValueError, match="invalid prefill"):
        checked_admission(Invalid(), PrefillSnapshot(4, 10, 0))


def test_candidate_identity_binds_all_provenance():
    fields = dict(source="source", config="config", model="model", vendor="vendor", topology="topology")
    p = scheduler_plan()
    baseline = candidate_identity(p, **fields)
    for k in fields:
        assert candidate_identity(p, **{**fields, k: "changed"}) != baseline
    with pytest.raises(ValueError):
        candidate_identity(p, **{**fields, "model": ""})


def test_cuda_lifecycle_atom_with_fake_device():
    from types import SimpleNamespace
    from nanoxpu.platform import CUDAPlatform
    calls = []
    dist = SimpleNamespace(init_process_group=lambda *a, **kw: calls.append(("init", a, kw)),
                           destroy_process_group=lambda: calls.append("destroy"))
    torch = SimpleNamespace(cuda=SimpleNamespace(set_device=lambda rank: calls.append(("device", rank)),
                                                 synchronize=lambda: calls.append("sync")))
    config = SimpleNamespace(distributed_port=12345, tensor_parallel_size=2)
    def bind(_):
        p = CUDAPlatform(torch, dist)
        p.start(config, 1)
        return Bound(p, p.close)
    bindings = Bindings(cuda_platform_plan(), {CUDA_PLATFORM.id: bind}).start()
    assert bindings.get("platform.cuda.lifecycle@1").torch is torch
    bindings.close()
    assert calls == [("init", ("nccl", "tcp://localhost:12345"), {"world_size": 2, "rank": 1}),
                     ("device", 1), "sync", "destroy"]


def test_partial_start_failure_is_owned_and_failed_close_retains_provider():
    events = []
    fail_close = [True]

    def start():
        events.append("start")
        raise RuntimeError("partial startup")

    def close():
        events.append("close")
        if fail_close[0]:
            raise RuntimeError("cannot fence startup")

    b = Bindings(scheduler_plan(), {
        "requests": lambda _: Bound(None),
        "decode": lambda _: Bound(None),
        "blocks": lambda _: Bound("pool", lambda: events.append("blocks")),
        "prefill": lambda _: Bound("policy", lambda: events.append("prefill")),
        "scheduler": lambda _: Bound(None, close=close, start=start),
    })
    with pytest.raises(RuntimeError, match="cannot fence startup"):
        b.start()
    assert events == ["start", "close"]
    assert not b.ready and not b.closed
    fail_close[0] = False
    b.close()
    assert events == ["start", "close", "close", "prefill", "blocks"]
    assert b.closed


def test_runtime_snapshot_reports_actual_binding_and_cleanup_status():
    plan = scheduler_plan()
    b = Bindings(plan, {a.id: lambda _: Bound(None) for a in plan.atoms})
    assert {a["status"] for a in b.snapshot()["atoms"]} == {"PENDING"}
    b.start()
    snap = b.snapshot()
    assert snap["ready"] and snap["plan_identity"] == plan.identity
    assert {a["status"] for a in snap["atoms"]} == {"ACTIVE"}
    b.close()
    assert {a["status"] for a in b.snapshot()["atoms"]} == {"DISPOSED"}
    assert b.snapshot()["instance_id"] == snap["instance_id"]
