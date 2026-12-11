from dataclasses import replace
import multiprocessing as mp

import pytest

from nanoxpu.atoms import Atom, Bound, Bindings, resolve
from nanoxpu.engine.rank_change import coordinate, participate, ChangeRejected, ChangeUncertain


def build():
    state = Atom("state", "state", "state", ("state@1",), owner="rank")
    logic = Atom("logic", "logic", "old", ("logic@1",), ("state@1",))
    old = resolve((state, logic))
    new = resolve((state, replace(logic, impl="new")))
    obj = object()
    runtime = Bindings(old, {"state": lambda _: Bound(obj), "logic": lambda _: Bound("old")}).start()
    return runtime, old, new, obj


def peer_main(conn, reject):
    runtime, old, new, state = build()
    txid, timeout = conn.recv()
    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: not reject, before_commit=barrier)
    participate(conn, txid, old.identity, new.identity, apply,
                lambda identity: runtime.ready and runtime.plan.identity == identity, timeout)
    conn.send((runtime.get("logic@1"), runtime.get("state@1") is state))
    runtime.close()
    conn.close()


@pytest.mark.parametrize("reject", [False, True])
def test_real_spawn_rank_transaction_commit_or_abort(reject):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=peer_main, args=(child, reject))
    process.start()
    child.close()
    runtime, old, new, state = build()
    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)
    args = dict(base=old.identity, target=new.identity,
                dispatch=lambda tx, timeout: parent.send((tx, timeout)), apply=apply,
                healthy=lambda identity: runtime.ready and runtime.plan.identity == identity, timeout=10)
    try:
        if reject:
            with pytest.raises(ChangeRejected, match="restored base"):
                coordinate([parent], **args)
            assert runtime.get("logic@1") == "old"
        else:
            assert coordinate([parent], **args)["rank_count"] == 2
            assert runtime.get("logic@1") == "new"
        assert parent.poll(5)
        assert parent.recv() == ("old" if reject else "new", True)
        assert runtime.get("state@1") is state
        process.join(5)
        assert process.exitcode == 0
    finally:
        runtime.close()
        if process.is_alive():
            process.kill()
            process.join(5)
        parent.close()


def test_missing_ack_is_not_success_or_safe_rollback():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    runtime, old, new, _ = build()
    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)
    try:
        with pytest.raises(ChangeUncertain):
            coordinate([parent], base=old.identity, target=new.identity, dispatch=lambda *_: None,
                       apply=apply, healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
                       timeout=0.05)
    finally:
        runtime.close()
        parent.close()
        child.close()


def peer_loses_commit_ack(conn):
    txid, base, target = conn.recv()
    conn.send((txid, "prepared", target))
    assert conn.recv() == (txid, "commit", target)
    conn.close()  # Simulate rank death immediately after the commit decision.


def test_lost_commit_ack_never_rolls_back_committed_local_rank(tmp_path):
    from nanoxpu.change_journal import ChangeJournal
    journal = ChangeJournal(tmp_path / "decision.json")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=peer_loses_commit_ack, args=(child,))
    process.start()
    child.close()
    runtime, old, new, _ = build()

    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)
    try:
        with pytest.raises(ChangeUncertain, match="restart group"):
            coordinate([parent], base=old.identity, target=new.identity,
                       dispatch=lambda tx, _: parent.send((tx, old.identity, new.identity)),
                       apply=apply, healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
                       timeout=10, journal=journal, generation="g1")
        assert journal.read()["decision"] == "commit"
        assert journal.read()["phase"] == "decided"
        assert journal.recovery_target() == new.identity
        # The caller must fail the group closed, not try to resume the old identity.
        assert runtime.plan.identity == new.identity
        assert runtime.get("logic@1") == "new"
    finally:
        runtime.close()
        parent.close()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
