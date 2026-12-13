from dataclasses import replace
import multiprocessing as mp
import time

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


def peer_main(conn, reject, result_conn, prepare_ok=None, started=None):
    runtime, old, new, state = build()
    if started is not None:
        started.set()
    txid, timeout, base_epoch = conn.recv()
    def apply(barrier):
        if prepare_ok is not None:
            result_conn.send("executing")
        return runtime.apply(new, base_identity=old.identity, base_epoch=base_epoch,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: not reject, before_commit=barrier)
    participate(conn, txid, old.identity, new.identity, apply,
                lambda identity: runtime.ready and runtime.plan.identity == identity,
                timeout, base_epoch=base_epoch, current_epoch=lambda: runtime.epoch,
                prepare=None if prepare_ok is None else lambda: prepare_ok)
    result_conn.send((runtime.get("logic@1"), runtime.get("state@1") is state, runtime.epoch))
    result_conn.close()
    runtime.close()
    conn.close()


@pytest.mark.parametrize("rejection", ["local", "peer", "execute", None])
def test_prepare_barrier_precedes_every_rank_execution(tmp_path, rejection):
    from nanoxpu.change_journal import ChangeJournal
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    result, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=peer_main, args=(child, rejection == "execute", writer, rejection != "peer"))
    process.start()
    writer.close()
    child.close()
    runtime, old, new, _ = build()
    journal = ChangeJournal(tmp_path / "decision.json")
    executed = []

    def apply(barrier):
        executed.append(True)
        return runtime.apply(new, base_identity=old.identity, base_epoch=0,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)

    def run():
        return coordinate([parent], base=old.identity, target=new.identity, base_epoch=0,
                          current_epoch=lambda: runtime.epoch,
                          dispatch=lambda *args: parent.send(args), prepare=lambda: rejection != "local",
                          apply=apply, healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
                          timeout=5, journal=journal)

    try:
        if rejection:
            with pytest.raises(ChangeRejected):
                run()
        else:
            assert run()["epoch"] == 1
        assert result.poll(5)
        if rejection in ("execute", None):
            assert executed and result.recv() == "executing"
        else:
            assert not executed
        assert result.poll(5)
        assert result.recv() == (("old", True, 0) if rejection else ("new", True, 1))
        process.join(5)
        assert process.exitcode == 0
        assert journal.read()["phase"] == "resumed"
        assert journal.read()["decision"] == ("abort" if rejection else "commit")
    finally:
        if process.is_alive():
            process.kill()
            process.join(5)
        runtime.close()
        result.close()
        parent.close()


@pytest.mark.parametrize("reject", [False, True])
def test_real_spawn_rank_transaction_commit_or_abort(reject):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    result_parent, result_child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=peer_main, args=(child, reject, result_child))
    process.start()
    child.close()
    result_child.close()
    runtime, old, new, state = build()
    base_epoch = runtime.epoch

    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, base_epoch=base_epoch,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)

    args = dict(base=old.identity, target=new.identity, base_epoch=base_epoch,
                current_epoch=lambda: runtime.epoch,
                dispatch=lambda tx, timeout, epoch: parent.send((tx, timeout, epoch)),
                apply=apply,
                healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
                timeout=10)
    try:
        if reject:
            with pytest.raises(ChangeRejected, match="restored base"):
                coordinate([parent], **args)
            assert runtime.get("logic@1") == "old"
            assert runtime.epoch == base_epoch
        else:
            result = coordinate([parent], **args)
            assert result["rank_count"] == 2
            assert result["epoch"] == base_epoch + 1
            assert runtime.get("logic@1") == "new"
            assert runtime.epoch == base_epoch + 1
        assert result_parent.poll(5)
        expected = ("old" if reject else "new", True, base_epoch if reject else base_epoch + 1)
        assert result_parent.recv() == expected
        assert runtime.get("state@1") is state
        process.join(5)
        assert process.exitcode == 0
    finally:
        runtime.close()
        if process.is_alive():
            process.kill()
            process.join(5)
        parent.close()
        result_parent.close()


def test_coordinator_keepalive_extends_prepared_rank_lease():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    result_parent, result_child = ctx.Pipe(duplex=False)
    started = ctx.Event()
    process = ctx.Process(target=peer_main, args=(child, False, result_child, None, started))
    process.start()
    child.close()
    result_child.close()
    runtime, old, new, state = build()
    base_epoch = runtime.epoch

    def apply(barrier):
        # Simulate a slow local candidate preparation while the peer is already Prepared.
        time.sleep(0.2)
        return runtime.apply(new, base_identity=old.identity, base_epoch=base_epoch,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)

    try:
        # The lease covers the transaction, not spawning an interpreter on Windows.
        assert started.wait(5)
        result = coordinate(
            [parent], base=old.identity, target=new.identity, base_epoch=base_epoch,
            current_epoch=lambda: runtime.epoch,
            dispatch=lambda tx, timeout, epoch: parent.send((tx, timeout, epoch)),
            apply=apply,
            healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
            timeout=0.05)
        assert result["epoch"] == 1
        assert runtime.epoch == 1
        assert result_parent.poll(5)
        assert result_parent.recv() == ("new", True, 1)
        process.join(5)
        assert process.exitcode == 0
    finally:
        runtime.close()
        if process.is_alive():
            process.kill()
            process.join(5)
        parent.close()
        result_parent.close()


def peer_epoch_mismatch(conn):
    runtime, old, new, _ = build()
    runtime.epoch = 1
    txid, timeout, base_epoch = conn.recv()
    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, base_epoch=base_epoch,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)
    with pytest.raises(ChangeUncertain):
        participate(conn, txid, old.identity, new.identity, apply,
                    lambda identity: runtime.ready and runtime.plan.identity == identity,
                    timeout, base_epoch=base_epoch, current_epoch=lambda: runtime.epoch)
    runtime.close()
    conn.close()


def test_rank_epoch_divergence_fails_group_closed_before_commit():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=peer_epoch_mismatch, args=(child,))
    process.start()
    child.close()
    runtime, old, new, _ = build()

    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, base_epoch=0,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)

    try:
        with pytest.raises(ChangeUncertain, match="restart group|rollback uncertain"):
            coordinate([parent], base=old.identity, target=new.identity, base_epoch=0,
                       current_epoch=lambda: runtime.epoch,
                       dispatch=lambda tx, timeout, epoch: parent.send((tx, timeout, epoch)),
                       apply=apply, healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
                       timeout=1)
        assert runtime.epoch == 0
        assert runtime.plan.identity == old.identity
        assert runtime.get("logic@1") == "old"
        process.join(5)
        assert process.exitcode == 0
    finally:
        runtime.close()
        if process.is_alive():
            process.kill()
            process.join(5)
        parent.close()


def peer_queries_coordinator_decision(conn, notify_conn):
    txid, timeout, base_epoch, base, target = conn.recv()
    conn.send((txid, "query_decision", base_epoch))
    while True:
        message = conn.recv()
        if message == (txid, "heartbeat", base_epoch):
            continue
        expected = (txid, "decision", "pending", base, base_epoch, base_epoch + 1)
        assert message == expected, f"unexpected QueryDecision response: {message!r}"
        break
    notify_conn.send(True)
    notify_conn.close()
    conn.send((txid, "prepared", target, base_epoch))
    while True:
        message = conn.recv()
        if message == (txid, "heartbeat", base_epoch):
            continue
        assert message == (txid, "commit", target, base_epoch + 1)
        break
    conn.send((txid, "committed", target, base_epoch + 1))
    while True:
        message = conn.recv()
        if message == (txid, "heartbeat", base_epoch):
            continue
        assert message == (txid, "resume", target, base_epoch + 1)
        break
    conn.send((txid, "resumed", target, base_epoch + 1))
    conn.close()


def test_coordinator_answers_query_decision_during_apply_and_commit(tmp_path):
    from nanoxpu.change_journal import ChangeJournal
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    notify_parent, notify_child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=peer_queries_coordinator_decision, args=(child, notify_child))
    process.start()
    child.close()
    notify_child.close()
    runtime, old, new, _ = build()
    journal = ChangeJournal(tmp_path / "query.json")

    def apply(barrier):
        assert notify_parent.poll(2)
        assert notify_parent.recv() is True
        return runtime.apply(new, base_identity=old.identity, base_epoch=0,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)

    try:
        result = coordinate(
            [parent], base=old.identity, target=new.identity, base_epoch=0,
            current_epoch=lambda: runtime.epoch,
            dispatch=lambda tx, timeout, epoch: parent.send((tx, timeout, epoch, old.identity, new.identity)),
            apply=apply, healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
            timeout=1, journal=journal)
        assert result["epoch"] == 1
        assert journal.query_decision(result["transaction_id"])["decision"] == "commit"
        process.join(5)
        assert process.exitcode == 0
    finally:
        runtime.close()
        if process.is_alive():
            process.kill()
            process.join(5)
        parent.close()
        notify_parent.close()


def test_stale_coordinator_epoch_rejects_before_dispatch():
    runtime, old, new, _ = build()
    dispatched = []
    try:
        with pytest.raises(ChangeUncertain, match="registry epoch"):
            coordinate([], base=old.identity, target=new.identity, base_epoch=1,
                       current_epoch=lambda: runtime.epoch,
                       dispatch=lambda *args: dispatched.append(args),
                       apply=lambda _: pytest.fail("must not apply"),
                       healthy=lambda identity: True, timeout=1)
        assert not dispatched
        assert runtime.epoch == 0
    finally:
        runtime.close()


def test_missing_ack_is_not_success_or_safe_rollback():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    runtime, old, new, _ = build()
    def apply(barrier):
        return runtime.apply(new, base_identity=old.identity, base_epoch=0,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)
    try:
        with pytest.raises(ChangeUncertain):
            coordinate([parent], base=old.identity, target=new.identity, base_epoch=0,
                       current_epoch=lambda: runtime.epoch, dispatch=lambda *_: None,
                       apply=apply, healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
                       timeout=0.05)
    finally:
        runtime.close()
        parent.close()
        child.close()


def peer_loses_commit_ack(conn):
    txid, base, target, base_epoch = conn.recv()
    conn.send((txid, "prepared", target, base_epoch))
    while True:
        message = conn.recv()
        if message == (txid, "heartbeat", base_epoch):
            continue
        assert message == (txid, "commit", target, base_epoch + 1)
        break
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
        return runtime.apply(new, base_identity=old.identity, base_epoch=0,
                             replacements={"logic": lambda _: Bound("new")},
                             quiesce=lambda: True, verify=lambda _: True, before_commit=barrier)
    try:
        with pytest.raises(ChangeUncertain, match="restart group"):
            coordinate([parent], base=old.identity, target=new.identity, base_epoch=0,
                       current_epoch=lambda: runtime.epoch,
                       dispatch=lambda tx, _, epoch: parent.send((tx, old.identity, new.identity, epoch)),
                       apply=apply, healthy=lambda identity: runtime.ready and runtime.plan.identity == identity,
                       timeout=10, journal=journal, generation="g1")
        assert journal.read()["decision"] == "commit"
        assert journal.read()["phase"] == "decided"
        assert journal.read()["base_epoch"] == 0
        assert journal.read()["target_epoch"] == 1
        assert journal.recovery_target() == new.identity
        assert journal.query_decision(journal.read()["txid"])["decision"] == "commit"
        # The caller must fail the group closed, not try to resume the old identity.
        assert runtime.plan.identity == new.identity
        assert runtime.get("logic@1") == "new"
        assert runtime.epoch == 1
    finally:
        runtime.close()
        parent.close()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
