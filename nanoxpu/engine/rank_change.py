"""Rank change barrier for an already-empty execution group.

No rank resumes until every rank has acknowledged the same committed identity.
A lost decision/ack is fail-stop, not a claim that distributed rollback succeeded.
Transport is private multiprocessing IPC; no untrusted code loading.
"""
from time import monotonic
import math
from uuid import uuid4


class ChangeRejected(RuntimeError):
    pass


class ChangeUncertain(RuntimeError):
    pass


def receive(connection, deadline):
    if not connection.poll(max(0, deadline - monotonic())):
        raise ChangeUncertain("rank change acknowledgement timed out")
    try:
        return connection.recv()
    except (EOFError, OSError) as exc:
        raise ChangeUncertain("rank change transport lost") from exc


def participate(connection, txid, base, target, apply, healthy, timeout):
    """Run in the rank owner thread. apply(before_commit) must rollback on rejection."""
    deadline = monotonic() + timeout
    committed = False
    decision = None

    def before_commit():
        nonlocal decision
        connection.send((txid, "prepared", target))
        decision = receive(connection, deadline)
        if decision == (txid, "abort", base):
            raise ChangeRejected("coordinator aborted candidate")
        if decision != (txid, "commit", target):
            raise ChangeUncertain("invalid change decision")

    try:
        apply(before_commit)
        if decision != (txid, "commit", target) or not healthy(target):
            raise ChangeUncertain("rank did not commit requested identity")
        committed = True
    except Exception:
        if decision == (txid, "commit", target):
            connection.send((txid, "uncertain", target))
            raise ChangeUncertain("rank failed after commit decision")
        if decision is None:
            connection.send((txid, "rejected", base))
            decision = receive(connection, deadline)
        if decision != (txid, "abort", base) or not healthy(base):
            connection.send((txid, "uncertain", base))
            raise ChangeUncertain("rank could not restore base")
    identity = target if committed else base
    connection.send((txid, "committed" if committed else "aborted", identity))
    if receive(connection, deadline) != (txid, "resume", identity):
        raise ChangeUncertain("rank did not receive matching resume")
    connection.send((txid, "resumed", identity))


def coordinate(peers, *, base, target, dispatch, apply, healthy, timeout=30, journal=None, generation="", plans=None, processes=(), trials=None):
    """Run in rank zero's owner thread; dispatch starts peer owner-thread apply.

    Only use with noncollective apply/verification. A commit decision is
    irreversible; any uncertainty requires fencing the whole execution group.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("positive rank transaction timeout required")
    txid = uuid4().hex
    deadline = monotonic() + timeout
    committed = False
    dispatched = False

    if journal is not None:
        journal.begin(txid, base, target, generation=generation, plans=plans, processes=processes, trials=trials)

    def broadcast(phase, identity):
        for peer in peers:
            peer.send((txid, phase, identity))

    def gather(phase, identity):
        for peer in peers:
            response = receive(peer, deadline)
            if response != (txid, phase, identity):
                raise ChangeRejected(f"rank did not acknowledge {phase}")

    def before_commit():
        nonlocal committed
        gather("prepared", target)
        # Once the decision may reach a peer, never attempt distributed abort.
        # A persistence error after rename may mean the decision is durable.
        # Treat an attempted commit as irreversible, even when fsync fails.
        committed = True
        if journal is not None:
            journal.decide(txid, "commit")
        broadcast("commit", target)

    try:
        dispatched = True
        dispatch(txid, timeout)
        result = apply(before_commit)
        if not committed:
            raise ChangeUncertain("local apply did not reach commit barrier")
        gather("committed", target)
        if not healthy(target):
            raise ChangeUncertain("local rank did not commit target")
        broadcast("resume", target)
        gather("resumed", target)
        if journal is not None:
            journal.resumed(txid, target)
        return {**result, "transaction_id": txid, "rank_count": len(peers) + 1}
    except BaseException as exc:
        if committed or not dispatched:
            raise ChangeUncertain("rank transaction outcome uncertain; restart group") from exc
        try:
            # Some peers can still be preparing. Pipe ordering lets them consume
            # the abort after acknowledging prepare or rejection.
            if journal is not None:
                journal.decide(txid, "abort")
            broadcast("abort", base)
            for peer in peers:
                while True:
                    message = receive(peer, deadline)
                    if message == (txid, "aborted", base):
                        break
                    if message not in ((txid, "prepared", target), (txid, "rejected", base)):
                        raise ChangeUncertain("invalid abort acknowledgement")
            if not healthy(base):
                raise ChangeUncertain("local rank could not restore base")
            broadcast("resume", base)
            gather("resumed", base)
            if journal is not None:
                journal.resumed(txid, base)
        except BaseException as recovery:
            raise ChangeUncertain("rank rollback uncertain; restart group") from recovery
        raise ChangeRejected("all ranks restored base") from exc
