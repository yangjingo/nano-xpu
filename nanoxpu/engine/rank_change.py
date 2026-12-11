"""Epoch-fenced rank change barrier for an already-empty execution group.

Every rank prepares from the same generation-scoped base epoch. The coordinator
persists one irreversible decision, and no rank resumes until all ranks confirm
the same target identity and epoch. Uncertain outcomes fail-stop the whole group.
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


def _check_epoch(epoch, expected):
    if type(epoch) is not int or epoch != expected:
        raise ChangeUncertain("rank registry epoch does not match transaction")


def participate(connection, txid, base, target, apply, healthy, timeout, *,
                base_epoch, current_epoch):
    """Prepare on a rank owner thread and obey the coordinator's durable decision."""
    if type(base_epoch) is not int or base_epoch < 0 or not callable(current_epoch):
        raise ValueError("valid base epoch and epoch reader are required")
    target_epoch = base_epoch + 1
    deadline = monotonic() + timeout
    committed = False
    decision = None

    def before_commit():
        nonlocal decision
        _check_epoch(current_epoch(), base_epoch)
        connection.send((txid, "prepared", target, base_epoch))
        decision = receive(connection, deadline)
        if decision == (txid, "abort", base, base_epoch):
            raise ChangeRejected("coordinator aborted candidate")
        if decision != (txid, "commit", target, target_epoch):
            raise ChangeUncertain("invalid change decision")

    try:
        _check_epoch(current_epoch(), base_epoch)
        apply(before_commit)
        _check_epoch(current_epoch(), target_epoch)
        if decision != (txid, "commit", target, target_epoch) or not healthy(target):
            raise ChangeUncertain("rank did not commit requested identity and epoch")
        committed = True
    except Exception:
        if decision == (txid, "commit", target, target_epoch):
            connection.send((txid, "uncertain", target, target_epoch))
            raise ChangeUncertain("rank failed after commit decision")
        if decision is None:
            connection.send((txid, "rejected", base, base_epoch))
            decision = receive(connection, deadline)
        if (decision != (txid, "abort", base, base_epoch)
                or current_epoch() != base_epoch or not healthy(base)):
            connection.send((txid, "uncertain", base, current_epoch()))
            raise ChangeUncertain("rank could not restore base epoch")
    identity, epoch = (target, target_epoch) if committed else (base, base_epoch)
    connection.send((txid, "committed" if committed else "aborted", identity, epoch))
    if receive(connection, deadline) != (txid, "resume", identity, epoch):
        raise ChangeUncertain("rank did not receive matching resume")
    connection.send((txid, "resumed", identity, epoch))


def coordinate(peers, *, base, target, base_epoch, current_epoch, dispatch, apply,
               healthy, timeout=30, journal=None, generation="", plans=None,
               processes=(), trials=None):
    """Run in rank zero's owner thread; all ranks must cross one epoch fence.

    Only use with noncollective apply/verification. A commit decision is
    irreversible; any uncertainty requires fencing the whole execution group.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("positive rank transaction timeout required")
    if type(base_epoch) is not int or base_epoch < 0 or not callable(current_epoch):
        raise ValueError("valid base epoch and epoch reader are required")
    _check_epoch(current_epoch(), base_epoch)
    target_epoch = base_epoch + 1
    txid = uuid4().hex
    deadline = monotonic() + timeout
    committed = False
    dispatched = False

    if journal is not None:
        journal.begin(txid, base, target, generation=generation, plans=plans,
                      processes=processes, trials=trials, base_epoch=base_epoch,
                      target_epoch=target_epoch)

    def broadcast(phase, identity, epoch):
        for peer in peers:
            peer.send((txid, phase, identity, epoch))

    def gather(phase, identity, epoch):
        for peer in peers:
            response = receive(peer, deadline)
            if response != (txid, phase, identity, epoch):
                raise ChangeRejected(f"rank did not acknowledge {phase} at epoch {epoch}")

    def before_commit():
        nonlocal committed
        gather("prepared", target, base_epoch)
        _check_epoch(current_epoch(), base_epoch)
        # Once the decision may reach a peer, never attempt distributed abort.
        # A persistence error after rename may mean the decision is durable.
        committed = True
        if journal is not None:
            journal.decide(txid, "commit")
        broadcast("commit", target, target_epoch)

    try:
        dispatched = True
        dispatch(txid, timeout, base_epoch)
        result = apply(before_commit)
        _check_epoch(current_epoch(), target_epoch)
        if not committed:
            raise ChangeUncertain("local apply did not reach commit barrier")
        gather("committed", target, target_epoch)
        if not healthy(target):
            raise ChangeUncertain("local rank did not commit target")
        broadcast("resume", target, target_epoch)
        gather("resumed", target, target_epoch)
        if journal is not None:
            journal.resumed(txid, target, epoch=target_epoch)
        return {**result, "transaction_id": txid, "rank_count": len(peers) + 1,
                "epoch": target_epoch}
    except BaseException as exc:
        if committed or not dispatched:
            raise ChangeUncertain("rank transaction outcome uncertain; restart group") from exc
        try:
            if journal is not None:
                journal.decide(txid, "abort")
            broadcast("abort", base, base_epoch)
            for peer in peers:
                while True:
                    message = receive(peer, deadline)
                    if message == (txid, "aborted", base, base_epoch):
                        break
                    if message not in ((txid, "prepared", target, base_epoch),
                                       (txid, "rejected", base, base_epoch)):
                        raise ChangeUncertain("invalid abort acknowledgement")
            _check_epoch(current_epoch(), base_epoch)
            if not healthy(base):
                raise ChangeUncertain("local rank could not restore base")
            broadcast("resume", base, base_epoch)
            gather("resumed", base, base_epoch)
            if journal is not None:
                journal.resumed(txid, base, epoch=base_epoch)
        except BaseException as recovery:
            raise ChangeUncertain("rank rollback uncertain; restart group") from recovery
        raise ChangeRejected("all ranks restored base") from exc
