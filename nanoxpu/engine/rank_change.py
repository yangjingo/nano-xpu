"""Epoch-fenced rank change barrier for an already-empty execution group."""
from queue import Empty, Queue
from time import monotonic
import math
from threading import Event, Lock, Thread, current_thread
from uuid import uuid4
from nanoxpu.atoms import DecisionUncertain


class ChangeRejected(RuntimeError):
    pass


class ChangeUncertain(DecisionUncertain):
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


def _receive_control(connection, txid, base, target, base_epoch, target_epoch,
                     timeout, *, awaiting_decision, resuming=False):
    deadline = monotonic() + timeout
    while True:
        try:
            message = receive(connection, deadline)
        except ChangeUncertain:
            try:
                connection.send((txid, "query_decision", base_epoch))
                message = receive(connection, monotonic() + timeout)
            except (EOFError, OSError, ChangeUncertain) as exc:
                raise ChangeUncertain("coordinator did not answer QueryDecision") from exc
            if not (isinstance(message, tuple) and len(message) == 6
                    and message[0] == txid and message[1] == "decision"):
                raise ChangeUncertain("coordinator returned an invalid QueryDecision")
            decision, identity, query_base, query_target = message[2:]
            if decision == "unknown":
                raise ChangeUncertain("coordinator decision is unknown; keep rank fenced")
            if (type(query_base) is not int or type(query_target) is not int
                    or (query_base, query_target) != (base_epoch, target_epoch)):
                raise ChangeUncertain("QueryDecision epoch does not match transaction")
            if decision == "pending" and identity == base and not resuming:
                deadline = monotonic() + timeout
                continue
            if decision == "commit" and identity == target and (awaiting_decision or resuming):
                if awaiting_decision:
                    return (txid, "commit", target, target_epoch)
                deadline = monotonic() + timeout
                continue
            if decision == "abort" and identity == base:
                if not resuming:
                    return (txid, "abort", base, base_epoch)
                deadline = monotonic() + timeout
                continue
            raise ChangeUncertain("QueryDecision identity or state is inconsistent")
        if not isinstance(message, tuple) or not message or type(message[-1]) is not int:
            raise ChangeUncertain("malformed rank control message")
        if message in ((txid, "heartbeat", base_epoch), (txid, "heartbeat", target_epoch)):
            deadline = monotonic() + timeout
            continue
        return message


def participate(connection, txid, base, target, apply, healthy, timeout, *,
                base_epoch, current_epoch, prepare=None):
    """Prepare on a rank owner thread and obey the coordinator's durable decision."""
    if type(base_epoch) is not int or base_epoch < 0 or not callable(current_epoch):
        raise ValueError("valid base epoch and epoch reader are required")
    target_epoch = base_epoch + 1
    committed = False
    decision = None

    def before_commit():
        nonlocal decision
        _check_epoch(current_epoch(), base_epoch)
        try:
            connection.send((txid, "executed" if prepare is not None else "prepared", target, base_epoch))
        except (EOFError, OSError, ValueError) as exc:
            raise ChangeUncertain("lost connection at commit barrier") from exc
        decision = _receive_control(connection, txid, base, target, base_epoch,
                                    target_epoch, timeout, awaiting_decision=True)
        if decision == (txid, "abort", base, base_epoch):
            raise ChangeRejected("coordinator aborted candidate")
        if decision != (txid, "commit", target, target_epoch):
            raise ChangeUncertain("invalid change decision")

    try:
        _check_epoch(current_epoch(), base_epoch)
        if prepare is not None:
            if prepare() is not True or healthy(base) is not True:
                raise ChangeRejected("rank preflight rejected")
            _check_epoch(current_epoch(), base_epoch)
            connection.send((txid, "prepared", target, base_epoch))
            decision = _receive_control(connection, txid, base, target, base_epoch,
                                        target_epoch, timeout, awaiting_decision=False)
            if decision == (txid, "abort", base, base_epoch):
                raise ChangeRejected("coordinator rejected prepare")
            if decision != (txid, "execute", target, base_epoch):
                raise ChangeUncertain("invalid execute barrier")
            decision = None
        apply(before_commit)
        _check_epoch(current_epoch(), target_epoch)
        if decision != (txid, "commit", target, target_epoch) or not healthy(target):
            raise ChangeUncertain("rank did not commit requested identity and epoch")
        committed = True
    except ChangeUncertain:
        try:
            connection.send((txid, "uncertain", base, current_epoch()))
        except (EOFError, OSError):
            pass
        raise
    except Exception:
        if decision == (txid, "commit", target, target_epoch):
            connection.send((txid, "uncertain", target, target_epoch))
            raise ChangeUncertain("rank failed after commit decision")
        if decision is None:
            connection.send((txid, "rejected", base, base_epoch))
            decision = _receive_control(connection, txid, base, target, base_epoch,
                                        target_epoch, timeout, awaiting_decision=True)
        if (decision != (txid, "abort", base, base_epoch)
                or current_epoch() != base_epoch or not healthy(base)):
            connection.send((txid, "uncertain", base, current_epoch()))
            raise ChangeUncertain("rank could not restore base epoch")
    identity, epoch = (target, target_epoch) if committed else (base, base_epoch)
    connection.send((txid, "committed" if committed else "aborted", identity, epoch))
    if _receive_control(connection, txid, base, target, base_epoch, target_epoch,
                        timeout, awaiting_decision=False, resuming=True) != (txid, "resume", identity, epoch):
        raise ChangeUncertain("rank did not receive matching resume")
    connection.send((txid, "resumed", identity, epoch))


def coordinate(peers, *, base, target, base_epoch, current_epoch, dispatch, apply,
               healthy, timeout=30, journal=None, generation="", plans=None,
               processes=(), trials=None, prepare=None, step_epoch=None, context=None):
    """Run in rank zero's owner thread; all ranks must cross one epoch fence.

    Prepare/commit acknowledgements are multiplexed with QueryDecision requests.
    Any uncertain post-decision outcome fences the whole execution group.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("positive rank transaction timeout required")
    if type(base_epoch) is not int or base_epoch < 0 or not callable(current_epoch):
        raise ValueError("valid base epoch and epoch reader are required")
    _check_epoch(current_epoch(), base_epoch)
    target_epoch = base_epoch + 1
    txid = uuid4().hex
    committed = False
    dispatched = False
    heartbeat_stop, reader_stop = Event(), Event()
    heartbeat_thread = None
    readers = []
    queues = [Queue() for _ in peers]
    send_locks = [Lock() for _ in peers]

    def send_to(index, message):
        with send_locks[index]:
            peers[index].send(message)

    def read_peer(index):
        peer = peers[index]
        while not reader_stop.is_set():
            try:
                if not peer.poll(0.1):
                    continue
                message = peer.recv()
            except (EOFError, OSError):
                queues[index].put((txid, "transport_lost"))
                return
            if (isinstance(message, tuple) and len(message) == 3
                    and message[0] == txid and message[1] == "query_decision"):
                try:
                    _check_epoch(message[2], base_epoch)
                    state = journal.query_decision(txid) if journal is not None else {"decision": "unknown"}
                except Exception:
                    state = {"decision": "unknown"}
                try:
                    send_to(index, (txid, "decision", state["decision"], state.get("identity"),
                                    state.get("base_epoch"), state.get("target_epoch")))
                except (EOFError, OSError, ValueError):
                    queues[index].put((txid, "transport_lost"))
                    return
            else:
                queues[index].put(message)
                if isinstance(message, tuple) and message[:2] == (txid, "resumed"):
                    return

    def start_readers():
        for index in range(len(peers)):
            thread = Thread(target=read_peer, args=(index,), name=f"nano-rank-reader-{index}", daemon=True)
            thread.start()
            readers.append(thread)

    def stop_readers():
        reader_stop.set()
        for thread in readers:
            if thread is not current_thread():
                thread.join(timeout=0.2)

    def broadcast(phase, identity, epoch):
        for index in range(len(peers)):
            send_to(index, (txid, phase, identity, epoch))

    def next_message(index, deadline):
        try:
            return queues[index].get(timeout=max(0, deadline - monotonic()))
        except Empty as exc:
            raise ChangeUncertain("rank change acknowledgement timed out") from exc

    def gather(phase, identity, epoch):
        deadline = monotonic() + timeout
        for index in range(len(peers)):
            message = next_message(index, deadline)
            if message != (txid, phase, identity, epoch) or type(message[-1]) is not int:
                raise ChangeRejected(f"rank did not acknowledge {phase} at epoch {epoch}")

    def start_heartbeat():
        nonlocal heartbeat_thread
        if not peers:
            return
        interval = max(0.01, min(1.0, timeout / 4))
        def keepalive():
            while not heartbeat_stop.wait(interval):
                try:
                    for index in range(len(peers)):
                        send_to(index, (txid, "heartbeat", base_epoch))
                except (EOFError, OSError, ValueError):
                    heartbeat_stop.set()
                    return
        heartbeat_thread = Thread(target=keepalive, name=f"nano-change-{txid[:8]}", daemon=True)
        heartbeat_thread.start()

    def stop_heartbeat():
        heartbeat_stop.set()
        if heartbeat_thread is not None and heartbeat_thread is not current_thread():
            heartbeat_thread.join(timeout=max(0.1, min(1.0, timeout)))

    if journal is not None:
        journal.begin(txid, base, target, generation=generation, plans=plans,
                      processes=processes, trials=trials, base_epoch=base_epoch,
                      target_epoch=target_epoch, step_epoch=step_epoch, context=context)

    def before_commit():
        nonlocal committed
        gather("executed" if prepare is not None else "prepared", target, base_epoch)
        _check_epoch(current_epoch(), base_epoch)
        # Once the decision may reach a peer, never attempt distributed abort.
        committed = True
        try:
            if journal is not None:
                journal.decide(txid, "commit")
            broadcast("commit", target, target_epoch)
        except BaseException as exc:
            raise ChangeUncertain("commit may already be durable") from exc

    try:
        start_readers()
        dispatched = True
        dispatch(txid, timeout, base_epoch)
        start_heartbeat()
        if prepare is not None:
            if prepare() is not True or healthy(base) is not True:
                raise ChangeRejected("coordinator preflight rejected")
            gather("prepared", target, base_epoch)
            _check_epoch(current_epoch(), base_epoch)
            broadcast("execute", target, base_epoch)
        result = apply(before_commit)
        _check_epoch(current_epoch(), target_epoch)
        if not committed:
            raise ChangeUncertain("local apply did not reach commit barrier")
        gather("committed", target, target_epoch)
        if not healthy(target):
            raise ChangeUncertain("local rank did not commit target")
        stop_heartbeat()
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
            for index in range(len(peers)):
                deadline = monotonic() + timeout
                while True:
                    message = next_message(index, deadline)
                    if message == (txid, "aborted", base, base_epoch) and type(message[-1]) is int:
                        break
                    if message not in ((txid, "prepared", target, base_epoch),
                                       (txid, "executed", target, base_epoch),
                                       (txid, "rejected", base, base_epoch)):
                        raise ChangeUncertain("invalid abort acknowledgement")
            _check_epoch(current_epoch(), base_epoch)
            if not healthy(base):
                raise ChangeUncertain("local rank could not restore base")
            stop_heartbeat()
            broadcast("resume", base, base_epoch)
            gather("resumed", base, base_epoch)
            if journal is not None:
                journal.resumed(txid, base, epoch=base_epoch)
        except BaseException as recovery:
            raise ChangeUncertain("rank rollback uncertain; restart group") from recovery
        raise ChangeRejected("all ranks restored base") from exc
    finally:
        stop_heartbeat()
        stop_readers()
