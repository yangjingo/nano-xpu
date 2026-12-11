"""Pure prefill admission; Scheduler owns queues and block references."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class PrefillSnapshot:
    remaining: int
    tokens: int
    already_scheduled: int


class PrefillPolicy(Protocol):
    def admit(self, snapshot: PrefillSnapshot) -> int: ...


class FCFSPrefill:
    def admit(self, snapshot: PrefillSnapshot) -> int:
        if snapshot.remaining < snapshot.tokens and snapshot.already_scheduled:
            return 0
        return min(snapshot.tokens, snapshot.remaining)


class GreedyPrefill:
    """Fill the remaining token budget; the scheduler owns chunk/queue updates."""
    def admit(self, snapshot: PrefillSnapshot) -> int:
        return min(snapshot.tokens, snapshot.remaining)


def checked_admission(policy: PrefillPolicy, snapshot: PrefillSnapshot) -> int:
    if snapshot.tokens <= 0 or snapshot.remaining <= 0 or snapshot.already_scheduled < 0:
        raise ValueError("invalid prefill snapshot")
    amount = policy.admit(snapshot)
    if type(amount) is not int or not 0 <= amount <= min(snapshot.tokens, snapshot.remaining):
        raise ValueError("invalid prefill policy decision")
    if amount == 0 and not snapshot.already_scheduled:
        raise ValueError("prefill policy cannot defer the first admissible request")
    return amount


class DecodePolicy(Protocol):
    def select(self, candidates: tuple[int, ...]) -> int: ...
    def victim(self, candidates: tuple[int, ...]) -> int: ...


class FCFSDecode:
    def select(self, candidates):
        return candidates[0]

    def victim(self, candidates):
        return candidates[-1]


def checked_selection(policy, candidates, *, preempt=False):
    ids = tuple(s.seq_id for s in candidates)
    if not ids:
        raise ValueError("empty decode candidates")
    selected = policy.victim(ids) if preempt else policy.select(ids)
    if type(selected) is not int or selected not in ids:
        raise ValueError("invalid decode policy decision")
    return next(s for s in candidates if s.seq_id == selected)
