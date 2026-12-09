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


def checked_admission(policy: PrefillPolicy, snapshot: PrefillSnapshot) -> int:
    amount = policy.admit(snapshot)
    if type(amount) is not int or not 0 <= amount <= min(snapshot.tokens, snapshot.remaining):
        raise ValueError("invalid prefill policy decision")
    return amount
