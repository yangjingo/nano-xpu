"""Destination quarantine owns unsafe allocations until a positive fence."""


class StageQuarantine:
    def __init__(self, release, fence_model, timeout):
        self.entries = {}
        self.healthy = True
        self.release, self.fence_model, self.timeout = release, fence_model, timeout

    def retain(self, lease_id, seq, transfer, compute_pending):
        self.healthy = False
        self.entries[lease_id] = (seq, transfer, compute_pending)

    def reap(self, timeout=0):
        for lease_id, (seq, transfer, compute_pending) in list(self.entries.items()):
            if (transfer is None or transfer.cancel_and_fence(timeout)) and (
                not compute_pending or self.fence_model(timeout)
            ):
                self.release(seq)
                del self.entries[lease_id]

    def close(self):
        self.reap(self.timeout)
        if self.entries:
            raise RuntimeError("destination transfers are not fenced; allocations remain quarantined")
