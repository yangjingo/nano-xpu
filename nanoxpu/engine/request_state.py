"""Scheduler-owned request queues, independent of scheduling decisions."""
from collections import deque


class RequestState:
    def __init__(self):
        self.waiting = deque()
        self.running = deque()

    def empty(self):
        return not self.waiting and not self.running

    def snapshot(self):
        return {"waiting": tuple(s.seq_id for s in self.waiting),
                "running": tuple(s.seq_id for s in self.running)}
