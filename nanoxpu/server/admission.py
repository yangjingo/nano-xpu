"""Event-loop-owned admission state; a request task owns its slot until completion."""
import asyncio


class AdmissionClosed(RuntimeError):
    pass


class AdmissionBusy(RuntimeError):
    pass


class AdmissionGate:
    def __init__(self):
        self.ready = False
        self.failed = False
        self.active = None
        self.abort = None

    def claim(self, factory, *, abort=None):
        if not self.ready or self.failed:
            raise AdmissionClosed("engine admission is closed")
        if self.active is not None:
            raise AdmissionBusy("engine is busy")
        # No await between checking and claiming the slot.
        task = asyncio.create_task(factory())
        self.active = task
        self.abort = abort
        task.add_done_callback(self.release)
        return task

    def release(self, task):
        if self.active is task:
            self.active = None
            self.abort = None
        if not task.cancelled():
            task.exception()

    def close(self):
        self.ready = False

    def fail(self):
        if self.failed:
            return False
        self.failed = True
        self.close()
        return True
