"""Owned TP shared-memory command channel, independent of model execution."""
import pickle
from multiprocessing.shared_memory import SharedMemory
from nanoxpu.engine.identity import shared_memory_name


class TPChannel:
    def __init__(self, config, rank, events, barrier, shared_memory=SharedMemory):
        self.rank, self.events, self.barrier = rank, events, barrier
        self.name = shared_memory_name(config.instance_id, config.engine_generation)
        self.shared_memory = shared_memory
        self.shm = None
        self.ready = False
        self.closing = False
        self.unlinked = False

    def start(self):
        if self.shm is not None:
            raise RuntimeError("TP channel already started")
        if self.rank == 0:
            self.shm = self.shared_memory(name=self.name, create=True, size=2**20)
            self.barrier()
        else:
            self.barrier()
            self.shm = self.shared_memory(name=self.name)
        self.ready = True

    def read(self):
        if not self.ready or self.rank == 0:
            raise RuntimeError("TP channel is not a reader")
        self.events.wait()
        n = int.from_bytes(self.shm.buf[:4], "little")
        if not 0 < n <= len(self.shm.buf) - 4:
            raise ValueError("invalid TP command size")
        method, *args = pickle.loads(self.shm.buf[4:n+4])
        self.events.clear()
        return method, args

    def encode(self, method, *args):
        if not self.ready or self.rank != 0:
            raise RuntimeError("TP channel is not a writer")
        data = pickle.dumps([method, *args])
        if len(data) > len(self.shm.buf) - 4:
            raise ValueError("TP command exceeds shared-memory capacity")
        return data

    def write(self, method, *args):
        data = self.encode(method, *args)
        self.shm.buf[:4] = len(data).to_bytes(4, "little")
        self.shm.buf[4:len(data)+4] = data
        for event in self.events:
            event.set()

    def close(self):
        if self.shm is None:
            return
        if self.closing:
            raise RuntimeError("TP close failed; process restart required")
        self.closing = True
        # Never enter a second collective after failed startup. Successful
        # shutdown preserves the original all-rank close/barrier/unlink order.
        self.shm.close()
        if self.ready:
            self.barrier()
        if self.rank == 0 and not self.unlinked:
            self.shm.unlink()
            self.unlinked = True
        self.ready = False
        self.shm = None
