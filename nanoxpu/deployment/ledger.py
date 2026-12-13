"""Deployment ledger state; persistence and locking belong to this owner."""
from pathlib import Path
from nanoxpu.deployment.state import atomic_json, file_lock, read_json, safe_name, state_root


class DeploymentLedger:
    def __init__(self, name, root=None):
        self.root = Path(root or state_root()) / "clusters"
        self.path = self.root / (safe_name(name) + ".json")
        self.lock = self.path.with_suffix(".lock")

    def read(self):
        return read_json(self.path)

    def write(self, value):
        atomic_json(self.path, value)

    def locked(self):
        return file_lock(self.lock)
