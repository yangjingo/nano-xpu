"""Durable change decisions; uncertain outcomes require a fresh execution group."""
import json
from pathlib import Path
from nanoxpu.deployment.state import atomic_json, file_lock, safe_name, state_root


class ChangeJournal:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = self.path.with_suffix(".lock")

    @classmethod
    def for_instance(cls, instance_id):
        return cls(state_root() / "changes" / (safe_name(instance_id) + ".json"))

    def read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def begin(self, txid, base, target, *, generation=""):
        with file_lock(self.lock):
            old = self.read()
            if old is not None:
                if old["phase"] != "resumed":
                    raise RuntimeError("prior change requires recovery before new apply")
                if old["identity"] != base:
                    raise ValueError("journal identity differs from active base")
            atomic_json(self.path, {"txid": txid, "base": base, "target": target,
                        "generation": generation, "phase": "pending", "decision": None,
                        "identity": base})

    def decide(self, txid, decision):
        if decision not in ("commit", "abort"):
            raise ValueError("invalid transaction decision")
        with file_lock(self.lock):
            record = self.read()
            if record is None or record["txid"] != txid or record["phase"] not in ("pending", "decided"):
                raise RuntimeError("transaction is not pending")
            if record["decision"] not in (None, decision):
                raise RuntimeError("durable decision is irreversible")
            record.update(phase="decided", decision=decision,
                          identity=record["target"] if decision == "commit" else record["base"])
            atomic_json(self.path, record)

    def resumed(self, txid, identity):
        with file_lock(self.lock):
            record = self.read()
            if (record is None or record["txid"] != txid or record["phase"] != "decided"
                    or record["identity"] != identity):
                raise RuntimeError("resume does not match durable decision")
            record["phase"] = "resumed"
            atomic_json(self.path, record)

    def recovery_target(self):
        record = self.read()
        return None if record is None else record["identity"]

    def recover(self, *, identity, generation, stopped, verified):
        """Explicit restart acceptance, never retry an in-doubt live transaction."""
        with file_lock(self.lock):
            record = self.read()
            if record is None:
                return
            if not generation or generation == record["generation"]:
                raise ValueError("recovery requires a new process generation")
            if identity != record["identity"]:
                raise ValueError("recovery must use durable identity")
            if stopped() is not True or verified() is not True:
                raise RuntimeError("restart requires positive stop and verification proofs")
            if record["decision"] is None:
                record["decision"] = "abort"
            record.update(phase="resumed", generation=generation)
            atomic_json(self.path, record)
