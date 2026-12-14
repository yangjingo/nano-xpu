"""Durable change decisions; uncertain outcomes require a fresh execution group."""
import psutil
from pathlib import Path
from nanoxpu.deployment.state import durable_json, read_json, file_lock, safe_name, state_root
from nanoxpu.atom_manifest import parse_manifest


def process_stamp(pid=None):
    process = psutil.Process(pid)
    return {"pid": process.pid, "created_at": process.create_time()}


def require_stopped(processes):
    for stamp in processes:
        try:
            process = psutil.Process(stamp["pid"])
            if process.create_time() != stamp["created_at"]:
                continue  # Reused PID: the recorded process is gone.
            if process.is_running() and process.status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                raise RuntimeError("recorded execution-group process still alive")
        except psutil.NoSuchProcess:
            continue


class ChangeJournal:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = self.path.with_suffix(".lock")

    @classmethod
    def for_instance(cls, instance_id):
        return cls(state_root() / "changes" / (safe_name(instance_id) + ".json"))

    def read(self):
        return read_json(self.path)

    def query_decision(self, txid):
        """Return the durable decision for one transaction, or None if absent."""
        if not isinstance(txid, str) or not txid:
            raise ValueError("transaction id is required")
        with file_lock(self.lock):
            record = self.read()
            if record is None or record.get("txid") != txid:
                return {"txid": txid, "phase": "unknown", "decision": "unknown"}
            keys = ("txid", "phase", "base", "target", "identity",
                    "generation", "base_epoch", "target_epoch", "step_epoch")
            result = {key: record.get(key) for key in keys}
            result["decision"] = record.get("decision") or (
                "pending" if record.get("phase") in ("pending", "recovering") else "unknown")
            return result

    def _write(self, record):
        durable_json(self.path, record)

    def begin(self, txid, base, target, *, generation="", plans=None, mode="apply",
              processes=(), trials=None, base_epoch=None, target_epoch=None, step_epoch=None, context=None):
        if mode not in ("apply", "restart"):
            raise ValueError("unknown change mode")
        if base_epoch is not None:
            if type(base_epoch) is not int or type(target_epoch) is not int or base_epoch < 0 or target_epoch != base_epoch + 1:
                raise ValueError("transaction epochs must advance exactly once")
        elif target_epoch is not None:
            raise ValueError("target epoch requires a base epoch")
        if step_epoch is not None and (not generation or type(step_epoch) is not int or step_epoch < 0):
            raise ValueError("invalid journal step epoch")
        with file_lock(self.lock):
            old = self.read()
            if old is not None:
                if old["phase"] != "resumed":
                    raise RuntimeError("prior change requires recovery before new apply")
                if old["identity"] != base:
                    raise ValueError("journal identity differs from active base")
                expected = old.get("target_epoch" if old["decision"] == "commit" else "base_epoch")
                if expected is not None and base_epoch != expected:
                    raise ValueError("journal base epoch differs from durable decision")
                if old["generation"] != generation:
                    require_stopped(old.get("processes", ()))
                elif old.get("step_epoch") is not None and (step_epoch is None or step_epoch < old["step_epoch"]):
                    raise ValueError("journal step epoch regressed")
            if plans is not None:
                if len(plans) != 2 or tuple(parse_manifest(p).identity for p in plans) != (base, target):
                    raise ValueError("journal manifests do not match change identities")
            self._write({"txid": txid, "base": base, "target": target,
                        "generation": generation, "phase": "pending", "decision": None,
                        "identity": base, "plans": plans, "mode": mode, "processes": list(processes),
                        "context": context, "trials": trials, "base_epoch": base_epoch,
                        "target_epoch": target_epoch, "step_epoch": step_epoch})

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
            self._write(record)

    def resumed(self, txid, identity, *, epoch=None):
        with file_lock(self.lock):
            record = self.read()
            if (record is None or record["txid"] != txid or record["phase"] != "decided"
                    or record["identity"] != identity):
                raise RuntimeError("resume does not match durable decision")
            expected_epoch = (record.get("target_epoch") if record["decision"] == "commit"
                              else record.get("base_epoch"))
            if expected_epoch is not None and (type(epoch) is not int or epoch != expected_epoch):
                raise RuntimeError("resume epoch does not match durable decision")
            record["phase"] = "resumed"
            self._write(record)

    def recovery_target(self):
        record = self.read()
        return None if record is None else record["identity"]

    def selected_plan(self, *, candidate=False):
        record = self.read()
        if record is None or record.get("plans") is None:
            return None
        if candidate and (record.get("mode") != "restart" or record["decision"] is not None
                          or record["phase"] not in ("pending", "recovering")):
            raise ValueError("no uncommitted restart candidate")
        plan = parse_manifest(record["plans"][1 if candidate or record["decision"] == "commit" else 0])
        expected = record["target"] if candidate else record["identity"]
        if plan.identity != expected:
            raise ValueError("durable recovery manifest identity mismatch")
        return plan

    def prepare_restart(self, *, identity, generation, stopped, candidate=False, expected=None):
        """Authorize a fresh group while retaining the unresolved durable decision."""
        with file_lock(self.lock):
            record = self.read()
            if record is None:
                raise RuntimeError("no durable transaction to recover")
            if expected is not None and record != expected:
                raise RuntimeError("recovery transaction changed before takeover")
            if not generation or generation in (record["generation"], record.get("recovery_generation")):
                raise ValueError("recovery requires a new process generation")
            if candidate and (record.get("mode") != "restart" or record["decision"] is not None
                              or record["phase"] not in ("pending", "recovering")):
                raise ValueError("no uncommitted restart candidate")
            expected = record["target"] if candidate else record["identity"]
            if identity != expected:
                raise ValueError("recovery must use durable identity")
            if stopped() is not True:
                raise RuntimeError("restart requires positive stop proof")
            require_stopped(record.get("processes", ()))
            require_stopped(record.get("recovery_processes", ()))
            if not candidate and record["decision"] is None and record["mode"] == "apply":
                record["decision"] = "abort"
            record.update(phase="recovering", recovery_generation=generation,
                          recovery_identity=identity, recovery_candidate=candidate,
                          recovery_processes=[process_stamp()])
            self._write(record)

    def register_recovery_process(self, generation, stamp):
        with file_lock(self.lock):
            record = self.read()
            if record is None or record["phase"] != "recovering" or record.get("recovery_generation") != generation:
                raise RuntimeError("process does not belong to this recovery attempt")
            record["recovery_processes"].append(stamp)
            self._write(record)

    def accept_restart(self, *, identity, generation, verified, epoch=None, reports=None):
        with file_lock(self.lock):
            record = self.read()
            if (record is None or record["phase"] != "recovering"
                    or record.get("recovery_identity") != identity or record.get("recovery_generation") != generation):
                raise RuntimeError("restart acceptance does not match recovery attempt")
            decision = record["decision"] or ("commit" if record.get("recovery_candidate") else "abort")
            expected_epoch = record.get("target_epoch") if decision == "commit" else record.get("base_epoch")
            if expected_epoch is not None and (type(epoch) is not int or epoch != expected_epoch):
                raise RuntimeError("restart acceptance epoch does not match durable decision")
            fenced = record.get("step_epoch") is not None
            if fenced and (not reports or len(reports) != len(record["processes"])):
                raise RuntimeError("incomplete recovery rank proofs")
            if reports is not None:
                if not reports or len(reports) != len(record["recovery_processes"]):
                    raise RuntimeError("incomplete recovery rank proofs")
                for rank, (report, stamp) in enumerate(zip(reports, record["recovery_processes"])):
                    if (type(report.get("rank")) is not int or report["rank"] != rank
                            or report.get("ready") is not True or report.get("change_failed", False) is not False
                            or report.get("generation") != generation or report.get("plan_identity") != identity
                            or type(report.get("epoch")) is not int or report["epoch"] != epoch
                            or (fenced and (type(report.get("completed_steps")) is not int
                                            or report["completed_steps"] != 0))
                            or (record["processes"] and report.get("process") != stamp)):
                        raise RuntimeError("invalid recovery rank proof")
            if verified() is not True:
                raise RuntimeError("restart verification rejected")
            if record["decision"] is None:
                record["decision"] = decision
            if fenced:
                record.update(prior_safe_point={"generation": record["generation"], "step_epoch": record["step_epoch"]},
                              step_epoch=0)
            record.update(phase="resumed", generation=generation, identity=identity,
                          processes=record.get("recovery_processes", []))
            for key in ("recovery_generation", "recovery_identity", "recovery_candidate", "recovery_processes"):
                record.pop(key, None)
            self._write(record)

    def recover(self, *, identity, generation, stopped, verified, epoch=None):
        """Explicit restart acceptance, never retry an in-doubt live transaction."""
        with file_lock(self.lock):
            record = self.read()
            if record is None:
                return
            if record.get("step_epoch") is not None:
                raise RuntimeError("step-fenced recovery requires fresh rank proofs")
            if not generation or generation == record["generation"]:
                raise ValueError("recovery requires a new process generation")
            if identity != record["identity"]:
                raise ValueError("recovery must use durable identity")
            decision = record["decision"] or "abort"
            expected_epoch = record.get("target_epoch") if decision == "commit" else record.get("base_epoch")
            if expected_epoch is not None and (type(epoch) is not int or epoch != expected_epoch):
                raise RuntimeError("recovery epoch does not match durable decision")
            if stopped() is not True or verified() is not True:
                raise RuntimeError("restart requires positive stop and verification proofs")
            require_stopped(record.get("processes", ()))
            require_stopped(record.get("recovery_processes", ()))
            if record["decision"] is None:
                record["decision"] = "abort"
            record.update(phase="resumed", generation=generation)
            self._write(record)
