"""Durable cold repository evolution across the existing SSH deployment roles.

All nodes must already have the exact reviewed checkout and dependencies.
The stable helper verifies those before launch; no live checkout is overwritten.
The public router is started only after candidate worker verification and decision.
"""
import os
from uuid import uuid4

from nanoxpu.deployment.controller import Controller, DeploymentError
from nanoxpu.deployment.state import atomic_json, read_json
from nanoxpu.repository_candidate import read_receipt


def plan_record(controller):
    return {"plan": controller.plan.public_dict(), "profile": controller.plan.profile.model_dump()}


class RepositoryEvolution:
    def __init__(self, controller):
        self.base = controller
        self.path = controller.path.with_suffix(".evolution.json")

    def read(self):
        return read_json(self.path)

    def write(self, record):
        atomic_json(self.path, record)
        if os.name != "nt":
            fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _stop(self, controller):
        current = controller.ledger.read()
        if current and current["phase"] != "STOPPED" and not controller._down(current):
            raise DeploymentError("old role cleanup not proven; evolution frozen")

    def _restore(self, controller, record, verify):
        def gate(infos):
            if verify(controller, infos) is not True:
                raise DeploymentError("independent recovery verification rejected")
        result = controller._up_locked(before_router=gate,
            expected_snapshot=record["snapshot"] if record["decision"] == "commit" else None)
        record["phase"] = "resumed"
        self.write(record)
        return result

    def rollout(self, candidate, snapshot, receipt, *, verify, verify_base):
        if not callable(verify) or not callable(verify_base):
            raise ValueError("candidate and baseline verifier required")
        if self.base.path != candidate.path or self.base.plan.mode != candidate.plan.mode:
            raise ValueError("evolution requires the same cluster ledger and topology mode")
        evidence = read_receipt(snapshot, receipt)
        if evidence.get("baseline_revision") != self.base.plan.profile.runtime.expected_nano_xpu_revision:
            raise ValueError("candidate receipt must include the recorded baseline regression")
        if evidence["revision"] != candidate.plan.profile.runtime.expected_nano_xpu_revision:
            raise ValueError("candidate deployment revision does not match verified snapshot")
        if self.base.plan.config_hash == candidate.plan.config_hash:
            raise ValueError("candidate must have a different reviewed deployment configuration")
        with self.base.ledger.locked():
            self.base._check_evolution()
            current = self.base.ledger.read()
            if not current or current["plan"]["config_hash"] != self.base.plan.config_hash or not self.base.status()["ready"]:
                raise DeploymentError("evolution requires a healthy recorded base")
            # Validate target sources on every node without requiring idle ports.
            # Failure here leaves the serving baseline untouched.
            candidate.preflight(source_only=True, expected_snapshot=evidence["snapshot"])
            record = {"transaction_id": uuid4().hex, "phase": "pending", "decision": None,
                      "base": plan_record(self.base), "target": plan_record(candidate),
                      "snapshot": evidence["snapshot"], "revision": evidence["revision"]}
            self.write(record)
            self._stop(self.base)
            def gate(infos):
                if verify(candidate, infos) is not True:
                    raise DeploymentError("independent candidate verification rejected")
                # Commit decision must precede public router admission.
                record.update(decision="commit", phase="decided")
                self.write(record)
            try:
                result = candidate._up_locked(before_router=gate, expected_snapshot=evidence["snapshot"])
                record["phase"] = "resumed"
                self.write(record)
                return {**result, "transaction_id": record["transaction_id"], "decision": "commit"}
            except BaseException:
                # A failed persistence after a commit attempt is ambiguous.
                if record["decision"] == "commit":
                    raise DeploymentError("committed candidate requires explicit recovery")
                record.update(decision="abort", phase="decided")
                self.write(record)
                self._stop(candidate)
                self._restore(self.base, record, verify_base)
                raise

    def recover(self, *, controller_factory, verify):
        """Stop only the recorded generation, then restart the durable decision."""
        if not callable(verify):
            raise ValueError("independent recovery verifier required")
        with self.base.ledger.locked():
            record = self.read()
            if not record or record["phase"] == "resumed":
                raise DeploymentError("no unresolved repository evolution")
            current = self.base.ledger.read()
            if current is None:
                raise DeploymentError("deployment ledger missing; cleanup cannot be proven")
            allowed = {record["base"]["plan"]["config_hash"], record["target"]["plan"]["config_hash"]}
            if current["plan"]["config_hash"] not in allowed:
                raise DeploymentError("recorded deployment differs from recovery transaction")
            actual = controller_factory(current)
            try:
                self._stop(actual)
            finally:
                actual.close()
            if record["decision"] is None:
                record.update(decision="abort", phase="decided")
                self.write(record)
            selected = record["target"] if record["decision"] == "commit" else record["base"]
            target = controller_factory(selected)
            try:
                return self._restore(target, record, verify)
            finally:
                target.close()
