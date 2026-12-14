"""Durable cold repository evolution across the existing SSH deployment roles.

All nodes must already have the exact reviewed checkout and dependencies.
The stable helper verifies those before launch; no live checkout is overwritten.
The public router is started only after candidate worker verification and decision.
"""
from uuid import uuid4

from nanoxpu.deployment.controller import Controller, DeploymentError
from nanoxpu.deployment.state import durable_json, read_json
from nanoxpu.deployment.node_drain import require_receipt
from nanoxpu.repository_candidate import read_receipt


def plan_record(controller):
    return {"plan": controller.plan.public_dict(), "profile": controller.plan.profile.model_dump(mode="json")}


def roles(current, *, complete=False):
    plan = current["plan"]
    expected = [*plan["workers"], plan["router"]]
    entries = current["roles"]
    if len(entries) > len(expected) or (complete and len(entries) != len(expected)):
        raise DeploymentError("incomplete recorded deployment roles")
    result = {}
    for spec, entry in zip(expected, entries):
        if spec["role"] == "colocated":
            spec = {**spec, "argv": [*spec["argv"], "--cluster-id", plan["cluster_id"],
                                     "--engine-generation", entry["generation"]]}
        if (spec != entry["spec"] or spec["id"] in result or not entry.get("generation") or not entry.get("owner")):
            raise DeploymentError("role differs from recorded baseline or candidate")
        result[spec["id"]] = [entry["owner"], entry["generation"]]
    return result


def validate_drains(record):
    workers = record["base"]["plan"]["workers"]
    receipts = record["drain_outcomes"]
    if receipts.keys() != {w["id"] for w in workers}:
        raise DeploymentError("incomplete recorded drain proofs")
    seen = set()
    for worker in workers:
        key = worker["id"]
        owner, generation = record["drain_owners"][key]
        proof = require_receipt(receipts[key], worker["instance_id"], generation, record["transaction_id"],
                                owner=owner, seconds=record["base"]["profile"]["timeouts"]["drain_seconds"])
        if proof["drain_id"] in seen:
            raise DeploymentError("duplicate drain proof")
        seen.add(proof["drain_id"])


class RepositoryEvolution:
    def __init__(self, controller):
        self.base = controller
        self.path = controller.path.with_suffix(".evolution.json")

    def read(self):
        return read_json(self.path)

    def write(self, record):
        durable_json(self.path, record)

    def _stop(self, controller):
        current = controller.ledger.read()
        if current and current["phase"] != "STOPPED" and not controller._down(current):
            raise DeploymentError("old role cleanup not proven; evolution frozen")

    def _drain(self, current, record):
        if self.base.plan.mode != "colocated":
            raise DeploymentError("distributed drain requires colocated workers")
        entries = {entry["spec"]["id"]: entry for entry in current["roles"]}
        txid = record["transaction_id"]
        for worker in self.base.plan.workers:
            entry = entries[worker.id]
            generation = entry["generation"]
            receipt = self.base.rpc(worker, "drain", owner=entry["owner"], generation=generation,
                                    transaction=txid, drain_seconds=float(self.base.plan.profile.timeouts.drain_seconds))
            record["drain_outcomes"][worker.id] = require_receipt(receipt, worker.instance_id, generation, txid,
                seconds=self.base.plan.profile.timeouts.drain_seconds, owner=entry["owner"])
            self.write(record)
        validate_drains(record)
        record["drained"] = True
        self.write(record)

    def _restore(self, controller, record, verify):
        def gate(infos):
            if verify(controller, infos) is not True:
                raise DeploymentError("independent recovery verification rejected")
        result = controller._up_locked(before_router=gate, evolution_id=record["transaction_id"],
            expected_snapshot=record["snapshot"] if record["decision"] == "commit" else None)
        record["phase"] = "resumed"
        self.write(record)
        return result

    def rollout(self, candidate, snapshot, receipt, *, verify, verify_base):
        if not callable(verify) or not callable(verify_base):
            raise ValueError("candidate and baseline verifier required")
        if self.base.path != candidate.path or self.base.plan.mode != candidate.plan.mode:
            raise ValueError("evolution requires the same cluster ledger and topology mode")
        if self.base.plan.mode != "colocated":
            raise DeploymentError("P/D rollout requires separate device and lease fences")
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
            if (not current or any(current[k] != v for k, v in plan_record(self.base).items())
                    or not self.base.status()["ready"]):
                raise DeploymentError("evolution requires a healthy recorded base")
            workers = {entry["spec"]["id"]: entry for entry in current["roles"]
                       if entry["spec"]["role"] == "colocated"}
            if (set(workers) != {worker.id for worker in self.base.plan.workers}
                    or any((entry.get("metadata") or {}).get("drain_contract") != "frontend.drain@1"
                           for entry in workers.values())):
                raise DeploymentError("baseline workers lack the required drain contract")
            if self.base.plan.profile.timeouts.drain_seconds > 3600:
                raise DeploymentError("drain timeout exceeds worker contract")
            # Validate target sources on every node without requiring idle ports.
            # Failure here leaves the serving baseline untouched.
            candidate.preflight(source_only=True, expected_snapshot=evidence["snapshot"])
            record = {"transaction_id": uuid4().hex, "phase": "pending", "decision": None,
                      "base": plan_record(self.base), "target": plan_record(candidate),
                      "drain_outcomes": {}, "drained": False,
                      "drain_owners": roles(current, complete=True),
                      "snapshot": evidence["snapshot"], "revision": evidence["revision"]}
            self.write(record)
            self._drain(current, record)
            self._stop(self.base)
            def gate(infos):
                if verify(candidate, infos) is not True:
                    raise DeploymentError("independent candidate verification rejected")
                # Commit decision must precede public router admission.
                record.update(decision="commit", phase="decided")
                self.write(record)
            try:
                result = candidate._up_locked(before_router=gate, expected_snapshot=evidence["snapshot"],
                                              evolution_id=record["transaction_id"])
                record["phase"] = "resumed"
                self.write(record)
                return {**result, "transaction_id": record["transaction_id"], "decision": "commit",
                        "drain_outcomes": record["drain_outcomes"]}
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
            if (record.get("decision") not in (None, "commit", "abort")
                    or record["phase"] != ("pending" if record["decision"] is None else "decided")
                    or type(record.get("drained")) is not bool
                    or not record.get("transaction_id") or not record.get("drain_owners")):
                raise DeploymentError("incomplete recorded recovery transaction")
            deployed = {key: current[key] for key in ("plan", "profile")}
            if deployed not in (record["base"], record["target"]) or current["plan"]["mode"] != "colocated":
                raise DeploymentError("recorded deployment differs from recovery transaction")
            original = current.get("evolution_id") != record["transaction_id"]
            owners = roles(current, complete=original)
            if original and (deployed != record["base"] or owners != record["drain_owners"]
                             or record["decision"] == "commit"):
                raise DeploymentError("recovery requires the recorded baseline owners")
            if record.get("drained") is False:
                if not original or plan_record(self.base) != record["base"] or record["decision"] is not None:
                    raise DeploymentError("drain recovery requires the recorded baseline")
                self._drain(current, record)
            validate_drains(record)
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
