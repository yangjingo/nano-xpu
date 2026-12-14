"""Transactional cluster control. SSH owns process actions; HTTP proves readiness."""
from dataclasses import asdict, replace
import secrets
import time
import uuid

import httpx

from nanoxpu.deployment.planner import LaunchPlan, LaunchSpec
from nanoxpu.deployment.composition import topology_factories
from nanoxpu.deployment.ledger import DeploymentLedger
from nanoxpu.deployment.state import read_json
from nanoxpu.deployment.readiness import ReadinessClient
from nanoxpu.atom_catalog import control_plan
from nanoxpu.atom_registry import bind_registered
from nanoxpu.atoms import Bound
from nanoxpu.deployment.schema import RuntimeProfile
from nanoxpu.deployment.ssh import SSHExecutor
from nanoxpu.server.metadata import Capabilities, Fingerprints


class DeploymentError(RuntimeError):
    pass


class Controller:
    def __init__(self, plan, *, root=None, executor=None, http=None):
        self.plan = plan
        def bind_http(_):
            probe = ReadinessClient(http)
            return Bound(probe, probe.close)

        self.control_atoms = bind_registered(control_plan(plan.mode), {
            **topology_factories(plan.mode),
            "deployment_ledger": lambda _: Bound(DeploymentLedger(plan.name, root)),
            "deployment_rpc": lambda _: Bound(SSHExecutor(plan.profile) if executor is None else executor),
            "readiness": bind_http,
            "controller": lambda _: Bound(self),
        }).start()
        self.ledger = self.control_atoms.get("control.ledger@1")
        self.root, self.path, self.lock = self.ledger.root, self.ledger.path, self.ledger.lock
        self.executor = self.control_atoms.get("control.rpc@1")
        self.readiness = self.control_atoms.get("control.http@1")
        self.http, self.owns_http = self.readiness.client, self.readiness.owned
        self.topology = self.control_atoms.get("architecture.topology@1")
        self.router_adapter = self.control_atoms.get("router.adapter@1")

    def close(self):
        self.control_atoms.close()

    def runtime_snapshot(self):
        return self.control_atoms.snapshot()

    @classmethod
    def load(cls, name, *, root=None, **kwargs):
        record = DeploymentLedger(name, root).read()
        if record is None:
            raise DeploymentError("no recorded deployment with this name")
        return cls.from_record(record, root=root, **kwargs)

    @classmethod
    def from_record(cls, record, *, root=None, **kwargs):
        data = record["plan"]
        plan = LaunchPlan(data["name"], data["mode"], data["config_hash"], data["cluster_id"],
                          [LaunchSpec(**worker) for worker in data["workers"]], LaunchSpec(**data["router"]),
                          RuntimeProfile.model_validate(record["profile"]), data["unresolved"])
        return cls(plan, root=root, **kwargs)

    def rpc(self, target, action, **data):
        timeout = max(30, self.plan.profile.timeouts.drain_seconds * 2 + 20) if action in ("stop", "drain") else 30
        if action == "preflight":
            timeout = max(timeout, self.plan.profile.timeouts.startup_seconds)
        return self.executor.request(target.ip, {"action": action, "name": self.plan.name, "role_id": target.id, **data}, timeout=timeout)

    def get(self, spec, path, token=None):
        response = self.readiness.get(spec, path, token)
        if response.status_code != 200:
            raise DeploymentError(f"{spec.id} {path} is not ready (HTTP {response.status_code})")
        return response

    def router_ready(self, spec):
        self.get(spec, "/health")
        workers = self.get(spec, "/workers").json().get("workers", [])
        if not self.router_adapter.pool_ready(self.plan.workers, workers):
            raise DeploymentError("router worker pool is incomplete or unhealthy")

    def wait_ready(self, spec, token, generation, fingerprints):
        deadline = time.monotonic() + self.plan.profile.timeouts.startup_seconds
        while True:
            remote = self.rpc(spec, "status")
            if remote.get("phase") != "RUNNING":
                raise DeploymentError(f"{spec.id} process is not running")
            try:
                if spec.role == "router":
                    self.router_ready(spec)
                    return None
                self.get(spec, "/ready")
                info = self.get(spec, "/server_info", token).json()
                break
            except (httpx.TransportError, DeploymentError):
                if time.monotonic() >= deadline:
                    raise DeploymentError(f"{spec.id} readiness timed out") from None
                time.sleep(0.1)
        identity = (info.get("instance_id"), info.get("engine_generation"), info.get("cluster_id"), info.get("role"), info.get("model"))
        if identity != (spec.instance_id, generation, self.plan.cluster_id, spec.role, self.plan.profile.served_model_name):
            raise DeploymentError(f"{spec.id} reports a different role/model/generation")
        caps = Capabilities.model_validate(info.get("capabilities"))
        if caps.fingerprints != Fingerprints.model_validate(fingerprints):
            raise DeploymentError(f"{spec.id} model contents changed after preflight")
        if spec.role != "colocated":
            if (caps.transport != self.plan.profile.kv.connector
                or caps.transport_version != self.plan.profile.kv.expected_version
                or not caps.connector_ready or caps.layout_digest is None or info.get("tensor_parallel_size") != 1):
                raise DeploymentError(f"{spec.id} has incompatible KV capabilities")
        return info

    def _check_evolution(self):
        change = read_json(self.path.with_suffix(".evolution.json"))
        if change and change["phase"] != "resumed":
            raise DeploymentError("repository evolution requires explicit recovery")

    def up(self):
        with self.ledger.locked():
            self._check_evolution()
            return self._up_locked()

    def preflight(self, *, source_only=False, expected_snapshot=None):
        if self.plan.unresolved:
            raise DeploymentError("; ".join(self.plan.unresolved))
        fingerprints = {}
        for spec in [*self.plan.workers, self.plan.router]:
            request = {"spec": asdict(spec)}
            if source_only:
                request["source_only"] = True
            if spec.role == "router":
                request["router_revision"] = self.plan.profile.router.source_revision
            else:
                request.update(expected_revision=self.plan.profile.runtime.expected_nano_xpu_revision,
                               model_path=spec.argv[spec.argv.index("_worker") + 1])
                if expected_snapshot:
                    request["expected_snapshot"] = expected_snapshot
            evidence = self.rpc(spec, "preflight", **request)
            if spec.role != "router":
                if expected_snapshot and evidence.get("snapshot") != expected_snapshot:
                    raise DeploymentError("remote node did not attest expected repository snapshot")
                packages = evidence.get("runtime", {}).get("worker", {}).get("packages", {})
                for name, expected in self.plan.profile.runtime.expected_packages.items():
                    if packages.get(name) != expected:
                        raise DeploymentError(f"{spec.id} worker requires {name}=={expected}, found {packages.get(name)}")
                fingerprints[spec.id] = Fingerprints.model_validate(evidence["model"]).model_dump()
        if any(value != next(iter(fingerprints.values())) for value in fingerprints.values()):
            raise DeploymentError("workers have different model/tokenizer/template/RoPE contents")
        return fingerprints

    def _up_locked(self, before_router=None, expected_snapshot=None, evolution_id=None):
        old = self.ledger.read()
        if old and old["phase"] != "STOPPED":
            if old["plan"]["config_hash"] != self.plan.config_hash:
                raise DeploymentError("configuration changed; stop the recorded deployment first")
            result = self.status()
            if old["phase"] == "RUNNING" and result["ready"]:
                return result
            raise DeploymentError("recorded deployment is incomplete/degraded; run down before retrying")
        fingerprints = self.preflight(expected_snapshot=expected_snapshot)
        generations = {spec.id: uuid.uuid4().hex for spec in [*self.plan.workers, self.plan.router]}
        peers = [f"{spec.instance_id}={generations[spec.id]}" for spec in self.plan.workers if spec.role == "prefill"]
        specs = []
        for spec in self.plan.workers:
            argv = [*spec.argv, "--cluster-id", self.plan.cluster_id, "--engine-generation", generations[spec.id]]
            if spec.role == "decode":
                for peer in peers:
                    argv += ["--prefill-peer", peer]
            specs.append(replace(spec, argv=argv))
        specs.append(self.plan.router)
        record = {"phase": "STARTING", "plan": self.plan.public_dict(), "profile": self.plan.profile.model_dump(),
                  "roles": [], "started_at": time.time(), "evolution_id": evolution_id}
        self.ledger.write(record)
        token = secrets.token_urlsafe(32)
        infos = []
        try:
            for spec in specs:
                if spec.role == "router" and before_router is not None:
                    before_router(tuple(infos))
                entry = {"spec": asdict(spec), "generation": generations[spec.id], "owner": uuid.uuid4().hex,
                         "phase": "STARTING"}
                record["roles"].append(entry)
                # Persist the ownership nonce before sending start, including for lost replies.
                self.ledger.write(record)
                remote = self.rpc(spec, "start", spec=asdict(spec), config_hash=self.plan.config_hash,
                                  generation=entry["generation"], owner=entry["owner"], auth_token=token,
                                  drain_seconds=float(self.plan.profile.timeouts.drain_seconds))
                if remote.get("owner") != entry["owner"] or remote.get("generation") != entry["generation"]:
                    raise DeploymentError("start response belongs to a different owner/generation")
                info = self.wait_ready(spec, token, entry["generation"], fingerprints.get(spec.id))
                if info:
                    infos.append(info)
                    if self.plan.mode == "disaggregated" and any(
                        item["capabilities"]["layout_digest"] != infos[0]["capabilities"]["layout_digest"] for item in infos
                    ):
                        raise DeploymentError("P/D KV layouts differ")
                entry["phase"] = "RUNNING"
                entry["metadata"] = info
                self.ledger.write(record)
            record["phase"] = "RUNNING"
            self.ledger.write(record)
            result = self.status()
            if not result["ready"]:
                raise DeploymentError("cluster lost readiness before startup completed")
            return result
        except BaseException as exc:
            # Never persist arbitrary exception text that might carry bootstrap credentials.
            record["failure"] = type(exc).__name__
            self._down(record)
            raise

    def status(self):
        record = self.ledger.read()
        if record is None:
            return {"name": self.plan.name, "phase": "ABSENT", "ready": False, "roles": []}
        roles = []
        for entry in record["roles"]:
            spec = LaunchSpec(**entry["spec"])
            result = {"id": spec.id, "role": spec.role, "phase": entry["phase"], "ready": False}
            if entry["phase"] == "STOPPED":
                roles.append(result)
                continue
            try:
                remote = self.rpc(spec, "status")
                result["phase"] = remote["phase"]
                if (remote.get("owner") != entry["owner"] or remote.get("generation") != entry["generation"]):
                    raise DeploymentError("remote ownership changed")
                if result["phase"] == "RUNNING":
                    if spec.role == "router":
                        self.router_ready(spec)
                    else:
                        self.get(spec, "/ready")
                    result["ready"] = True
            except Exception as exc:
                result["phase"] = "UNREACHABLE" if isinstance(exc, (OSError, httpx.TransportError)) else "DEGRADED"
                result["error"] = type(exc).__name__
            roles.append(result)
        ready = record["phase"] == "RUNNING" and len(roles) == len(self.plan.workers) + 1 and all(role["ready"] for role in roles)
        phase = "RUNNING" if ready else ("STOPPED" if record["phase"] == "STOPPED" else "DEGRADED")
        return {"name": self.plan.name, "phase": phase, "ready": ready, "router_url": self.plan.router.url, "roles": roles}

    def _down(self, record):
        record["phase"] = "STOPPING"
        self.ledger.write(record)
        for entry in sorted(record["roles"], key=lambda item: self.topology.shutdown_order(item["spec"]["role"])):
            if entry["phase"] == "STOPPED":
                continue
            spec = LaunchSpec(**entry["spec"])
            try:
                result = self.rpc(spec, "stop", owner=entry["owner"], generation=entry["generation"],
                                  drain_seconds=float(self.plan.profile.timeouts.drain_seconds))
                if result["phase"] not in ("STOPPED", "ABSENT"):
                    raise DeploymentError("remote cleanup did not finish")
                if result["phase"] == "STOPPED" and (result.get("owner"), result.get("generation")) != (
                        entry["owner"], entry["generation"]):
                    raise DeploymentError("stop response belongs to a different owner/generation")
                entry["phase"] = "STOPPED"
                entry.pop("cleanup_error", None)
            except Exception as exc:
                entry["phase"] = "CLEANUP_FAILED"
                entry["cleanup_error"] = type(exc).__name__
            self.ledger.write(record)
        record["phase"] = "STOPPED" if all(entry["phase"] == "STOPPED" for entry in record["roles"]) else "CLEANUP_FAILED"
        self.ledger.write(record)
        return record["phase"] == "STOPPED"

    def down(self):
        with self.ledger.locked():
            self._check_evolution()
            record = self.ledger.read()
            if record and not self._down(record):
                raise DeploymentError("some resources could not be cleaned; ledger retained, retry down")
            return self.status()

    def logs(self, role=None):
        record = self.ledger.read()
        if record is None:
            raise DeploymentError("no recorded deployment")
        selected = [entry for entry in record["roles"] if role is None or role in (entry["spec"]["id"], entry["spec"]["role"])]
        if not selected:
            raise DeploymentError("no recorded worker matches this role or ID")
        return {entry["spec"]["id"]: self.rpc(LaunchSpec(**entry["spec"]), "logs")["text"] for entry in selected}
