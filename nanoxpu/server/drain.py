"""One admission fence per change. A drain receipt never certifies Apply."""
import asyncio
from dataclasses import dataclass
import math
from typing import Literal
from uuid import uuid4

from nanoxpu.deployment.state import durable_json, safe_name, state_root


@dataclass(frozen=True)
class DrainPolicy:
    mode: Literal["refuse", "wait", "force"] = "refuse"
    seconds: float = 0

    def __post_init__(self):
        if (self.mode not in ("refuse", "wait", "force")
                or type(self.seconds) not in (int, float) or not math.isfinite(self.seconds)
                or not 0 <= self.seconds <= 3600 or (self.mode == "refuse") != (self.seconds == 0)):
            raise ValueError("invalid drain mode or timeout")

    @classmethod
    def request(cls, wait_seconds, force):
        if type(force) is not bool or type(wait_seconds) not in (int, float):
            raise ValueError("invalid drain mode or timeout")
        return cls("force" if force else ("wait" if wait_seconds else "refuse"),
                   10 if force and not wait_seconds else wait_seconds)


class Drain:
    def __init__(self, gate, config, limits):
        self.gate = gate
        self.instance = safe_name(config.instance_id)
        self.generation = safe_name(config.engine_generation)
        self.directory = state_root() / "drains" / self.instance / self.generation
        self.limits = dict(limits)
        if any(not isinstance(v, DrainPolicy) for v in self.limits.values()):
            raise ValueError("expected per-unit DrainPolicy")
        if self.limits:
            from nanoxpu.atom_inventory import scope_plans
            known = {scope.split("/")[0] + ":" + a.id
                     for scope, plan in scope_plans().items() for a in plan.atoms
                     if scope.split("/")[0] in ("worker", "scheduler", "host", "frontend")}
            if self.limits.keys() - known:
                raise ValueError("unknown drain unit")
        self.last = None

    async def __call__(self, units, policy, *, fail, aborted, transaction=None):
        if self.gate.ready or self.gate.failed or not units:
            raise RuntimeError("drain requires closed healthy admission and explicit units")
        modes = ("refuse", "wait", "force")
        limits = [limit for unit, limit in self.limits.items()
                  if unit in units or unit.split(":")[0] + ":*" in units or "*" in units]
        for limit in limits:
            if modes.index(policy.mode) > modes.index(limit.mode) or policy.seconds > limit.seconds:
                raise ValueError("requested drain exceeds unit policy")
        active = self.gate.active
        report = self.last = {
            "contract": "frontend.drain@1", "drain_id": uuid4().hex, "transaction": transaction,
            "instance": self.instance, "generation": self.generation, "units": sorted(units),
            "mode": policy.mode, "seconds": policy.seconds, "outcome": "pending",
            "admitted": int(active is not None and not active.done()),
        }
        path = self.directory / (report["drain_id"] + ".json")
        durable_json(path, report)
        try:
            if not report["admitted"]:
                report["outcome"] = "empty"
                return report
            if policy.mode == "refuse":
                report["outcome"] = "busy"
                raise RuntimeError("service is busy")
            if policy.mode == "force" and self.gate.abort is None:
                report["outcome"] = "unsupported"
                raise RuntimeError("active request cannot be force-drained safely")
            try:
                if policy.mode == "force":
                    self.gate.abort()
                result = await asyncio.wait_for(asyncio.shield(active), timeout=policy.seconds)
            except BaseException:
                report["outcome"] = "interrupted"
                if policy.mode == "force":
                    fail()
                raise
            if self.gate.failed:
                report["outcome"] = "failed"
                raise RuntimeError("engine failed during drain")
            report["outcome"] = "aborted" if policy.mode == "force" and aborted(result) else "finished"
            return report
        finally:
            durable_json(path, report)
