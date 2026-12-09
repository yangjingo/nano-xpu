"""Device-independent composition contracts. No live mutation."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from threading import get_ident
from types import MappingProxyType
from typing import Callable, Literal
from uuid import uuid4

Kind = Literal["logic", "state", "artifact"]
_CONTRACT = re.compile(r"[a-z][a-z0-9_.-]*@[1-9][0-9]*")


@dataclass(frozen=True)
class Atom:
    id: str
    kind: Kind
    impl: str
    provides: tuple[str, ...]
    requires: tuple[str, ...] = ()
    owner: str = ""
    capabilities: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()

    def __post_init__(self):
        if not all(isinstance(v, str) and v for v in (self.id, self.impl)) or self.kind not in ("logic", "state", "artifact"):
            raise ValueError("invalid atom identity or kind")
        if not isinstance(self.owner, str) or (self.kind != "logic" and not self.owner):
            raise ValueError("state/artifact requires an explicit owner")
        if not self.provides or any(not isinstance(v, tuple) for v in
                (self.provides, self.requires, self.capabilities, self.tests, self.sources)):
            raise ValueError("atom contracts must be immutable tuples")
        if any(not isinstance(v, str) or not v for group in (self.provides, self.requires, self.capabilities, self.tests, self.sources) for v in group):
            raise ValueError("atom declarations require nonempty string entries")
        for contracts in (self.provides, self.requires):
            if len(set(contracts)) != len(contracts) or any(not _CONTRACT.fullmatch(c) for c in contracts):
                raise ValueError("invalid or duplicate versioned contract")


@dataclass(frozen=True)
class Plan:
    atoms: tuple[Atom, ...]
    capabilities: tuple[str, ...]

    def public_dict(self):
        return {"schema_version": 1, "capabilities": list(self.capabilities),
                "atoms": [asdict(atom) for atom in self.atoms]}

    @property
    def identity(self):
        return sha256(json.dumps(self.public_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve(atoms, capabilities=()) -> Plan:
    atoms = tuple(atoms)
    caps = frozenset(capabilities)
    if any(not isinstance(c, str) or not c for c in caps):
        raise ValueError("capabilities must be nonempty strings")
    providers, by_id = {}, {}
    for atom in atoms:
        if atom.id in by_id:
            raise ValueError(f"duplicate atom {atom.id}")
        by_id[atom.id] = atom
        if not set(atom.capabilities) <= caps:
            raise ValueError(f"{atom.id}: missing capability")
        for contract in atom.provides:
            if contract in providers:
                raise ValueError(f"duplicate provider {contract}")
            providers[contract] = atom.id
    pending = {}
    for atom in atoms:
        missing = set(atom.requires) - providers.keys()
        if missing:
            raise ValueError(f"{atom.id}: missing contracts {sorted(missing)}")
        pending[atom.id] = {providers[c] for c in atom.requires}
    order = []
    while pending:
        ready = sorted(k for k, deps in pending.items() if not deps)
        if not ready:
            raise ValueError(f"cyclic initialization dependencies: {sorted(pending)}")
        for k in ready:
            order.append(by_id[k])
            del pending[k]
        for deps in pending.values():
            deps.difference_update(ready)
    return Plan(tuple(order), tuple(sorted(caps)))


def change_plan(old: Plan, new: Plan, *, environment_changed=False, changed_files=()):
    """Conservative offline impact analysis, not a live update protocol."""
    before = {a.id: a for a in old.atoms}
    after = {a.id: a for a in new.atoms}
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    changed_files = set(changed_files)
    if any(not isinstance(path, str) or not path for path in changed_files):
        raise ValueError("invalid changed file")
    declared_sources = {path for atom in old.atoms + new.atoms for path in atom.sources}
    unmapped = changed_files - declared_sources
    changed.update(atom.id for atom in old.atoms + new.atoms if changed_files.intersection(atom.sources))
    # Unknown source changes can include framework or undeclared imports.
    if environment_changed or unmapped or old.capabilities != new.capabilities:
        changed.update(before.keys() | after.keys())
    affected = set(changed)
    all_atoms = old.atoms + new.atoms
    while True:
        contracts = {c for a in all_atoms if a.id in affected for c in a.provides}
        added = {a.id for a in all_atoms if contracts.intersection(a.requires)} - affected
        if not added:
            break
        affected.update(added)
    return {
        "changed_atoms": sorted(changed),
        "unmapped_files": sorted(unmapped),
        "affected_atoms": sorted(affected),
        "retained_state": [],
        "unchanged_state_candidates": sorted(a.id for a in new.atoms if a.kind == "state" and a.id not in affected),
        "invalidate_artifacts": sorted({a.id for a in all_atoms if a.kind == "artifact" and a.id in affected}),
        "required_tests": sorted({t for a in all_atoms if a.id in affected for t in a.tests}),
        "action": "cold_restart" if affected else "no_change",
    }


@dataclass(frozen=True)
class Bound:
    value: object
    close: Callable[[], None] | None = None
    start: Callable[[], None] | None = None


class Bindings:
    """Owner-thread lifecycle. Factories own any partial initialization on error.
    Bound.start runs only after ownership is recorded. Its close must be safe
    after partial initialization. A failed close keeps the dependency chain alive.
    """
    def __init__(self, plan: Plan, factories):
        if resolve(plan.atoms, plan.capabilities) != plan:
            raise ValueError("bindings require a resolved plan")
        self.plan = plan
        self.owner = get_ident()
        self.instance_id = uuid4().hex
        self._active = set()
        self._disposed = set()
        self._owned = []
        self._values = {}
        self.ready = False
        self.closed = False
        self.factories = MappingProxyType(dict(factories))
        if set(self.factories) != {a.id for a in plan.atoms}:
            raise ValueError("factory ids must match resolved atoms")

    def _check_owner(self):
        if get_ident() != self.owner:
            raise RuntimeError("atom lifecycle belongs to its owner thread")

    def start(self):
        self._check_owner()
        if self.ready or self.closed or self._owned:
            raise RuntimeError("bindings cannot be started twice")
        try:
            for a in self.plan.atoms:
                deps = MappingProxyType({c: self._values[c] for c in a.requires})
                resource = self.factories[a.id](deps)
                if not isinstance(resource, Bound):
                    raise TypeError(f"{a.id}: factory must return Bound")
                self._owned.append((a, resource))
                # Register ownership before starting resources that may fail partially.
                if resource.start is not None:
                    resource.start()
                self._values.update({c: resource.value for c in a.provides})
                self._active.add(a.id)
        except BaseException:
            self.close()
            raise
        self.ready = True
        return self

    def get(self, contract):
        self._check_owner()
        if not self.ready:
            raise RuntimeError("bindings not ready")
        return self._values[contract]

    def snapshot(self):
        """Owner-thread introspection, without exposing resources or request data."""
        self._check_owner()
        owned = {a.id for a, _ in self._owned}
        rows = []
        for atom in self.plan.atoms:
            status = ("ACTIVE" if self.ready and atom.id in self._active else
                      "CLEANUP_REQUIRED" if atom.id in owned else
                      "DISPOSED" if atom.id in self._disposed else "PENDING")
            rows.append({"id": atom.id, "kind": atom.kind, "impl": atom.impl,
                         "provides": atom.provides, "requires": atom.requires, "status": status})
        return {"instance_id": self.instance_id, "plan_identity": self.plan.identity,
                "ready": self.ready, "closed": self.closed, "atoms": rows}

    def close(self):
        self._check_owner()
        self.ready = False
        while self._owned:
            a, resource = self._owned[-1]
            if resource.close is not None and resource.close() is not None:
                raise RuntimeError("close must return None after safe release")
            self._owned.pop()
            self._active.discard(a.id)
            self._disposed.add(a.id)
            for c in a.provides:
                self._values.pop(c, None)
        self.closed = True


def candidate_identity(plan: Plan, *, source: str, config: str, model: str, vendor: str, topology: str) -> str:
    """Bind externally verified fingerprints to a candidate; does not attest their truth."""
    fields = {"source": source, "config": config, "model": model, "vendor": vendor, "topology": topology}
    if any(not isinstance(v, str) or not v for v in fields.values()):
        raise ValueError("all candidate provenance fingerprints are required")
    payload = {"schema_version": 1, "plan": plan.identity, **fields}
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
