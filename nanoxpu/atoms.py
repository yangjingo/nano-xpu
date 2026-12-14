"""Device-independent contracts and owner-local empty-runtime transactions."""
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
    startup_only: tuple[str, ...] = ()
    by_address: tuple[str, ...] = ()
    by_value: tuple[str, ...] = ()

    def __post_init__(self):
        if not all(isinstance(v, str) and v for v in (self.id, self.impl)) or self.kind not in ("logic", "state", "artifact"):
            raise ValueError("invalid atom identity or kind")
        if not isinstance(self.owner, str) or (self.kind != "logic" and not self.owner):
            raise ValueError("state/artifact requires an explicit owner")
        if not self.provides or any(not isinstance(v, tuple) for v in
                (self.provides, self.requires, self.capabilities, self.tests, self.sources, self.startup_only, self.by_address, self.by_value)):
            raise ValueError("atom contracts must be immutable tuples")
        if any(not isinstance(v, str) or not v for group in (self.provides, self.requires, self.capabilities, self.tests, self.sources, self.startup_only, self.by_address, self.by_value) for v in group):
            raise ValueError("atom declarations require nonempty string entries")
        captured = self.by_address + self.by_value
        if (len(set(captured)) != len(captured) or not set(captured) <= set(self.requires)
                or set(captured).intersection(self.startup_only) or (captured and self.kind != "artifact")):
            raise ValueError("invalid artifact capture bindings")
        if not set(self.startup_only) <= set(self.requires) or len(set(self.startup_only)) != len(self.startup_only):
            raise ValueError("startup-only dependencies must be declared in requires")
        for contracts in (self.provides, self.requires):
            if len(set(contracts)) != len(contracts) or any(not _CONTRACT.fullmatch(c) for c in contracts):
                raise ValueError("invalid or duplicate versioned contract")


@dataclass(frozen=True)
class Plan:
    atoms: tuple[Atom, ...]
    capabilities: tuple[str, ...]

    def public_dict(self):
        return {"schema_version": 1, "capabilities": list(self.capabilities),
                "atoms": [{k: v for k, v in asdict(atom).items() if v or k not in ("by_address", "by_value")}
                          for atom in self.atoms]}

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


def change_plan(old: Plan, new: Plan, *, environment_changed=False, changed_files=(), rebuild_empty_state=()):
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
        added = {a.id for a in all_atoms if contracts.intersection(set(a.requires) - set(a.startup_only))} - affected
        if not added:
            break
        affected.update(added)
    actions = {}
    for a in all_atoms:
        if a.kind == "logic":
            continue
        if a.id not in affected:
            action = "retain_candidate"
        elif (before.get(a.id) != after.get(a.id) or a.id in changed) and a.kind == "state":
            action = "restart"
        elif a.kind == "artifact":
            action = "invalidate_rebuild"
        else:
            action = "rebuild_empty" if a.id in rebuild_empty_state else "restart"
        actions[a.id] = {"owner": a.owner, "kind": a.kind, "action": action}
    return {
        "state_actions": actions,
        "changed_atoms": sorted(changed),
        "unmapped_files": sorted(unmapped),
        "affected_atoms": sorted(affected),
        "capture_changes": {
            a.id: {"by_address": sorted(contracts.intersection(a.by_address)),
                   "by_value": sorted(contracts.intersection(a.by_value))}
            for a in new.atoms if a.id in affected and (a.by_address or a.by_value)
        },
        "retained_state": [],
        "unchanged_state_candidates": sorted(a.id for a in new.atoms if a.kind == "state" and a.id not in affected),
        "invalidate_artifacts": sorted({a.id for a in all_atoms if a.kind == "artifact" and a.id in affected}),
        "required_tests": sorted({t for a in all_atoms if a.id in affected for t in a.tests}),
        "action": "cold_restart" if affected else "no_change",
    }


class EffectScope:
    """Owner-local reversible registrations; failed undo retains its providers.

    Setup must either return its undo or leave no side effect on failure.
    Unlike best-effort cleanup, a failed undo stops reverse release until safe.
    """
    def __init__(self):
        self.owner = get_ident()
        self._undos = []
        self.closed = False

    def _check(self):
        if get_ident() != self.owner:
            raise RuntimeError("effect scope belongs to its owner thread")

    def defer(self, undo):
        self._check()
        if self.closed or not callable(undo):
            raise ValueError("active effect scope requires callable undo")
        self._undos.append(undo)

    def effect(self, setup):
        self._check()
        if self.closed:
            raise RuntimeError("effect scope is closed")
        self.defer(setup())

    def assign(self, obj, name, value):
        previous = getattr(obj, name)
        def setup():
            setattr(obj, name, value)
            return lambda: setattr(obj, name, previous)
        self.effect(setup)

    def close(self):
        self._check()
        while self._undos:
            if self._undos[-1]() is not None:
                raise RuntimeError("effect undo must return None after safe release")
            self._undos.pop()
        self.closed = True


@dataclass(frozen=True)
class Bound:
    value: object
    close: Callable[[], None] | None = None
    start: Callable[[], None] | None = None

    def managed(self, effects):
        """Stop the consumer before releasing its leases, including after partial startup."""
        fence = self.close
        def close():
            nonlocal fence
            if fence is not None:
                if fence() is not None:
                    raise RuntimeError("close must return None after safe release")
                fence = None
            effects.close()
        return Bound(self.value, close, self.start)


@dataclass(frozen=True)
class ServiceRef:
    """Generation-checked handle at an execution boundary; no tensor proxy."""
    runtime: "Bindings"
    contract: str
    provider_id: str
    instance_id: str
    consumer_instance: str | None = None
    consumer_id: str | None = None

    def get(self):
        runtime = self.runtime
        runtime._check_owner()
        if (runtime._instances.get(self.provider_id) != self.instance_id
                or self.provider_id not in runtime._active):
            raise RuntimeError(f"stale service reference: {self.contract}")
        if self.consumer_instance is not None:
            if runtime._instances.get(self.consumer_id) != self.consumer_instance:
                raise RuntimeError(f"stale service reference: consumer {self.consumer_id}")
            if runtime._constructing == self.consumer_instance or (
                    runtime._verifying and self.consumer_id in runtime._active):
                return runtime._values[self.contract]
        return runtime.get(self.contract)

    def __call__(self, *args, **kwargs):
        return self.get()(*args, **kwargs)


class DecisionUncertain(RuntimeError):
    """The owner may have committed. Never rebind the old resources on this signal."""


@dataclass(frozen=True)
class PreparedAtoms:
    """Single-use owner-local ticket. Preparation never runs provider code."""
    base: Plan
    epoch: int
    target: Plan
    factories: MappingProxyType
    affected: frozenset[str]


class Bindings:
    """Owner-thread lifecycle. Factories own any partial initialization on error.
    Bound.start runs only after ownership is recorded. Its close must be safe
    after partial initialization. A failed close keeps the dependency chain alive.
    """
    def __init__(self, plan: Plan, factories, *, config_store=None, flags=None, resources=None):
        if resolve(plan.atoms, plan.capabilities) != plan:
            raise ValueError("bindings require a resolved plan")
        self.plan = plan
        self.owner = get_ident()
        self.instance_id = uuid4().hex
        self.epoch = 0
        self._active = set()
        self._instances = {}
        self._dependency_instances = {}
        self._changing = False
        self._prepared = None
        self._disposed = set()
        self._owned = []
        self._values = {}
        self._contexts = {}
        self._constructing = None
        self._verifying = False
        from nanoxpu.context import RuntimeFlags, ResourceLeases
        self.config_store = config_store
        self.flags = flags if flags is not None else RuntimeFlags()
        self.resources = resources if resources is not None else ResourceLeases()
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
                self._load(a)
        except BaseException:
            self.close()
            raise
        self.ready = True
        return self

    def _load(self, atom):
        from nanoxpu.context import UnitContext, UnitDependencies
        deps_values = {c: self._values[c] for c in atom.requires}
        providers = {c: a.id for a in self.plan.atoms for c in a.provides}
        instances = {c: self._instances[providers[c]] for c in atom.requires}
        captured = {c: generation for c, generation in instances.items()
                    if c not in atom.startup_only and c not in atom.by_value}
        instance_id = uuid4().hex
        self._instances[atom.id] = instance_id
        self._dependency_instances[atom.id] = captured
        effects = EffectScope()
        context = UnitContext(atom.id, instance_id, deps_values, config_store=self.config_store,
                              flags=self.flags, resources=self.resources, effects=effects,
                              reference_factory=lambda c: ServiceRef(self, c, providers[c], instances[c], instance_id, atom.id))
        self._contexts[atom.id] = context
        # Own the effect scope before executing factory code. If construction
        # raises after registering callbacks/leases, close() still sees them.
        placeholder = Bound(None, effects.close)
        self._owned.append((atom, placeholder))
        self._disposed.discard(atom.id)
        try:
            self._constructing = instance_id
            resource = self.factories[atom.id](UnitDependencies(deps_values, context))
            if not isinstance(resource, Bound):
                raise TypeError(f"{atom.id}: factory must return Bound")

            owned = resource.managed(effects)
            self._owned[-1] = (atom, owned)
            if owned.start is not None:
                owned.start()
            context.activate()
            self._values.update({c: resource.value for c in atom.provides})
            self._active.add(atom.id)
        finally:
            self._constructing = None

    def _unload(self, atom_id):
        for index in range(len(self._owned) - 1, -1, -1):
            atom, resource = self._owned[index]
            if atom.id != atom_id:
                continue
            if resource.close is not None and resource.close() is not None:
                raise RuntimeError("close must return None after safe release")
            self._owned.pop(index)
            self._active.discard(atom.id)
            self._disposed.add(atom.id)
            self._instances.pop(atom.id, None)
            self._dependency_instances.pop(atom.id, None)
            self._contexts.pop(atom.id, None)
            for contract in atom.provides:
                self._values.pop(contract, None)
            return

    def prepare(self, target: Plan, *, base_identity: str, replacements, rebuild_empty_state=(), base_epoch=None):
        self._check_owner()
        if not self.ready or self.closed or self._changing or self._prepared is not None:
            raise RuntimeError("atom runtime unavailable for change")
        old, old_factories = self.plan, self.factories
        if base_identity != old.identity:
            raise ValueError("stale atom plan identity")
        if base_epoch is not None and (type(base_epoch) is not int or base_epoch != self.epoch):
            raise ValueError("stale atom epoch")
        if resolve(target.atoms, target.capabilities) != target:
            raise ValueError("apply requires a resolved plan")
        impact = change_plan(old, target, rebuild_empty_state=rebuild_empty_state)
        affected = set(impact["affected_atoms"])
        direct = set(impact["changed_atoms"])
        next_ids = {a.id for a in target.atoms}
        replacements = dict(replacements)
        if set(replacements) != direct & next_ids or not all(map(callable, replacements.values())):
            raise ValueError("replacement factories must match changed target atoms")
        owners = {a.id: (a.kind, a.owner) for a in old.atoms if a.kind != "logic"}
        if (old.capabilities != target.capabilities or
                owners != {a.id: (a.kind, a.owner) for a in target.atoms if a.kind != "logic"} or
                any(v["action"] == "restart" for v in impact["state_actions"].values())):
            raise ValueError("affected state requires restart or compatible empty rebuild authorization")
        next_factories = {key: replacements[key] if key in replacements else old_factories[key] for key in next_ids}
        self._prepared = PreparedAtoms(old, self.epoch, target, MappingProxyType(next_factories), frozenset(affected))
        return self._prepared

    def _consume(self, prepared):
        self._check_owner()
        if prepared is None or prepared is not self._prepared:
            raise ValueError("stale or foreign atom preparation")
        self._prepared = None

    def abort(self, prepared):
        self._consume(prepared)

    def execute(self, prepared, *, quiesce, verify, before_commit=lambda: None):
        """Only execution may fence, unload or verify. An uncertain close retains its owners."""
        self._consume(prepared)
        old, old_factories = self.plan, self.factories
        if not self.ready or old is not prepared.base or prepared.epoch != self.epoch:
            raise ValueError("atom preparation no longer matches the runtime")
        target, affected = prepared.target, prepared.affected
        impact = change_plan(old, target, rebuild_empty_state=affected)
        if not affected:
            return impact
        if not all(map(callable, (quiesce, verify, before_commit))):
            raise TypeError("quiescence, verifier and commit callbacks required")
        self._changing = True
        try:
            if quiesce() is not True:
                raise RuntimeError("atom apply requires a positive quiescence proof")
            self.ready = False
            # A failed old close is not a safe point for rollback or new execution.
            for atom in reversed(old.atoms):
                if atom.id in affected:
                    self._unload(atom.id)
            self.plan = target
            self.factories = prepared.factories
            try:
                for atom in target.atoms:
                    if atom.id in affected:
                        self._load(atom)
                self._verifying = True
                try:
                    if verify(MappingProxyType(dict(self._values))) is not True:
                        raise ValueError("candidate atom verification failed")
                finally:
                    self._verifying = False
                before_commit()
            except DecisionUncertain:
                # No admission, rollback or release without a known decision.
                raise
            except BaseException:
                # Do not reinstall the old graph unless all candidate users are fenced.
                for atom in reversed(target.atoms):
                    if atom.id in affected:
                        self._unload(atom.id)
                self.plan, self.factories = old, old_factories
                for atom in old.atoms:
                    if atom.id in affected:
                        self._load(atom)
                self.ready = True
                raise
            self.ready = True
            self.epoch += 1
            return {**impact, "action": "empty_apply", "epoch": self.epoch,
                    "retained_state": sorted(a.id for a in target.atoms if a.kind == "state" and a.id not in affected)}
        finally:
            self._changing = False

    def apply(self, target: Plan, *, base_identity: str, replacements, quiesce,
              verify, rebuild_empty_state=(), before_commit=lambda: None, base_epoch=None):
        prepared = self.prepare(target, base_identity=base_identity, replacements=replacements,
                                rebuild_empty_state=rebuild_empty_state, base_epoch=base_epoch)
        return self.execute(prepared, quiesce=quiesce, verify=verify, before_commit=before_commit)

    def get(self, contract):
        self._check_owner()
        if not self.ready or self._changing:
            raise RuntimeError("bindings not ready")
        return self._values[contract]

    def capture_guard(self, atom_id):
        """Capture by-address storage generations and explicit by-value fingerprints."""
        self._check_owner()
        atom = next(a for a in self.plan.atoms if a.id == atom_id)
        providers = {c: a.id for a in self.plan.atoms for c in a.provides}
        captured_ids = (atom.id, *(providers[c] for c in atom.by_address + atom.by_value))
        address_values = tuple(self._values[c] for c in atom.by_address)
        value_values = tuple(self._values[c] for c in atom.by_value)

        def storage_token(value):
            token = getattr(value, "storage_token", None)
            if token is None:
                raise TypeError("by-address provider must expose storage_token")
            return token() if callable(token) else token

        def value_token(value):
            capture = getattr(value, "capture_value", None)
            if not callable(capture):
                raise TypeError("by-value provider must expose capture_value")
            return capture()

        def signature():
            return (tuple(self._instances.get(i) for i in captured_ids),
                    tuple(storage_token(value) for value in address_values),
                    tuple(value_token(value) for value in value_values))

        captured = signature()
        def check():
            self._check_owner()
            if captured[0] != tuple(self._instances.get(i) for i in captured_ids) or signature() != captured:
                raise RuntimeError("stale artifact capture; rebuild before replay")
        return check

    def reference(self, contract):
        self.get(contract)  # Requires an active, owner-local scope.
        provider = next(a for a in self.plan.atoms if contract in a.provides)
        return ServiceRef(self, contract, provider.id, self._instances[provider.id])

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
                         "provides": atom.provides, "requires": atom.requires, "status": status,
                         "instance_id": self._instances.get(atom.id),
                         **(self._contexts[atom.id].snapshot() if atom.id in self._contexts else {}),
                         "dependency_instances": dict(self._dependency_instances.get(atom.id, {}))})
        return {"instance_id": self.instance_id, "plan_identity": self.plan.identity, "epoch": self.epoch,
                "ready": self.ready, "closed": self.closed, "atoms": rows}

    def close(self):
        self._check_owner()
        if self._changing:
            raise RuntimeError("cannot close during atom apply")
        self._prepared = None
        self.ready = False
        # Apply can retain an atom while rebuilding its startup-only predecessor.
        # Use resolved dependency order, not insertion order, when closing.
        for atom in reversed(self.plan.atoms):
            self._unload(atom.id)
        if self._owned:
            raise RuntimeError("unmapped owned atoms remain; restart required")
        self.closed = True


def candidate_identity(plan: Plan, *, source: str, config: str, model: str, vendor: str, topology: str) -> str:
    """Bind externally verified fingerprints to a candidate; does not attest their truth."""
    fields = {"source": source, "config": config, "model": model, "vendor": vendor, "topology": topology}
    if any(not isinstance(v, str) or not v for v in fields.values()):
        raise ValueError("all candidate provenance fingerprints are required")
    payload = {"schema_version": 1, "plan": plan.identity, **fields}
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
