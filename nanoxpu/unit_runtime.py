"""Dynamic process-local Unit lifecycle matching RSInfer PENDING/ACTIVE/FAILED semantics."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import get_ident
from types import MappingProxyType
from uuid import uuid4

from nanoxpu.atoms import Atom, Bound, EffectScope, resolve
from nanoxpu.context import UnitContext, UnitDependencies, RuntimeFlags, ResourceLeases


@dataclass(frozen=True)
class UnitSpec:
    atom: Atom
    factory: object


@dataclass(frozen=True)
class UnitBatch:
    epoch: int
    specs: tuple[UnitSpec, ...]


def prepare_shards(shards):
    """Validate immutable declarations and compile trusted blobs without importing or starting Units."""
    from nanoxpu.source_snapshot import SnapshotFactory
    def check(shard):
        if not shard:
            raise ValueError("empty Unit shard")
        for spec in shard:
            if not isinstance(spec, UnitSpec) or not isinstance(spec.atom, Atom) or not callable(spec.factory):
                raise TypeError("expected a UnitSpec with a callable factory")
            if isinstance(spec.factory, SnapshotFactory):
                if spec.atom.impl != spec.factory.implementation:
                    raise ValueError("snapshot does not match Unit")
                spec.factory.verified_code()
                spec.factory.check_boundary(spec.atom)
        return shard
    shards = tuple(tuple(s) for s in shards)
    if not shards:
        raise ValueError("missing Unit shards")
    with ThreadPoolExecutor(max_workers=min(len(shards), 4)) as pool:
        return tuple(spec for shard in pool.map(check, shards) for spec in shard)


class UnitServiceRef:
    def __init__(self, runtime, contract, provider, instance, consumer=None, consumer_instance=None):
        self.runtime, self.contract = runtime, contract
        self.provider, self.instance = provider, instance
        self.consumer, self.consumer_instance = consumer, consumer_instance

    def get(self):
        self.runtime._check()
        if (self.runtime.states.get(self.provider) != "ACTIVE"
                or self.runtime.instances.get(self.provider) != self.instance):
            raise RuntimeError(f"stale Unit service reference: {self.contract}")
        if self.consumer is not None and (
                self.runtime.states.get(self.consumer) not in ("LOADING", "ACTIVE")
                or self.runtime.instances.get(self.consumer) != self.consumer_instance):
            raise RuntimeError(f"stale Unit service reference: consumer {self.consumer}")
        return self.runtime.use(self.contract)


class UnitRuntime:
    """Dynamic Unit registry. Missing providers wait in PENDING; failed loads are diagnosable.

    All lifecycle operations run on one owner thread. A provider removal first
    unloads active dependents in reverse load order; they remain registered PENDING
    and automatically reactivate if the contract is provided again.
    """
    def __init__(self, *, config_store=None, flags=None, resources=None, raise_on_failure=False):
        self.owner = get_ident()
        self.instance_id = uuid4().hex
        # Process-local registry revision; distinct from scheduler/TP transaction epochs.
        self.registry_epoch = 0
        self.raise_on_failure = raise_on_failure
        self.config_store = config_store
        self.flags = flags if flags is not None else RuntimeFlags()
        self.resources = resources if resources is not None else ResourceLeases()
        self.specs, self.providers, self.services = {}, {}, {}
        self.states, self.instances, self.contexts, self.owned = {}, {}, {}, {}
        self.load_order, self.diagnostics = [], []
        self.closed = False
        self._batch = None
        self._publishing = self._poisoned = False

    def _check(self, *, closing=False):
        if get_ident() != self.owner:
            raise RuntimeError("UnitRuntime belongs to its owner thread")
        if self.closed:
            raise RuntimeError("UnitRuntime is closed")
        if not closing and self._poisoned:
            raise RuntimeError("Unit batch cleanup incomplete; close required")

    def _check_epoch(self, expected_epoch):
        if self._publishing:
            raise RuntimeError("nested Unit mutation during batch")
        if expected_epoch is not None and (
                type(expected_epoch) is not int or expected_epoch != self.registry_epoch):
            raise RuntimeError("stale Unit registry epoch")

    def prepare(self, shards, *, capabilities=(), expected_epoch=None):
        self._check()
        self._check_epoch(expected_epoch)
        if self._batch or set(self.states.values()) - {"ACTIVE", "PENDING"}:
            raise RuntimeError("Unit registry not ready for preparation")
        epoch = self.registry_epoch
        specs = prepare_shards(shards)
        self._check_epoch(epoch)
        resolve((s.atom for s in (*self.specs.values(), *specs)), capabilities)
        self._batch = UnitBatch(epoch, specs)
        return self._batch

    def abort(self, batch):
        self._check()
        if batch is None or self._batch is not batch:
            raise ValueError("stale or foreign Unit batch")
        self._batch = None

    def execute(self, batch):
        self.abort(batch)
        self._check_epoch(batch.epoch)
        old_states = self.states.copy()
        self.registry_epoch += 1
        self._publishing = True
        try:
            for spec in batch.specs:
                self._install(spec)
            self._activate_pending()
        except BaseException:
            # Failed cleanup is not a fence. Leave the whole closure owned for close().
            self._poisoned = True
            if any(self.states[n] == "FAILED" for n in self.owned):
                raise
            for name in reversed(tuple(self.load_order)):
                if old_states.get(name) != "ACTIVE":
                    self._unload(name)
            for spec in batch.specs:
                self.specs.pop(spec.atom.id)
                for contract in spec.atom.provides:
                    self.providers.pop(contract)
            self.states = old_states
            self._poisoned = False
            raise
        finally:
            self._publishing = False
        return self.snapshot()

    def _install(self, spec):
        atom = spec.atom
        self.specs[atom.id] = spec
        for contract in atom.provides:
            self.providers[contract] = atom.id
        self.states[atom.id] = "PENDING"

    def register(self, atom, factory, *, expected_epoch=None):
        self._check()
        self._check_epoch(expected_epoch)
        if not isinstance(atom, Atom) or not callable(factory):
            raise TypeError("Unit registration requires an Atom and factory")
        if atom.id in self.specs:
            raise ValueError(f"duplicate Unit id {atom.id}")
        for contract in atom.provides:
            if contract in self.providers:
                raise ValueError(f"duplicate Unit provider {contract}")
        self._install(UnitSpec(atom, factory))
        self.registry_epoch += 1
        self._activate_pending()
        return self.states[atom.id]

    def _load(self, unit_id):
        spec = self.specs[unit_id]
        atom = spec.atom
        instance = uuid4().hex
        deps = {contract: self.services[contract] for contract in atom.requires}
        effects = EffectScope()
        context = UnitContext(atom.id, instance, deps, config_store=self.config_store,
                              flags=self.flags, resources=self.resources, effects=effects,
                              reference_factory=lambda contract: self.reference(
                                  contract, consumer=atom.id, consumer_instance=instance))
        self.instances[unit_id] = instance
        self.contexts[unit_id] = context
        self.states[unit_id] = "LOADING"
        self.owned[unit_id] = Bound(None, effects.close)
        try:
            resource = spec.factory(UnitDependencies(deps, context))
            if not isinstance(resource, Bound):
                raise TypeError("Unit factory must return Bound")

            self.owned[unit_id] = resource.managed(effects)
            if resource.start is not None:
                resource.start()
            context.activate()
            for contract in atom.provides:
                self.services[contract] = resource.value
            self.states[unit_id] = "ACTIVE"
            self.load_order.append(unit_id)
        except BaseException as exc:
            self.states[unit_id] = "FAILED"
            self.diagnostics.append({"unit": unit_id, "phase": "load", "error": repr(exc)})
            try:
                self.owned[unit_id].close()
            except BaseException as cleanup:
                self.diagnostics.append({"unit": unit_id, "phase": "cleanup", "error": repr(cleanup)})
                self.load_order.append(unit_id)
                raise RuntimeError(f"{unit_id} failed and cleanup is still owned") from cleanup
            self.owned.pop(unit_id, None)
            self.contexts.pop(unit_id, None)
            self.instances.pop(unit_id, None)
            if self.raise_on_failure or self._publishing:
                raise

    def _activate_pending(self):
        progress = True
        while progress:
            progress = False
            for unit_id, spec in tuple(self.specs.items()):
                if self.states.get(unit_id) != "PENDING":
                    continue
                if all(self.states.get(self.providers.get(c)) == "ACTIVE" for c in spec.atom.requires):
                    self._load(unit_id)
                    progress = True

    def retry_failed(self, unit_id, *, expected_epoch=None):
        self._check()
        self._check_epoch(expected_epoch)
        if self.states.get(unit_id) != "FAILED":
            raise ValueError("only FAILED Units can be retried")
        if unit_id in self.owned:
            self.owned[unit_id].close()
            self.owned.pop(unit_id)
            self.load_order.remove(unit_id)
        self.contexts.pop(unit_id, None)
        self.instances.pop(unit_id, None)
        self.states[unit_id] = "PENDING"
        self.registry_epoch += 1
        self._activate_pending()
        return self.states[unit_id]

    def _unload(self, unit_id, *, final=False):
        state = self.states.get(unit_id)
        if state in ("PENDING", "FAILED"):
            if unit_id in self.owned:
                self.owned[unit_id].close()
                self.owned.pop(unit_id)
                self.load_order.remove(unit_id)
            self.contexts.pop(unit_id, None)
            self.instances.pop(unit_id, None)
            self.states[unit_id] = "DISPOSED" if final else "PENDING"
            return
        if state not in ("ACTIVE", "UNLOADING"):
            return
        self.states[unit_id] = "UNLOADING"
        self.owned[unit_id].close()
        self.owned.pop(unit_id)
        spec = self.specs[unit_id]
        for contract in spec.atom.provides:
            self.services.pop(contract, None)
        self.contexts.pop(unit_id, None)
        self.instances.pop(unit_id, None)
        if unit_id in self.load_order:
            self.load_order.remove(unit_id)
        self.states[unit_id] = "DISPOSED" if final else "PENDING"

    def unregister(self, unit_id, *, expected_epoch=None):
        self._check()
        self._check_epoch(expected_epoch)
        if unit_id not in self.specs:
            raise KeyError(unit_id)
        self.registry_epoch += 1
        affected = {unit_id}
        contracts = set(self.specs[unit_id].atom.provides)
        while True:
            added = {name for name, spec in self.specs.items()
                     if name not in affected and contracts.intersection(spec.atom.requires)}
            if not added:
                break
            affected.update(added)
            contracts.update(c for name in added for c in self.specs[name].atom.provides)
        # Dependents first. If any close fails, retain that Unit and its provider.
        for name in reversed(tuple(self.load_order)):
            if name in affected and name != unit_id:
                self._unload(name)
        self._unload(unit_id, final=True)
        for contract in self.specs[unit_id].atom.provides:
            self.providers.pop(contract, None)
        self.specs.pop(unit_id)
        self.states.pop(unit_id, None)
        self._activate_pending()

    def use(self, contract):
        self._check()
        if contract not in self.services:
            raise KeyError(f"service unavailable: {contract}")
        provider = self.providers[contract]
        if self.states.get(provider) != "ACTIVE":
            raise RuntimeError(f"provider is not active: {contract}")
        return self.services[contract]

    def get(self, contract, default=None):
        self._check()
        return self.use(contract) if contract in self.services else default

    def reference(self, contract, *, consumer=None, consumer_instance=None):
        self.use(contract)
        provider = self.providers[contract]
        if consumer is not None and (
                not consumer_instance or self.instances.get(consumer) != consumer_instance
                or self.states.get(consumer) not in ("LOADING", "ACTIVE")):
            raise RuntimeError("cannot create a service reference for an inactive consumer")
        return UnitServiceRef(self, contract, provider, self.instances[provider],
                              consumer=consumer, consumer_instance=consumer_instance)

    def snapshot(self):
        self._check()
        return {"states": dict(self.states), "instances": dict(self.instances),
                "services": sorted(self.services), "load_order": tuple(self.load_order),
                "registry_epoch": self.registry_epoch,
                "diagnostics": tuple(self.diagnostics),
                "config_reads": {name: self.config_store.audit_reader(name)
                                 for name in self.states} if self.config_store else {}}

    def plan_snapshot(self, plan):
        """Report the public binding shape for a service running an installed plan."""
        result = self.snapshot()
        rows = []
        for atom in plan.atoms:
            rows.append({"id": atom.id, "kind": atom.kind, "impl": atom.impl,
                         "provides": atom.provides, "requires": atom.requires, "status": self.states[atom.id],
                         "instance_id": self.instances.get(atom.id),
                         **(self.contexts[atom.id].snapshot() if atom.id in self.contexts else {}),
                         "dependency_instances": {c: self.instances.get(self.providers.get(c))
                                                  for c in atom.requires if c not in atom.startup_only and c not in atom.by_value}})
        return {**result, "instance_id": self.instance_id, "plan_identity": plan.identity, "atoms": rows,
                "ready": all(r["status"] == "ACTIVE" for r in rows), "closed": self.closed}

    def close(self):
        self._check(closing=True)
        self._check_epoch(None)
        self._batch = None
        self.registry_epoch += 1
        for unit_id in reversed(tuple(self.load_order)):
            self._unload(unit_id, final=True)
        for unit_id in tuple(self.specs):
            if self.states.get(unit_id) not in ("DISPOSED",):
                self._unload(unit_id, final=True)
        if self.owned:
            raise RuntimeError("UnitRuntime cleanup incomplete")
        self.closed = True
