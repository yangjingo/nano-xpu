"""Process-local Unit Context: config bindings, flags, leases and read provenance."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from math import isfinite
from threading import get_ident
from types import MappingProxyType
from typing import Any, Literal
from uuid import uuid4

Binding = Literal["live", "plan", "startup"]
Phase = Literal["runtime", "plan_build", "startup"]


class ContextError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConfigDecl:
    key: str
    owner: str
    value_type: type
    default: Any
    binding: Binding
    readers: tuple[str, ...]
    validator: Callable[[Any], bool] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if not self.key or not self.owner or self.binding not in ("live", "plan", "startup"):
            raise ValueError("invalid config declaration")
        if not self.readers or len(set(self.readers)) != len(self.readers):
            raise ValueError("config readers must be nonempty and unique")
        if not self.valid(self.default):
            raise TypeError(f"invalid default for {self.key}")

    def valid(self, value):
        return (type(value) is self.value_type and
                (not isinstance(value, float) or isfinite(value)) and
                (self.validator is None or self.validator(value)))


@dataclass(frozen=True)
class ConfigRead:
    key: str
    reader: str
    instance: str
    phase: Phase
    value_hash: str
    plan_id: str | None = None


@dataclass(frozen=True)
class ConfigCandidate:
    token: str
    store: str
    epoch: int
    changes: Mapping[str, Any]
    reload_units: tuple[str, ...]
    rebuild_plans: tuple[str, ...]
    startup_units: tuple[str, ...]
    hooks: tuple[tuple[str, str, str, Callable[[Any], None]], ...]


@dataclass(frozen=True)
class ConfigCommit:
    epoch: int
    changed: Mapping[str, Any]
    hooks_called: tuple[tuple[str, str], ...]
    reload_units: tuple[str, ...]
    rebuild_plans: tuple[str, ...]
    startup_units: tuple[str, ...]


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()[:16]


class ConfigStore:
    """Strict declarations and per-instance read records; changes commit at a safe point."""
    def __init__(self, declarations, values=None):
        self.owner = get_ident()
        self.instance = uuid4().hex
        self.epoch = 0
        declarations = tuple(declarations)
        self.declarations = {d.key: d for d in declarations}
        if len(self.declarations) != len(declarations):
            raise ValueError("duplicate config key")
        values = {} if values is None else dict(values)
        if set(values) - self.declarations.keys():
            raise ValueError("values contain undeclared config keys")
        self.values = {k: values.get(k, d.default) for k, d in self.declarations.items()}
        for k, v in self.values.items():
            if not self.declarations[k].valid(v):
                raise TypeError(f"invalid initial value for {k}")
        self.runtime_reads, self.startup_reads, self.plan_reads = {}, {}, {}
        self.hooks, self.staged = {}, {}
        self.failed = self.committing = False

    def _check(self, *, disposing=False):
        if get_ident() != self.owner:
            raise ContextError("config store belongs to its owner thread")
        if self.failed and not disposing:
            raise ContextError("config store is poisoned; restart required")

    def read(self, key, *, reader, instance, phase="runtime", plan_id=None):
        self._check()
        decl = self.declarations.get(key)
        if decl is None or reader not in decl.readers:
            raise KeyError(f"{reader} is not declared to read {key}")
        if phase not in ("runtime", "plan_build", "startup") or (phase == "plan_build" and not plan_id):
            raise ValueError("invalid config read phase")
        value = self.values[key]
        record = ConfigRead(key, reader, instance, phase, _hash(value), plan_id)
        identity = (key, reader, instance)
        if (identity not in self.runtime_reads and identity not in self.startup_reads) or phase == "plan_build":
            self.staged.clear()
        if phase == "runtime":
            self.runtime_reads.setdefault(identity, record)
        elif phase == "startup":
            self.startup_reads.setdefault(identity, record)
        else:
            records = self.plan_reads.setdefault(plan_id, [])
            records[:] = [r for r in records if (r.key, r.reader, r.instance) != identity]
            records.append(record)
        _report(ValueDep("config", key, value, lambda: self.values[key]))
        return value

    def on_config(self, key, *, reader, instance, handler):
        self._check()
        decl = self.declarations.get(key)
        observed = any(r.key == key and r.reader == reader and r.instance == instance
                       for r in (*self.runtime_reads.values(), *self.startup_reads.values()))
        if decl is None or reader not in decl.readers or decl.binding != "live" or not callable(handler) or not observed:
            raise ValueError("config hook requires a prior declared read of a live key")
        hooks = self.hooks.setdefault(key, {})
        identity = (reader, instance)
        if identity in hooks:
            raise ValueError("duplicate config hook")
        # A handler object can be registered again after removal. An older
        # release callback must not remove the newer registration.
        def registered(value):
            return handler(value)
        hooks[identity] = registered
        self.staged.clear()

        def unregister():
            self._check(disposing=True)
            current = self.hooks.get(key, {})
            if current.get(identity) is not registered:
                return
            self.staged.clear()
            current.pop(identity, None)
            if not current:
                self.hooks.pop(key, None)
        return unregister

    def stage(self, changes, *, base_epoch):
        self._check()
        if type(base_epoch) is not int or base_epoch != self.epoch:
            raise ValueError("stale config epoch")
        if not isinstance(changes, Mapping) or not changes:
            raise ValueError("config changes must be a nonempty mapping")
        changed, reload_units, rebuild_plans, startup_units, hooks = {}, set(), set(), set(), []
        for key, value in changes.items():
            decl = self.declarations.get(key)
            if decl is None or not decl.valid(value):
                raise ValueError(f"undeclared or invalid config value: {key}")
            if value == self.values[key]:
                continue
            changed[key] = value
            if decl.binding == "live":
                registered = self.hooks.get(key, {})
                hooks.extend((key, reader, instance, fn)
                             for (reader, instance), fn in registered.items())
                hook_readers = {reader for reader, _ in registered}
                reload_units.update(set(decl.readers) - hook_readers)
                reload_units.update(r.reader for r in (*self.runtime_reads.values(), *self.startup_reads.values())
                                    if r.key == key and (r.reader, r.instance) not in registered)
            elif decl.binding == "plan":
                plans = {pid for pid, reads in self.plan_reads.items() if any(r.key == key for r in reads)}
                rebuild_plans.update(plans or decl.readers)
            else:
                startup_units.update(decl.readers)
        if hooks and (reload_units or rebuild_plans or startup_units):
            raise ContextError("split live hooks and Unit/plan actions into separate change-sets")
        token = uuid4().hex
        candidate = ConfigCandidate(token, self.instance, self.epoch, MappingProxyType(changed),
            tuple(sorted(reload_units)), tuple(sorted(rebuild_plans)), tuple(sorted(startup_units)), tuple(hooks))
        self.staged[token] = candidate
        return candidate

    def abort(self, candidate):
        self._check()
        self.staged.pop(candidate.token, None)

    def commit(self, candidate, *, apply=None):
        self._check()
        if self.committing:
            raise ContextError("nested config commit")
        if (candidate.store != self.instance or self.staged.get(candidate.token) is not candidate
                or candidate.epoch != self.epoch):
            raise ValueError("stale or foreign config candidate")
        del self.staged[candidate.token]
        if not candidate.changes:
            return ConfigCommit(self.epoch, MappingProxyType({}), (), (), (), ())
        actions = candidate.reload_units or candidate.rebuild_plans or candidate.startup_units
        if actions and apply is None:
            raise ContextError("config change requires Unit/plan actions")
        undo_actions, called = None, []
        old = {k: self.values[k] for k in candidate.changes}
        self.committing = True
        try:
            if actions:
                result = apply(candidate)
                if callable(result):
                    undo_actions = result
                elif result is not True:
                    raise ContextError("config action plan rejected")
                if candidate.hooks and not callable(result):
                    raise ContextError("mixed config actions and hooks require an action rollback")
            for key, reader, instance, handler in candidate.hooks:
                called.append((key, reader, instance, handler))
                handler(candidate.changes[key])
        except BaseException:
            failures = []
            for key, reader, instance, handler in reversed(called):
                try:
                    handler(old[key])
                except BaseException as exc:
                    failures.append(exc)
            if undo_actions:
                try:
                    undo_actions()
                except BaseException as exc:
                    failures.append(exc)
            if failures:
                self.failed = True
                raise ContextError("config rollback failed; restart required") from failures[0]
            raise
        finally:
            self.committing = False
        self.values.update(candidate.changes)
        self.staged.clear()
        self.epoch += 1
        return ConfigCommit(self.epoch, candidate.changes,
            tuple((k, r) for k, r, _, _ in called), candidate.reload_units,
            candidate.rebuild_plans, candidate.startup_units)

    def inspect(self):
        self._check()
        return {"epoch": self.epoch, "bindings": {
            k: {"owner": d.owner, "mode": d.binding, "readers": d.readers, "value": self.values[k]}
            for k, d in sorted(self.declarations.items())},
            "reads": self.reads_snapshot()}

    def reads_snapshot(self):
        self._check()
        return {"runtime": tuple(asdict(r) for r in self.runtime_reads.values()),
                "startup": tuple(asdict(r) for r in self.startup_reads.values()),
                "plan_build": {key: tuple(asdict(r) for r in reads)
                               for key, reads in self.plan_reads.items()}}

    def audit_reader(self, reader, instance=None):
        self._check()
        declared = {k for k, d in self.declarations.items() if reader in d.readers}
        def match(r):
            return r.reader == reader and (instance is None or r.instance == instance)
        observed = {r.key for r in (*self.runtime_reads.values(), *self.startup_reads.values()) if match(r)}
        observed.update(r.key for rs in self.plan_reads.values() for r in rs if match(r))
        return {"reader": reader, "unused": sorted(declared - observed), "observed": sorted(observed)}

    def forget_instance(self, reader, instance):
        """Drop read provenance and hooks when a Unit instance is disposed.

        Staged candidates may contain callbacks or rebuild decisions derived from
        this instance. Invalidate them conservatively rather than committing stale
        work after a Unit reload.
        """
        self._check(disposing=True)
        if not isinstance(reader, str) or not reader or not isinstance(instance, str) or not instance:
            raise ValueError("reader and instance are required")
        removed = False
        for records in (self.runtime_reads, self.startup_reads):
            for identity, record in tuple(records.items()):
                if record.reader == reader and record.instance == instance:
                    del records[identity]
                    removed = True
        for plan_id, records in tuple(self.plan_reads.items()):
            remaining = [record for record in records
                         if (record.reader, record.instance) != (reader, instance)]
            if len(remaining) != len(records):
                removed = True
                if remaining:
                    self.plan_reads[plan_id] = remaining
                else:
                    del self.plan_reads[plan_id]
        for key, hooks in tuple(self.hooks.items()):
            if hooks.pop((reader, instance), None) is not None:
                removed = True
            if not hooks:
                del self.hooks[key]
        # A candidate can retain an old hook or a rebuild decision for this Unit.
        # The owner thread must stage again against the new runtime generation.
        self.staged.clear()
        return removed


@dataclass(frozen=True)
class ValueDep:
    source: str
    name: str
    value: Any
    current: Callable[[], Any] | None = None


_observers: ContextVar[tuple[Callable[[ValueDep], None], ...]] = ContextVar("nano_value_observers", default=())


@contextmanager
def observe_values(observer):
    token = _observers.set((*_observers.get(), observer))
    try:
        yield
    finally:
        _observers.reset(token)


def _report(dep):
    for observer in _observers.get():
        observer(dep)


class RuntimeFlags:
    def __init__(self):
        self.owner = get_ident()
        self.values = {}
        self.overrides = {}

    def _check(self):
        if get_ident() != self.owner:
            raise ContextError("runtime flags belong to their owner thread")

    def get(self, key, default=None):
        self._check()
        def current():
            if key in self.overrides:
                return self.overrides[key][1]
            return self.values.get(key, default)
        value = current()
        _report(ValueDep("flag", key, value, current))
        return value

    def set(self, key, value):
        self._check()
        if not isinstance(key, str) or not key:
            raise ValueError("flag key must be nonempty")
        self.values[key] = value

    def snapshot(self):
        self._check()
        return MappingProxyType({**self.values, **{k: v for k, (_, v) in self.overrides.items()}})

    def restore(self, values):
        self._check()
        if self.overrides:
            raise ContextError("cannot restore flags owned by active Units")
        self.values = dict(values)


class UnitFlags:
    """One writer per scoped key; disposing that Unit reveals the previous base value."""
    def __init__(self, context, flags):
        self.context, self.flags = context, flags

    def get(self, key, default=None):
        self.context._check()
        return self.flags.get(key, default)

    def set(self, key, value):
        self.context._check()
        self.flags._check()
        if not isinstance(key, str) or not key:
            raise ValueError("flag key must be nonempty")
        entries = self.flags.overrides
        if key in entries and entries[key][0] != self.context.instance:
            raise ContextError("runtime flag already owned by another Unit")
        if key not in entries:
            def release():
                del entries[key]
            self.context.effects.defer(release)
        entries[key] = self.context.instance, value


class ResourceLeases:
    def __init__(self, stream_factory=None):
        self.owner = get_ident()
        self.stream_factory = stream_factory
        self.streams, self.buffers = {}, {}

    def _check(self):
        if get_ident() != self.owner:
            raise ContextError("resource leases belong to their owner thread")

    def lease_stream(self, owner, name, device=0):
        self._check()
        if self.stream_factory is None:
            raise ContextError("stream provider unavailable")
        key = (name, device)
        lease = self.streams.get(key)
        if lease is None:
            lease = self.streams[key] = {"value": self.stream_factory(device), "holders": set()}
        if owner in lease["holders"]:
            raise ValueError("duplicate stream lease")
        lease["holders"].add(owner)
        released = False
        def release():
            nonlocal released
            self._check()
            current = self.streams.get(key)
            if released or current is not lease or owner not in current["holders"]:
                return
            if len(current["holders"]) == 1:
                close = getattr(current["value"], "close", None)
                if callable(close) and close() is not None:
                    raise ContextError("stream lease release not confirmed")
                del self.streams[key]
            else:
                current["holders"].remove(owner)
            released = True
        return lease["value"], release

    def lease_buffer(self, owner, name, factory):
        self._check()
        key = (owner, name)
        if key in self.buffers:
            raise ValueError("duplicate buffer lease")
        self.buffers[key] = factory()
        released = False
        def release():
            nonlocal released
            self._check()
            if released or key not in self.buffers:
                return
            value = self.buffers[key]
            close = getattr(value, "close", None)
            if callable(close) and close() is not None:
                raise ContextError("buffer lease release not confirmed")
            del self.buffers[key]
            released = True
        return self.buffers[key], release

    def held_by(self, owner):
        self._check()
        return sorted([f"stream:{n}@{d}" for (n, d), x in self.streams.items() if owner in x["holders"]] +
                      [f"buffer:{n}" for (o, n) in self.buffers if o == owner])


class UnitContext:
    def __init__(self, unit_id, instance, dependencies, *, config_store=None, flags=None, resources=None, effects=None, reference_factory=None):
        self.unit_id, self.instance = unit_id, instance
        self.dependencies = MappingProxyType(dict(dependencies))
        self.effects, self.store, self.resources = effects, config_store, resources
        self.reference_factory = reference_factory
        self.flags = UnitFlags(self, flags if flags is not None else RuntimeFlags())
        self.phase, self.plan_id = "startup", None
        if self.store is not None and self.effects is not None:
            def forget_config():
                self.store.forget_instance(self.unit_id, self.instance)
            self.effects.defer(forget_config)

    def _check(self):
        if self.effects is not None:
            self.effects._check()
            if self.effects.closed:
                raise ContextError("Unit context disposed")

    def activate(self):
        self._check()
        self.phase, self.plan_id = "runtime", None

    def snapshot(self):
        return {"leases": self.resources.held_by(self.instance),
                "flags": sorted(k for k, (owner, _) in self.flags.flags.overrides.items() if owner == self.instance),
                "config": self.store.audit_reader(self.unit_id, self.instance) if self.store else None}

    def config(self, key):
        self._check()
        if self.store is None:
            raise ContextError("config store unavailable")
        return self.store.read(key, reader=self.unit_id, instance=self.instance,
                               phase=self.phase, plan_id=self.plan_id)

    def on_config(self, key, handler):
        self._check()
        if self.store is None:
            raise ContextError("config store unavailable")
        undo = self.store.on_config(key, reader=self.unit_id, instance=self.instance, handler=handler)
        self.effects.defer(undo)

    @contextmanager
    def plan_scope(self, plan_id):
        self._check()
        previous = self.phase, self.plan_id
        self.phase, self.plan_id = "plan_build", plan_id
        try:
            yield
        finally:
            self.phase, self.plan_id = previous

    def use(self, contract):
        self._check()
        return self.dependencies[contract]

    def reference(self, contract):
        self._check()
        if contract not in self.dependencies or self.reference_factory is None:
            raise KeyError(f"no reference factory for declared dependency {contract}")
        return self.reference_factory(contract)

    def get(self, contract, default=None):
        self._check()
        return self.dependencies.get(contract, default)

    def effect(self, setup):
        self.effects.effect(setup)

    def register(self, registry, item):
        def setup():
            undo = registry.register(item)
            if not callable(undo):
                raise TypeError("registry must return an undo function")
            return undo
        self.effects.effect(setup)

    def lease_stream(self, name, device=0):
        self._check()
        if self.resources is None:
            raise ContextError("resource leases unavailable")
        value, undo = self.resources.lease_stream(self.instance, name, device)
        self.effects.defer(undo)
        return value

    def lease_buffer(self, name, factory):
        self._check()
        if self.resources is None:
            raise ContextError("resource leases unavailable")
        value, undo = self.resources.lease_buffer(self.instance, name, factory)
        self.effects.defer(undo)
        return value


class UnitDependencies(Mapping):
    def __init__(self, values, context):
        self._values = MappingProxyType(dict(values))
        self.context = context

    def __getitem__(self, key):
        return self.context.use(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self):
        return len(self._values)
