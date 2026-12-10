"""Versioned trusted local Python provider snapshots.

A snapshot is executable code, not a sandbox. Only an operator who already
has code execution authority may stage it. Imports outside this single file
use the installed environment; shared/framework/native changes need restart.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import ModuleType
import os
import re
import sys
from uuid import uuid4

from nanoxpu.atoms import Bound, EffectScope
from nanoxpu.atom_registry import Provider

MAX_SOURCE_BYTES = 1024 * 1024


def read_source(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError("provider source exceeds 1 MiB")
    return data


@dataclass(frozen=True)
class SnapshotFactory:
    path: str
    digest: str
    entry: str

    def verified_code(self):
        data = read_source(self.path)
        if sha256(data).hexdigest() != self.digest:
            raise ValueError("provider source digest mismatch")
        return compile(data, self.path, "exec", dont_inherit=True)

    def __call__(self, deps):
        code = self.verified_code()
        name = "_nanoxpu_provider_" + self.digest + "_" + uuid4().hex
        module = ModuleType(name)
        module.__file__ = self.path
        effects = EffectScope()
        sys.modules[name] = module
        def remove_module():
            sys.modules.pop(name, None)
        effects.defer(remove_module)
        try:
            exec(code, module.__dict__)
            bound = getattr(module, self.entry)(deps)
            if not isinstance(bound, Bound):
                raise TypeError("snapshot entry must return Bound")
        except BaseException:
            effects.close()
            raise
        if bound.close is not None:
            effects.defer(bound.close)
        return Bound(bound.value, effects.close, bound.start)


def stage_provider(atom, path, store, *, entry="build"):
    """Copy approved bytes to a private content-addressed file; do not execute."""
    if atom.kind != "logic" or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry):
        raise ValueError("only trusted Python logic providers can be staged")
    data = read_source(path)
    digest = sha256(data).hexdigest()
    root = Path(store).resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    blob = root / (digest + ".py")
    compile(data, str(blob), "exec", dont_inherit=True)
    if not blob.exists():
        temporary = root / (uuid4().hex + ".tmp")
        try:
            fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, blob)
        finally:
            temporary.unlink(missing_ok=True)
    factory = SnapshotFactory(str(blob), digest, entry)
    factory.verified_code()
    return Provider(replace(atom, impl=f"snapshot:{digest}:{entry}"), factory)


def add_snapshots(existing, additions):
    """Append only verified, content-addressed providers; never overwrite a key."""
    result = {(p.atom.id, p.atom.impl): p for p in existing}
    for p in additions:
        if not isinstance(p.factory, SnapshotFactory) or p.atom.impl != f"snapshot:{p.factory.digest}:{p.factory.entry}":
            raise ValueError("expected versioned source provider")
        p.factory.verified_code()
        key = (p.atom.id, p.atom.impl)
        if key in result and result[key] != p:
            raise ValueError("snapshot provider identity conflict")
        result[key] = p
    return tuple(result.values())


def restore_snapshots(plan, store):
    """Reconstruct only content-addressed providers explicitly selected by a plan."""
    providers = []
    for atom in plan.atoms:
        if not atom.impl.startswith("snapshot:"):
            continue
        parts = atom.impl.split(":")
        if (len(parts) != 3 or not re.fullmatch(r"[a-f0-9]{64}", parts[1])
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", parts[2]) or atom.kind != "logic"):
            raise ValueError("invalid source snapshot identity")
        _, digest, entry = parts
        factory = SnapshotFactory(str(Path(store).resolve() / (digest + ".py")), digest, entry)
        factory.verified_code()
        providers.append(Provider(atom, factory))
    return tuple(providers)
