"""Versioned trusted local Python provider snapshots.

A snapshot is executable code, not a sandbox. Only an operator who already
has code execution authority may stage it. Imports outside this single file
use the installed environment; shared/framework/native changes need restart.
"""
import ast
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.abc import MetaPathFinder, Loader
from importlib.util import spec_from_loader
from importlib import import_module
import json
import shutil
import tempfile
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

    @property
    def implementation(self):
        return f"snapshot:{self.digest}:{self.entry}"

    def verified_code(self):
        data = read_source(self.path)
        if sha256(data).hexdigest() != self.digest:
            raise ValueError("provider source digest mismatch")
        return compile(data, self.path, "exec", dont_inherit=True)

    def check_boundary(self, atom):
        check_source(atom, read_source(self.path), self.path, self.entry)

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


def package_files(root):
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("snapshot package must be a real directory")
    files, size = {}, 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("snapshot package cannot contain symlinks")
        if path.is_dir():
            continue
        rel = path.relative_to(root)
        if (path.suffix != ".py" or not path.is_file() or
                any(not part.isidentifier() for part in (*rel.parts[:-1], path.stem))):
            raise ValueError("snapshot package contains unsupported path")
        data = read_source(path)
        size += len(data)
        if size > 4 * MAX_SOURCE_BYTES or len(files) >= 256:
            raise ValueError("snapshot package exceeds limits")
        files[rel.as_posix()] = data
    if "__init__.py" not in files:
        raise ValueError("snapshot package requires __init__.py")
    for name in files:
        parent = Path(name).parent
        while parent != Path("."):
            if (parent / "__init__.py").as_posix() not in files:
                raise ValueError("snapshot subpackage requires __init__.py")
            parent = parent.parent
    return files


def package_digest(files):
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    return sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class PackageLoader(MetaPathFinder, Loader):
    """Resolve one private namespace from verified source bytes, not disk imports."""
    def __init__(self, prefix, files):
        self.prefix = prefix
        self.modules = {}
        for path, data in files.items():
            package = path == "__init__.py" or path.endswith("/__init__.py")
            suffix = path[:-3].replace("/", ".")
            if package:
                suffix = suffix.removesuffix(".__init__") if suffix != "__init__" else ""
            name = prefix + ("." + suffix if suffix else "")
            if name in self.modules:
                raise ValueError("duplicate snapshot module")
            self.modules[name] = (compile(data, path, "exec", dont_inherit=True), package)

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            return spec_from_loader(fullname, self, is_package=self.modules[fullname][1])
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        exec(self.modules[module.__name__][0], module.__dict__)

    def close(self):
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        for name in tuple(sys.modules):
            if name == self.prefix or name.startswith(self.prefix + "."):
                sys.modules.pop(name, None)


@dataclass(frozen=True)
class PackageSnapshotFactory(SnapshotFactory):
    @property
    def implementation(self):
        return f"snapshot-package:{self.digest}:{self.entry}"

    def verified_code(self):
        files = package_files(self.path)
        if package_digest(files) != self.digest:
            raise ValueError("provider package digest mismatch")
        PackageLoader("_nanoxpu_validation", files)
        return files

    def check_boundary(self, atom):
        for name, data in package_files(self.path).items():
            check_source(atom, data, name, self.entry)

    def __call__(self, deps):
        loader = PackageLoader("_nanoxpu_provider_" + self.digest + "_" + uuid4().hex, self.verified_code())
        effects = EffectScope()
        sys.meta_path.insert(0, loader)
        effects.defer(loader.close)
        try:
            bound = getattr(import_module(loader.prefix), self.entry)(deps)
            if not isinstance(bound, Bound):
                raise TypeError("snapshot entry must return Bound")
        except BaseException:
            effects.close()
            raise
        if bound.close is not None:
            effects.defer(bound.close)
        return Bound(bound.value, effects.close, bound.start)


def check_source(atom, data, name, entry):
    """Check statically visible provider boundary violations before changing the worker."""
    tree = ast.parse(data, filename=name)
    allowed = {"nanoxpu.atoms", *(p[:-3].replace("/", ".") for p in atom.sources if p.endswith(".py"))}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry:
            args = node.args.posonlyargs + node.args.args
            if args:
                check_dependency_reads(atom, node, args[0].arg, name)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                raise ValueError(f"{name}:{node.lineno}: module state must be an immutable literal") from None
            if not isinstance(value, (str, bytes, bool, int, float, complex, type(None))):
                raise ValueError(f"{name}:{node.lineno}: module state must be an immutable scalar")
    for node in ast.walk(tree):
        modules = ()
        if isinstance(node, ast.Import):
            modules = tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            modules = (node.module or "",)
        if any((module == "nanoxpu" or module.startswith("nanoxpu.")) and module not in allowed for module in modules):
            raise ValueError(f"{name}:{node.lineno}: undeclared cross-unit import")
        if isinstance(node, ast.Global):
            raise ValueError(f"{name}:{node.lineno}: mutable global in logic provider")
        if isinstance(node, ast.ImportFrom) and node.module == "torch.cuda" and any(
                alias.name in ("CUDAGraph", "graph") for alias in node.names):
            raise ValueError(f"{name}:{node.lineno}: graph capture belongs to an artifact")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "CUDAGraph":
            raise ValueError(f"{name}:{node.lineno}: graph capture belongs to an artifact")


def check_dependency_reads(atom, function, argument, name):
    for node in ast.walk(function):
        if isinstance(node, ast.Subscript):
            owner, key = node.value, node.slice
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "get" and node.args):
            owner, key = node.func.value, node.args[0]
        else:
            continue
        if isinstance(owner, ast.Name) and owner.id == argument:
            if not isinstance(key, ast.Constant) or key.value not in atom.requires:
                raise ValueError(f"{name}:{node.lineno}: undeclared provider dependency")


def stage_package(atom, path, store, entry):
    files = package_files(path)
    for name, data in files.items():
        check_source(atom, data, name, entry)
    digest = package_digest(files)
    root = Path(store).resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = root / (digest + ".pkg")
    temporary = Path(tempfile.mkdtemp(prefix=".package-", dir=root))
    try:
        for name, data in files.items():
            file = temporary / name
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        PackageSnapshotFactory(str(temporary), digest, entry).verified_code()
        if not destination.exists():
            try:
                temporary.rename(destination)
            except FileExistsError:
                pass
        factory = PackageSnapshotFactory(str(destination), digest, entry)
        factory.verified_code()
        return Provider(replace(atom, impl=factory.implementation), factory)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def stage_provider(atom, path, store, *, entry="build"):
    """Copy approved bytes to a private content-addressed file; do not execute."""
    if atom.kind != "logic" or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry):
        raise ValueError("only trusted Python logic providers can be staged")
    if Path(path).is_dir():
        return stage_package(atom, path, store, entry)
    data = read_source(path)
    check_source(atom, data, str(path), entry)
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
    return Provider(replace(atom, impl=factory.implementation), factory)


def add_snapshots(existing, additions):
    """Append only verified, content-addressed providers; never overwrite a key."""
    result = {(p.atom.id, p.atom.impl): p for p in existing}
    for p in additions:
        if not isinstance(p.factory, SnapshotFactory) or p.atom.impl != p.factory.implementation:
            raise ValueError("expected versioned source provider")
        p.factory.verified_code()
        p.factory.check_boundary(p.atom)
        key = (p.atom.id, p.atom.impl)
        if key in result and result[key] != p:
            raise ValueError("snapshot provider identity conflict")
        result[key] = p
    return tuple(result.values())


def restore_snapshots(plan, store):
    """Reconstruct only content-addressed providers explicitly selected by a plan."""
    providers = []
    for atom in plan.atoms:
        if not atom.impl.startswith(("snapshot:", "snapshot-package:")):
            continue
        parts = atom.impl.split(":")
        if (len(parts) != 3 or not re.fullmatch(r"[a-f0-9]{64}", parts[1])
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", parts[2]) or atom.kind != "logic"):
            raise ValueError("invalid source snapshot identity")
        kind, digest, entry = parts
        cls, extension = (PackageSnapshotFactory, ".pkg") if kind == "snapshot-package" else (SnapshotFactory, ".py")
        factory = cls(str(Path(store).resolve() / (digest + extension)), digest, entry)
        factory.verified_code()
        factory.check_boundary(atom)
        providers.append(Provider(atom, factory))
    return tuple(providers)
