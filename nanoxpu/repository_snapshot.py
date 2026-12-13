"""Immutable Git-tree snapshots of reviewed commits, never dirty worktrees."""
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

MAX_BYTES = 128 * 1024 * 1024
MAX_FILES = 10000


def git(root, *args):
    options = ["-c", "core.longpaths=true"] if os.name == "nt" else []
    return subprocess.check_output(["git", *options, "-C", str(root), *args], timeout=60)


def digest(data):
    return sha256(data).hexdigest()


def manifest(root):
    root = Path(root)
    files = {}
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("snapshot cannot contain symlinks")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("snapshot contains a special file")
        name = path.relative_to(root).as_posix()
        if name == ".snapshot.json":
            continue
        size = path.stat().st_size
        total += size
        if total > MAX_BYTES or len(files) >= MAX_FILES:
            raise ValueError("snapshot exceeds limits")
        files[name] = {"sha256": digest(path.read_bytes()), "size": size,
                       "executable": bool(path.stat().st_mode & 0o111) if os.name != "nt" else False}
    return files


def identity(revision, files):
    return digest(json.dumps({"revision": revision, "files": files},
                             sort_keys=True, separators=(",", ":")).encode())


def verify_snapshot(root):
    root = Path(root)
    record = json.loads((root / ".snapshot.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9a-f]{40}", record["revision"]):
        raise ValueError("invalid snapshot revision")
    actual = manifest(root)
    if actual != record["files"] or identity(record["revision"], actual) != record["identity"]:
        raise ValueError("snapshot contents differ from manifest")
    if root.name != record["identity"]:
        raise ValueError("snapshot directory identity mismatch")
    return record


def stage_repository(repository, revision, store):
    """Materialize a committed repository tree, including tests/docs/build inputs."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("an exact Git commit SHA is required")
    root = Path(repository).resolve()
    if git(root, "rev-parse", "--verify", revision + "^{commit}").decode().strip() != revision:
        raise ValueError("revision must identify an exact commit")
    entries = git(root, "ls-tree", "-r", "-z", revision).split(b"\0")
    if any(entry.startswith((b"160000 ", b"120000 ")) for entry in entries):
        raise ValueError("submodules and symlinks require separately pinned materialization")
    store = Path(store).resolve()
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".stage-", dir=store))
    try:
        # git archive omits export-ignore files. Read each exact tree blob instead.
        total = 0
        for entry in filter(None, entries):
            meta, raw_path = entry.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            name = raw_path.decode("utf-8")
            parts = PurePosixPath(name)
            if (kind != "blob" or mode not in ("100644", "100755") or parts.is_absolute()
                    or ".." in parts.parts or "\\" in name or ":" in name
                    or any(p in (".git", ".snapshot.json") for p in parts.parts)):
                raise ValueError("unsupported repository path or entry")
            size = int(git(root, "cat-file", "-s", oid))
            total += size
            if total > MAX_BYTES or len(entries) > MAX_FILES + 1:
                raise ValueError("snapshot exceeds limits")
            data = git(root, "cat-file", "blob", oid)
            if len(data) != size:
                raise ValueError("Git blob size changed")
            dest = temporary.joinpath(*parts.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            dest.chmod(0o700 if mode == "100755" else 0o600)
        files = manifest(temporary)
        key = identity(revision, files)
        record = {"revision": revision, "identity": key, "files": files}
        (temporary / ".snapshot.json").write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
        destination = store / key
        if not destination.exists():
            try:
                temporary.rename(destination)
            except FileExistsError:
                pass
        verify_snapshot(destination)
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def compare_snapshots(base, candidate):
    old, new = verify_snapshot(base), verify_snapshot(candidate)
    changed = sorted(k for k in old["files"].keys() | new["files"].keys()
                     if old["files"].get(k) != new["files"].get(k))
    return {"base": old["identity"], "target": new["identity"], "changed_files": changed}


def verify_checkout(repository, revision, expected_snapshot):
    """Verify all committed file bytes in an already prepared local checkout."""
    root = Path(repository).resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or git(root, "rev-parse", "HEAD").decode().strip() != revision:
        raise ValueError("checkout revision differs from candidate")
    if Path(git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve() != root:
        raise ValueError("candidate workdir must be the repository root")
    files = {}
    total = 0
    for entry in filter(None, git(root, "ls-tree", "-r", "-z", revision).split(b"\0")):
        meta, raw = entry.split(b"\t", 1)
        mode, kind, _ = meta.decode().split()
        name = raw.decode("utf-8")
        rel = PurePosixPath(name)
        if (kind != "blob" or mode not in ("100644", "100755") or rel.is_absolute()
                or ".." in rel.parts or "\\" in name or ":" in name):
            raise ValueError("unsupported checkout entry")
        path = root.joinpath(*rel.parts)
        if any(p.is_symlink() for p in (path, *path.parents) if p != root and p.is_relative_to(root)):
            raise ValueError("candidate checkout contains a symlink")
        if not path.is_file():
            raise ValueError("candidate checkout is missing a tracked file")
        size = path.stat().st_size
        total += size
        if total > MAX_BYTES or len(files) >= MAX_FILES:
            raise ValueError("checkout exceeds limits")
        files[name] = {"sha256": digest(path.read_bytes()), "size": size,
                       "executable": bool(path.stat().st_mode & 0o111) if os.name != "nt" else False}
    if identity(revision, files) != expected_snapshot:
        raise ValueError("checkout contents differ from verified repository snapshot")
    if git(root, "status", "--porcelain", "--untracked-files=all", "--", "nanoxpu", "pyproject.toml"):
        raise ValueError("candidate runtime checkout is dirty")
    return expected_snapshot
