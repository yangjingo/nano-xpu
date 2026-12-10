"""Trusted node-local Git bundle materialization over bounded SSH messages.

Bundles contain Git history; distribute only reviewed repository histories.
No active checkout, process, dependency installation or deployment is modified.
"""
import base64
import binascii
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Literal

from pydantic import Field, model_validator

from nanoxpu.deployment.schema import StrictModel
from nanoxpu.deployment.state import file_lock, private_dir
from nanoxpu.repository_snapshot import MAX_BYTES, verify_checkout, verify_snapshot

CHUNK = 256 * 1024


class SnapshotTransfer(StrictModel):
    action: Literal["status", "chunk", "materialize"]
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    size: int = Field(gt=0, le=MAX_BYTES)
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    snapshot: str = Field(pattern=r"^[a-f0-9]{64}$")
    offset: int = Field(default=0, ge=0, le=MAX_BYTES)
    data: str = Field(default="", max_length=4 * ((CHUNK + 2) // 3))

    @model_validator(mode="after")
    def payload(self):
        if (self.action == "chunk") != bool(self.data) or self.offset > self.size:
            raise ValueError("invalid snapshot chunk payload")
        return self


def git(*args):
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.check_output(["git", "-c", "core.hooksPath=" + os.devnull,
                                    "-c", "protocol.file.allow=always", *map(str, args)],
                                   env=env, stderr=subprocess.PIPE, timeout=120)


def file_digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            result.update(chunk)
    return result.hexdigest()


def create_bundle(repository, revision, output):
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("exact Git commit required")
    with tempfile.TemporaryDirectory(prefix="nano-bundle-") as directory:
        bare = Path(directory) / "repo.git"
        git("init", "--bare", bare)
        git("-C", bare, "fetch", "--no-tags", Path(repository).resolve().as_uri(), revision)
        git("-C", bare, "update-ref", "refs/heads/candidate", revision)
        git("-C", bare, "bundle", "create", Path(output).resolve(), "refs/heads/candidate")
    size = Path(output).stat().st_size
    if not 0 < size <= MAX_BYTES:
        raise ValueError("Git bundle exceeds transfer limit")


def snapshot_rpc(request, state):
    spec = request.snapshot_transfer
    if spec is None:
        raise ValueError("snapshot transfer required")
    root = private_dir(Path(state) / "repository-bundles")
    bundle = root / (spec.digest + ".bundle")
    partial = root / (spec.digest + ".part")
    with file_lock(root / (spec.digest + ".lock")):
        if bundle.exists():
            if bundle.stat().st_size != spec.size or file_digest(bundle) != spec.digest:
                raise ValueError("stored bundle digest mismatch")
            offset = spec.size
        else:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > spec.size:
                raise ValueError("partial bundle exceeds declared size")
        if spec.action == "status":
            return {"offset": offset}
        if spec.action == "chunk":
            try:
                data = base64.b64decode(spec.data, validate=True)
            except binascii.Error as exc:
                raise ValueError("invalid base64 chunk") from exc
            end = spec.offset + len(data)
            if not 0 < len(data) <= CHUNK or end > spec.size or spec.offset > offset:
                raise ValueError("invalid chunk boundary")
            if spec.offset < offset:
                # A lost response may replay an already committed chunk.
                with (bundle if bundle.exists() else partial).open("rb") as stream:
                    stream.seek(spec.offset)
                    if end > offset or stream.read(len(data)) != data:
                        raise ValueError("chunk retry does not match stored bytes")
                return {"offset": offset}
            if bundle.exists():
                raise ValueError("bundle already complete")
            with partial.open("ab") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            return {"offset": end}
        if offset != spec.size:
            raise ValueError("bundle is incomplete")
        if not bundle.exists():
            if file_digest(partial) != spec.digest:
                raise ValueError("uploaded bundle digest mismatch")
            os.replace(partial, bundle)
        checkouts = private_dir(Path(state) / "repository-checkouts")
        destination = checkouts / spec.snapshot
        if not destination.exists():
            temporary = Path(tempfile.mkdtemp(prefix=".checkout-", dir=checkouts))
            try:
                work = temporary / "repo"
                git("clone", "--no-checkout", bundle, work)
                git("-C", work, "checkout", "--detach", spec.revision)
                verify_checkout(work, spec.revision, spec.snapshot)
                try:
                    work.rename(destination)
                except FileExistsError:
                    pass
            finally:
                shutil.rmtree(temporary)
        verify_checkout(destination, spec.revision, spec.snapshot)
        return {"offset": offset, "snapshot": spec.snapshot, "revision": spec.revision,
                "checkout": str(destination.resolve())}


def distribute(repository, snapshot, plan, executor):
    record = verify_snapshot(snapshot)
    with tempfile.TemporaryDirectory(prefix="nano-distribute-") as directory:
        bundle = Path(directory) / "candidate.bundle"
        create_bundle(repository, record["revision"], bundle)
        fields = {"digest": file_digest(bundle), "size": bundle.stat().st_size,
                  "revision": record["revision"], "snapshot": record["identity"]}
        results = {}
        for ip in sorted({spec.ip for spec in [*plan.workers, plan.router]}):
            def rpc(action, **data):
                return executor.request(ip, {"action": "snapshot", "name": plan.name,
                    "role_id": "snapshot", "snapshot_transfer": {**fields, "action": action, **data}}, timeout=180)
            offset = rpc("status")["offset"]
            if type(offset) is not int or not 0 <= offset <= fields["size"]:
                raise RuntimeError("invalid node upload offset")
            with bundle.open("rb") as stream:
                while offset < fields["size"]:
                    stream.seek(offset)
                    data = stream.read(CHUNK)
                    expected = offset + len(data)
                    response = rpc("chunk", offset=offset, data=base64.b64encode(data).decode())
                    if response["offset"] != expected:
                        raise RuntimeError("node did not acknowledge exact chunk")
                    offset = expected
            result = rpc("materialize")
            if result.get("snapshot") != record["identity"] or result.get("revision") != record["revision"]:
                raise RuntimeError("node did not materialize requested snapshot")
            results[ip] = result
        return {"snapshot": record["identity"], "revision": record["revision"], "nodes": results}
