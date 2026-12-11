"""Deterministic kernel provider catalog with reproducible source/artifact locks."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from threading import get_ident


@dataclass(frozen=True)
class KernelSpec:
    op: str
    backend: str
    device: str
    dtype: str
    layout: str
    capabilities: tuple[str, ...]
    version: str
    artifact_hash: str
    priority: int = 0
    license: str = "NOASSERTION"

    def __post_init__(self):
        if not all((self.op, self.backend, self.device, self.dtype, self.layout, self.version)):
            raise ValueError("kernel identity fields must be nonempty")
        if not self.capabilities or len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("kernel capabilities must be nonempty and unique")
        if len(self.artifact_hash) != 64 or any(c not in "0123456789abcdef" for c in self.artifact_hash):
            raise ValueError("kernel artifact must have a SHA-256 digest")


@dataclass(frozen=True)
class KernelRequest:
    op: str
    device: str
    dtype: str
    layout: str
    capabilities: tuple[str, ...] = ()


@dataclass(frozen=True)
class KernelLock:
    spec: KernelSpec
    identity: str


@dataclass(frozen=True)
class KernelSelection:
    spec: KernelSpec
    factory: object

    def lock(self):
        body = asdict(self.spec)
        identity = sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return KernelLock(self.spec, identity)

    def create(self):
        return self.factory()


class KernelCatalog:
    """Owner-local, explicit provider selection; never imports vendor modules by name."""
    def __init__(self):
        self.owner = get_ident()
        self.entries = {}

    def _check(self):
        if get_ident() != self.owner:
            raise RuntimeError("kernel catalog belongs to its owner thread")

    def register(self, spec, factory):
        self._check()
        if not isinstance(spec, KernelSpec) or not callable(factory):
            raise TypeError("kernel registration requires a spec and factory")
        key = (spec.op, spec.device, spec.backend, spec.version)
        if key in self.entries:
            raise ValueError("duplicate kernel provider")
        self.entries[key] = KernelSelection(spec, factory)

    def select(self, request):
        self._check()
        matches = [entry for entry in self.entries.values()
                   if entry.spec.op == request.op and entry.spec.device == request.device
                   and entry.spec.dtype in (request.dtype, "*")
                   and entry.spec.layout in (request.layout, "*")
                   and set(request.capabilities) <= set(entry.spec.capabilities)]
        if not matches:
            raise LookupError(f"no kernel satisfies {request.op}/{request.device}/{request.dtype}/{request.layout}")
        return sorted(matches, key=lambda item: (-item.spec.priority, item.spec.backend, item.spec.version))[0]

    def resolve(self, lock):
        self._check()
        selection = self.entries.get((lock.spec.op, lock.spec.device, lock.spec.backend, lock.spec.version))
        if selection is None or selection.lock() != lock:
            raise ValueError("kernel lock is not present in this catalog")
        return selection

    def snapshot(self):
        self._check()
        return tuple(sorted((entry.lock() for entry in self.entries.values()),
                            key=lambda item: item.identity))
