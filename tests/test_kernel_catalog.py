import pytest
from nanoxpu.kernel_catalog import KernelCatalog, KernelRequest, KernelSpec


def spec(backend, priority=0):
    return KernelSpec("gqa", backend, "cpu", "*", "paged",
                      ("gqa", "causal", "paged-kv"), "1", "a" * 64, priority)


def test_selection_and_lock_are_deterministic():
    catalog = KernelCatalog()
    catalog.register(spec("reference", 1), lambda: "reference")
    catalog.register(spec("optimized", 10), lambda: "optimized")
    request = KernelRequest("gqa", "cpu", "fp32", "paged", ("gqa", "causal"))
    selected = catalog.select(request)
    assert selected.create() == "optimized"
    lock = selected.lock()
    assert catalog.resolve(lock) == selected
    assert catalog.snapshot()


def test_builtin_lock_follows_helper_sources_dtype_and_installed_solution(tmp_path):
    from nanoxpu.atoms import Atom, Bound
    atom = Atom("ffn", "logic", "torch.ffn", ("ffn@1",), sources=("main.py", "helper.py"))
    for path in atom.sources:
        (tmp_path / path).write_text("v1")

    def bind(dtype="float32"):
        catalog = KernelCatalog()
        lock, factory = catalog.bind_builtin(atom, lambda d: Bound(d), device="cpu", dtype=dtype, root=tmp_path)
        assert factory("impl").value == "impl"
        return catalog, lock
    _, lock = bind()
    assert bind()[1] == lock and bind("bf16")[1] != lock
    (tmp_path / "helper.py").write_text("v2")
    second, other = bind()
    assert other.identity != lock.identity
    with pytest.raises(ValueError, match="not present"):
        second.resolve(lock)


def test_unsupported_capabilities_and_stale_locks_fail_closed():
    catalog = KernelCatalog()
    catalog.register(spec("reference"), lambda: "reference")
    with pytest.raises(LookupError):
        catalog.select(KernelRequest("gqa", "cpu", "fp32", "paged", ("fp8",)))
    lock = catalog.select(KernelRequest("gqa", "cpu", "fp32", "paged")).lock()
    catalog.register(KernelSpec("gqa", "reference", "cpu", "*", "paged",
        ("gqa", "causal", "paged-kv"), "2", "b" * 64), lambda: "new")
    assert catalog.resolve(lock).lock() == lock  # Version 1 is still installed.
    from dataclasses import replace
    with pytest.raises(ValueError, match="not present"):
        catalog.resolve(replace(lock, identity="0" * 64))
