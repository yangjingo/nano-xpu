from pathlib import Path
import sys
import pytest
from nanoxpu.atoms import Atom, Bound, Bindings, resolve
from nanoxpu.source_snapshot import stage_provider, restore_snapshots


def test_package_reloads_shared_helper_and_restores_old_version(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    (root / "__init__.py").write_text(
        "from nanoxpu.atoms import Bound\ndef build(deps):\n"
        "    def step():\n        from .helper import value\n        return value\n"
        "    return Bound(step)\n")
    (root / "helper.py").write_text("value = 1\n")
    atom = Atom("op", "logic", "initial", ("op@1",))
    store = tmp_path / "store"
    old = stage_provider(atom, root, store)
    (root / "helper.py").write_text("value = 2\n")
    new = stage_provider(atom, root, store)
    assert old.atom.impl != new.atom.impl
    base, target = resolve((old.atom,)), resolve((new.atom,))
    runtime = Bindings(base, {"op": old.factory}).start()
    assert runtime.reference("op@1")() == 1
    args = dict(base_identity=base.identity, replacements={"op": new.factory}, quiesce=lambda: True)
    with pytest.raises(ValueError, match="verification failed"):
        runtime.apply(target, **args, verify=lambda _: False)
    assert runtime.reference("op@1")() == 1
    runtime.apply(target, **args, verify=lambda v: v["op@1"]() == 2)
    assert runtime.reference("op@1")() == 2
    runtime.close()
    assert not any(name.startswith("_nanoxpu_provider_" + new.factory.digest) for name in sys.modules)
    restored, = restore_snapshots(target, store)
    bound = restored.factory({})
    assert isinstance(bound, Bound) and bound.value() == 2
    bound.close()
    (Path(new.factory.path) / "helper.py").write_text("value = 3")
    with pytest.raises(ValueError, match="package digest mismatch"):
        restored.factory({})


def test_package_rejects_native_inputs(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    (root / "__init__.py").write_text("pass")
    (root / "kernel.so").write_bytes(b"fake")
    atom = Atom("op", "logic", "initial", ("op@1",))
    with pytest.raises(ValueError, match="unsupported path"):
        stage_provider(atom, root, tmp_path / "store")
