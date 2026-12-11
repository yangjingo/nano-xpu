from dataclasses import replace
import sys
import pytest
from nanoxpu.atoms import Atom, Bound, Bindings, resolve
from nanoxpu.source_snapshot import stage_provider, add_snapshots


def test_source_change_uses_new_bytes_and_rolls_back_to_old_snapshot(tmp_path):
    slot = Atom("logic", "logic", "initial", ("logic@1",))
    source = tmp_path / "provider.py"
    source.write_text("from nanoxpu.atoms import Bound\ndef build(deps): return Bound('v1')\n")
    first = stage_provider(slot, source, tmp_path / "store")
    source.write_text("from nanoxpu.atoms import Bound\ndef build(deps): return Bound('v2')\n")
    second = stage_provider(slot, source, tmp_path / "store")
    assert first.atom.impl != second.atom.impl
    base, target = resolve((first.atom,)), resolve((second.atom,))
    runtime = Bindings(base, {"logic": first.factory}).start()
    assert runtime.get("logic@1") == "v1"
    with pytest.raises(ValueError, match="verification failed"):
        runtime.apply(target, base_identity=base.identity, replacements={"logic": second.factory},
                      quiesce=lambda: True, verify=lambda _: False)
    assert runtime.get("logic@1") == "v1"
    runtime.apply(target, base_identity=base.identity, replacements={"logic": second.factory},
                  quiesce=lambda: True, verify=lambda v: v["logic@1"] == "v2")
    assert runtime.get("logic@1") == "v2"
    runtime.close()
    assert not any(name.startswith("_nanoxpu_provider_" + first.factory.digest) or
                   name.startswith("_nanoxpu_provider_" + second.factory.digest) for name in sys.modules)


def test_staging_does_not_execute_and_tampering_is_rejected(tmp_path):
    slot = Atom("logic", "logic", "initial", ("logic@1",))
    source = tmp_path / "provider.py"
    marker = tmp_path / "executed"
    source.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
                      "from nanoxpu.atoms import Bound\ndef build(deps): return Bound(1)\n")
    provider = stage_provider(slot, source, tmp_path / "store")
    assert not marker.exists()
    assert add_snapshots((), (provider,)) == (provider,)
    from pathlib import Path
    Path(provider.factory.path).write_text("raise RuntimeError('tampered')")
    with pytest.raises(ValueError, match="digest mismatch"):
        provider.factory({})
    assert not marker.exists()
    with pytest.raises(ValueError, match="only trusted Python logic"):
        stage_provider(replace(slot, kind="state", owner="worker"), source, tmp_path / "store")


@pytest.mark.parametrize("body,message", [
    ("cache = []", "immutable"),
    ("def build(services): return services.get('unknown@1')", "undeclared provider dependency"),
    ("from torch.cuda import CUDAGraph", "graph capture"),
    ("from nanoxpu.engine.scheduler import Scheduler", "cross-unit"),
    ("def build(deps): return deps['wrong@1']", "undeclared provider dependency"),
])
@pytest.mark.parametrize("package", [False, True])
def test_staging_rejects_source_boundary_violations(tmp_path, body, message, package):
    slot = Atom("logic", "logic", "initial", ("logic@1",))
    source = tmp_path / "candidate"
    if package:
        source.mkdir()
        (source / "__init__.py").write_text("from .helper import build")
        (source / "helper.py").write_text(body)
    else:
        source.write_text(body)
    with pytest.raises(ValueError, match=message):
        stage_provider(slot, source, tmp_path / "store")
    assert not (tmp_path / "store").exists()
