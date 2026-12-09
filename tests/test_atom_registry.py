from dataclasses import replace
import pytest

from nanoxpu.atoms import Atom, Bound, resolve
from nanoxpu.atom_registry import Provider, bind_registered
from nanoxpu.atom_manifest import parse_manifest


def test_registered_manifest_selects_real_factory_and_preserves_slot():
    base = Atom("op", "logic", "test.base", ("op@1",))
    alternative = replace(base, impl="test.alt")
    default = resolve((base,))
    target = parse_manifest(resolve((alternative,)).public_dict())
    runtime = bind_registered(default, {"op": lambda _: Bound("base")}, selected=target,
                              alternatives=(Provider(alternative, lambda _: Bound("alternate")),)).start()
    assert runtime.get("op@1") == "alternate"
    runtime.close()


def test_manifest_rejects_untrusted_implementation_and_forged_contract():
    base = Atom("op", "logic", "test.base", ("op@1",))
    default = resolve((base,))
    factories = {"op": lambda _: Bound("base")}
    with pytest.raises(ValueError, match="untrusted"):
        bind_registered(default, factories, selected=resolve((replace(base, impl="arbitrary.import"),)))
    with pytest.raises(ValueError, match="scope contract"):
        bind_registered(default, factories, selected=resolve((replace(base, provides=("other@1",)),)))
    with pytest.raises(ValueError, match="unavailable capabilities"):
        bind_registered(default, factories, selected=resolve((base,), ("cuda",)))
