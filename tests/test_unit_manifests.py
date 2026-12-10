from pathlib import Path
import pytest
from nanoxpu.atom_catalog import UNIT_NAMES, scheduler_plan, cuda_execution_plan
from nanoxpu.atom_manifest import read_unit
from nanoxpu.atoms import Atom
from nanoxpu.atom_inventory import scope_plans


def test_every_builtin_scope_uses_an_independent_unit_manifest():
    root = Path(__file__).parents[1] / "nanoxpu" / "units"
    assert {p.stem for p in root.glob("*.py")} == set(UNIT_NAMES)
    declared = [read_unit(name) for name in UNIT_NAMES]
    for scope, plan in scope_plans().items():
        for atom in plan.atoms:
            assert any(a.id == atom.id and a.kind == atom.kind and a.provides == atom.provides
                       and a.requires == atom.requires for a in declared), (scope, atom.id)
    assert scheduler_plan().atoms
    assert read_unit("step_graph") in cuda_execution_plan(False).atoms


def test_manifest_preserves_original_prefill_contract_and_rejects_path_traversal():
    assert read_unit("prefill") == Atom("prefill", "logic", "nanoxpu.engine.policy.FCFSPrefill",
        ("sched.prefill@1",), tests=("tests/engine",), sources=("nanoxpu/engine/policy.py",))
    with pytest.raises(ValueError, match="invalid unit"):
        read_unit("../atoms")
