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


def test_contracts_cover_each_manifest_and_every_resolved_slot():
    from nanoxpu.atom_inventory import contracts
    root = Path(__file__).parents[1]
    rows = contracts()["units"]
    assert {Path(row["manifest"]).stem for row in rows.values()} == set(UNIT_NAMES)
    assert set(rows) == {f"{scope}:{a.id}" for scope, plan in scope_plans().items() for a in plan.atoms}
    for key, row in rows.items():
        atom = row["definition"]
        assert atom["sources"] and atom["tests"]
        for path in atom["sources"] + atom["tests"]:
            assert (root / path).resolve().is_relative_to(root)
            assert (root / path).exists(), (key, path)
        for contract, provider in row["providers"].items():
            owner = rows[row["scope"] + ":" + provider]
            assert contract in owner["definition"]["provides"]
            assert atom["id"] in owner["consumers"]
        impact = row["source_impact"]
        assert atom["id"] in impact["affected_atoms"]
        assert set(atom["tests"]) <= set(impact["required_tests"])
        assert impact["action"] == "cold_restart" and not impact["retained_state"]


def test_agent_can_query_one_graph_contract(capsys):
    import json
    from nanoxpu.cli import main
    main(["inspect", "contracts", "--scope", "worker/graph/tp2", "--unit", "cuda_graph"])
    report = json.loads(capsys.readouterr().out)
    assert report["scope"] == "offline-contracts"
    row, = report["units"].values()
    assert row["definition"]["owner"] == "model-runner"
    assert row["source_impact"]["invalidate_artifacts"] == ["cuda_graph"]
    with pytest.raises(SystemExit):
        main(["inspect", "contracts", "--unit", "unknown"])
