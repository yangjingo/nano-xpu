import json
import pytest
from nanoxpu.atom_catalog import cuda_execution_plan
from nanoxpu.atom_manifest import parse_manifest
from nanoxpu.atoms import change_plan
from nanoxpu.cli import main


def test_manifest_roundtrip_and_source_impact(tmp_path, capsys):
    plan = cuda_execution_plan(False)
    data = json.loads(json.dumps(plan.public_dict()))
    assert parse_manifest(data) == plan
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(data))
    main(["inspect", "manifest", str(path), "--base", str(path),
          "--changed-file", "nanoxpu/vendor/cuda/attention.py"])
    report = json.loads(capsys.readouterr().out)
    impact = report["change"]
    assert "cuda_gqa" in impact["affected_atoms"]
    assert impact["invalidate_artifacts"] == ["cuda_graph"]
    assert "model_weights" in impact["unchanged_state_candidates"]
    assert impact["action"] == "cold_restart"
    unknown = change_plan(plan, plan, changed_files=["nanoxpu/atoms.py"])
    assert set(unknown["affected_atoms"]) == {a.id for a in plan.atoms}


def test_manifest_rejects_unversioned_or_unresolved_contracts():
    data = json.loads(json.dumps(cuda_execution_plan().public_dict()))
    data["atoms"][0]["unknown"] = True
    with pytest.raises(ValueError):
        parse_manifest(data)
    data = json.loads(json.dumps(cuda_execution_plan().public_dict()))
    data["atoms"] = [a for a in data["atoms"] if a["id"] != "cuda_platform"]
    with pytest.raises(ValueError, match="missing contracts"):
        parse_manifest(data)
