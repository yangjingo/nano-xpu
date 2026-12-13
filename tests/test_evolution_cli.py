import json
from nanoxpu.cli import main
from tests.test_repository_snapshot import git, commit


def test_evolve_stage_and_plan_cli(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "test")
    (repo / "README.md").write_text("one")
    revision = commit(repo)
    main(["evolve", "stage", str(repo), revision, "--store", str(tmp_path / "store")])
    base = json.loads(capsys.readouterr().out)["snapshot_path"]
    (repo / "README.md").write_text("two")
    revision = commit(repo)
    main(["evolve", "stage", str(repo), revision, "--store", str(tmp_path / "store")])
    target = json.loads(capsys.readouterr().out)["snapshot_path"]
    main(["evolve", "plan", base, target])
    assert json.loads(capsys.readouterr().out)["changed_files"] == ["README.md"]


def test_trial_reference_requires_real_token_cases(tmp_path):
    import pytest
    from nanoxpu.trial import read_reference
    ref = tmp_path / "reference.json"
    for cases in ([], [{"input_ids": [1], "expected_ids": []}], [{"input_ids": [-1], "expected_ids": [0]}]):
        ref.write_text(json.dumps(cases))
        with pytest.raises(ValueError):
            read_reference(ref)
