from nanoxpu.repository_impact import import_graph, repository_impact
from nanoxpu.repository_snapshot import stage_repository
from nanoxpu.atoms import Atom, resolve
from tests.test_repository_snapshot import git, commit


def test_shared_import_change_propagates_across_scopes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "test")
    pkg = repo / "nanoxpu"
    pkg.mkdir()
    (pkg / "shared.py").write_text("VALUE = 1\n")
    (pkg / "a.py").write_text("from .shared import VALUE\n")
    (pkg / "b.py").write_text("from nanoxpu.a import VALUE\n")
    first = commit(repo)
    (pkg / "shared.py").write_text("VALUE = 2\n")
    second = commit(repo)
    store = tmp_path / "store"
    base, target = [stage_repository(repo, sha, store) for sha in (first, second)]
    plan_a = resolve((Atom("a", "logic", "a", ("a@1",), sources=("nanoxpu/a.py", "nanoxpu/shared.py")),))
    plan_b = resolve((Atom("b", "logic", "b", ("b@1",), sources=("nanoxpu/b.py",)),))
    report = repository_impact(base, target, {"a": plan_a, "b": plan_b})
    assert report["impacted_sources"] == ["nanoxpu/a.py", "nanoxpu/b.py", "nanoxpu/shared.py"]
    assert report["scopes"]["a"]["affected_atoms"] == ["a"]
    assert report["scopes"]["b"]["affected_atoms"] == ["b"]
    assert report["action"] == "restart_repository"
    assert import_graph(target)[0]["nanoxpu/shared.py"] == {"nanoxpu/a.py"}


def test_native_and_unknown_runtime_sources_force_full_impact(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "test")
    (repo / "nanoxpu").mkdir()
    (repo / "nanoxpu" / "unknown.py").write_text("x = 1")
    first = commit(repo)
    (repo / "nanoxpu" / "unknown.py").write_text("x = 2")
    (repo / "kernel.cu").write_text("// new")
    second = commit(repo)
    base, target = [stage_repository(repo, sha, tmp_path / "store") for sha in (first, second)]
    plan = resolve((Atom("a", "logic", "a", ("a@1",)),))
    result = repository_impact(base, target, {"scope": plan})
    assert result["unknown_sources"] == ["nanoxpu/unknown.py"]
    assert result["build_inputs"] == ["kernel.cu"]
    assert result["scopes"]["scope"]["affected_atoms"] == ["a"]
