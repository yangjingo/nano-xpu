from pathlib import Path
from types import SimpleNamespace
import pytest
from nanoxpu.deployment.helper import HelperRequest, dispatch
from nanoxpu.deployment.node_snapshot import distribute
from nanoxpu.repository_snapshot import stage_repository, verify_checkout
from tests.test_repository_snapshot import git, commit


def test_distribute_materializes_two_nodes_and_reuses_verified_bundle(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    git(source, "init")
    git(source, "config", "user.email", "test@example.invalid")
    git(source, "config", "user.name", "test")
    (source / "sample.py").write_text("value = 1\n")
    revision = commit(source)
    snap = stage_repository(source, revision, tmp_path / "snapshots")
    plan = SimpleNamespace(name="test", workers=[SimpleNamespace(ip="127.0.0.1")],
                           router=SimpleNamespace(ip="127.0.0.2"))
    calls = []
    class Executor:
        def request(self, ip, payload, timeout):
            calls.append((ip, payload["snapshot_transfer"]["action"]))
            return dispatch(HelperRequest.model_validate(payload), tmp_path / ip)
    executor = Executor()
    result = distribute(source, snap, plan, executor)
    for ip, node in result["nodes"].items():
        path = Path(node["checkout"])
        assert verify_checkout(path, revision, snap.name) == snap.name
        assert path.is_relative_to(tmp_path / ip)
    # Reuse the same verified bytes on the nodes without a new chunk transfer.
    calls.clear()
    second = distribute(source, snap, plan, executor)
    assert second == result
    assert not any(action == "chunk" for _, action in calls)


def test_snapshot_helper_rejects_chunk_with_wrong_digest(tmp_path):
    import base64
    fields = {"digest": "a" * 64, "size": 3, "revision": "b" * 40, "snapshot": "c" * 64}
    def rpc(action, **data):
        return dispatch(HelperRequest.model_validate({"action": "snapshot", "name": "test",
            "role_id": "snapshot", "snapshot_transfer": {**fields, "action": action, **data}}), tmp_path)
    assert rpc("chunk", offset=0, data=base64.b64encode(b"abc").decode())["offset"] == 3
    assert rpc("chunk", offset=0, data=base64.b64encode(b"abc").decode())["offset"] == 3
    with pytest.raises(ValueError, match="retry"):
        rpc("chunk", offset=0, data=base64.b64encode(b"def").decode())
    with pytest.raises(ValueError, match="digest mismatch"):
        rpc("materialize")
    assert not (tmp_path / "repository-checkouts").exists()


def test_snapshot_git_reads_objects_beyond_windows_path_limit(tmp_path):
    from nanoxpu.repository_snapshot import git as read_git
    from nanoxpu.deployment.node_snapshot import git as node_git
    # The worktree fits MAX_PATH but .git/objects/xx/<hash> crosses it.
    root = tmp_path / ("a" * max(1, 215 - len(str(tmp_path))))
    root.mkdir(parents=True)
    node_git("init", root)
    (root / "fixture.py").write_bytes(b"checked = True\n")
    node_git("-C", root, "add", "fixture.py")
    node_git("-C", root, "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
             "commit", "-qm", "fixture")
    assert b"fixture.py" in read_git(root, "ls-tree", "-r", "HEAD")
