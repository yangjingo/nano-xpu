import subprocess

import pytest

from nanoxpu.repository_snapshot import stage_repository, verify_snapshot, compare_snapshots


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def commit(root):
    git(root, "add", ".")
    git(root, "commit", "-m", "snapshot")
    return git(root, "rev-parse", "HEAD")


def test_snapshot_uses_committed_bytes_and_detects_changes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "test")
    (repo / "a.py").write_text("value = 1\n")
    (repo / ".gitattributes").write_text("a.py export-ignore\n")
    first = commit(repo)
    (repo / "a.py").write_text("value = 2\n")
    second = commit(repo)
    (repo / "a.py").write_text("dirty = True\n")
    store = tmp_path / "store"
    base = stage_repository(repo, first, store)
    candidate = stage_repository(repo, second, store)
    assert (base / "a.py").read_text() == "value = 1\n"
    assert (candidate / "a.py").read_text() == "value = 2\n"
    assert compare_snapshots(base, candidate)["changed_files"] == ["a.py"]
    assert stage_repository(repo, first, store) == base
    (candidate / "a.py").write_text("tampered")
    with pytest.raises(ValueError, match="contents differ"):
        verify_snapshot(candidate)
    with pytest.raises(ValueError, match="exact Git commit"):
        stage_repository(repo, "HEAD", store)


def test_full_checkout_attestation_rejects_nonruntime_file_changes(tmp_path):
    from nanoxpu.repository_snapshot import verify_checkout
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "test")
    (repo / "README.md").write_text("original")
    revision = commit(repo)
    snapshot = stage_repository(repo, revision, tmp_path / "store")
    assert verify_checkout(repo, revision, snapshot.name) == snapshot.name
    (repo / "README.md").write_text("changed")
    with pytest.raises(ValueError, match="contents differ"):
        verify_checkout(repo, revision, snapshot.name)
