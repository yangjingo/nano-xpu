import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from nanoxpu.repository_candidate import verify_candidate, read_receipt
from nanoxpu.repository_snapshot import stage_repository
from tests.test_repository_snapshot import git, commit


def snapshot(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "test")
    (repo / "sample.py").write_text("x = 1")
    return stage_repository(repo, commit(repo), tmp_path / "snapshots")


def test_candidate_gate_runs_in_disposable_copy_and_binds_receipt(tmp_path, monkeypatch):
    source = snapshot(tmp_path)
    seen = []
    def run(args, **kwargs):
        work = Path(kwargs["cwd"])
        assert work != source
        assert kwargs["env"]["PYTHONPATH"] == str(work)
        assert kwargs["env"]["NANO_XPU_STATE_DIR"] != str(source)
        assert (work / "sample.py").read_text() == "x = 1"
        seen.append(args)
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    receipt = tmp_path / "verified.json"
    result = verify_candidate(source, receipt)
    assert len(seen) == 6 and read_receipt(source, receipt) == result
    assert result["status"] == "cpu_verified"
    result["revision"] = "0" * 40
    receipt.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="receipt mismatch"):
        read_receipt(source, receipt)


def test_failed_candidate_does_not_leave_usable_receipt(tmp_path, monkeypatch):
    source = snapshot(tmp_path)
    receipt = tmp_path / "verified.json"
    receipt.write_text("old receipt")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="bad", stderr=""))
    with pytest.raises(RuntimeError, match="candidate source failed"):
        verify_candidate(source, receipt)
    assert not receipt.exists()
