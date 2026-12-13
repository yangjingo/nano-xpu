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
    monkeypatch.setattr("nanoxpu.repository_candidate.environment_identity", lambda: "test-env")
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


def test_real_subprocess_candidate_gate_and_baseline_regression(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "test")
    files = {
        "nanoxpu/__init__.py": "VALUE = 1\n",
        "nanoxpu/__main__.py": "print('inventory ok')\n",
        "tests/test_value.py": "from nanoxpu import VALUE\ndef test_value(): assert VALUE == 1\n",
        ".github/ci/code_budget.py": "print('budget ok')\n",
        ".github/ci/check_junit.py": "import sys\nfrom xml.etree import ElementTree as ET\nr=ET.parse(sys.argv[1]); assert list(r.iter('testcase')) and not list(r.iter('failure'))\n",
    }
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    base = stage_repository(repo, commit(repo), tmp_path / "store")
    (repo / "nanoxpu/__init__.py").write_text("VALUE = 2\n")
    (repo / "tests/test_value.py").write_text("from nanoxpu import VALUE\ndef test_value(): assert VALUE == 2\n")
    candidate = stage_repository(repo, commit(repo), tmp_path / "store")
    receipt = tmp_path / "receipt.json"
    # Candidate's own changed test passes, but trusted baseline must reject it.
    with pytest.raises(RuntimeError, match="candidate baseline_cpu failed"):
        verify_candidate(candidate, receipt, baseline=base, timeout=60)
    assert not receipt.exists()
    result = verify_candidate(base, receipt, baseline=base, timeout=60)
    assert result["baseline"] == result["snapshot"]
    assert len(result["checks"]) == 9
    assert read_receipt(base, receipt) == result
