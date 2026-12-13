"""Exercise the template with fake device responses, without contacting any runner."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml


TEMPLATE = Path(__file__).resolve().parents[1] / ".github/ci/templates/hardware-ci.yml"
WORKFLOW = yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
JOBS = WORKFLOW["jobs"]


def test_probe_is_manual_private_and_host_only():
    assert list(WORKFLOW["on"]) == ["workflow_dispatch"]
    assert WORKFLOW["on"]["workflow_dispatch"]["inputs"]["backend"]["default"] == "npu-probe"
    assert JOBS["npu"]["needs"] == "preflight"
    assert JOBS["npu"]["runs-on"] == ["self-hosted", "Linux", "ARM64", "ascend"]
    assert "'npu-probe'" in JOBS["npu"]["if"]
    assert "'npu-probe'" not in JOBS["gpu"]["if"]
    probe, compute = JOBS["npu"]["steps"]
    assert "docker" not in probe["run"]
    assert compute["if"] == "${{ inputs.backend == 'npu' || inputs.backend == 'both' }}"


def shell(script, **env):
    bash = shutil.which("bash")
    if os.name == "nt":
        bash = Path(shutil.which("git")).parent.parent / "bin/bash.exe"
    if not bash or not Path(bash).exists():
        pytest.fail("Hardware CI template tests require Bash")
    return subprocess.run([str(bash), "-e", "-c", script], env={**os.environ, **env},
                          capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize("row,status,ok", [
    ("| 0  910B3  | OK |", "0", True),
    ("| 1 Ascend 910B | OK |", "0", True),
    ("| 0 310P | OK |", "0", False),
    ("No 910B devices found", "0", False),
    ("| 0 910B | OK |", "124", False),
])
def test_probe_device_table(row, status, ok):
    stub = """
    function npu-smi { echo "$ROW"; echo private-process-name; return "$STATUS"; }
    function timeout { [[ "$*" == "--kill-after=5s 30s npu-smi info" ]] || exit 2; npu-smi info; }
    """
    result = shell(stub + JOBS["npu"]["steps"][0]["run"], ROW=row, STATUS=status)
    assert (result.returncode == 0) == ok, result.stderr
    assert "private-process-name" not in result.stdout + result.stderr


def test_probe_requires_private_main_and_success():
    preflight = JOBS["preflight"]["steps"][0]["run"]
    assert shell(preflight, PRIVATE_REPO="false", CONTROL_REF="refs/heads/main").returncode
    assert shell(preflight, PRIVATE_REPO="true", CONTROL_REF="refs/heads/pr").returncode
    gate = JOBS["hardware-gate"]["steps"][0]["run"]
    for status in ("success", "failure", "cancelled", "skipped"):
        result = shell(gate, PREFLIGHT="success", BACKEND="npu-probe", GPU_RESULT="skipped", NPU_RESULT=status)
        assert (result.returncode == 0) == (status == "success")
