import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from nanoxpu import campaign
from nanoxpu.utils.hashing import sha256_file


@pytest.mark.parametrize("fault", [None, "exit", "missing", "invalid", "identity", "reference_sha256",
                                    "cases", "status", "pid", "mutated"])
def test_cold_receipt_binds_reference_and_trial(tmp_path, monkeypatch, fault):
    ref = tmp_path / "reference.json"
    ref.write_text("[]")
    fingerprint = sha256_file(ref)

    def verify(command, *, env, **kwargs):
        assert Path(env["NANO_XPU_STATE_DIR"]).is_dir()
        receipt = Path(command[-1])
        data = dict(identity=tmp_path.name, reference_sha256=fingerprint, cases=1,
                    status="cold_verified", pid=os.getpid() + 1)
        if fault == "mutated":
            ref.write_text("[1]")
        if fault in data:
            data[fault] = {"cases": True, "pid": os.getpid()}.get(fault, "wrong")
        if fault != "missing":
            receipt.write_text("{" if fault == "invalid" else json.dumps(data))
        return SimpleNamespace(returncode=int(fault == "exit"), stdout="", stderr="")

    monkeypatch.setattr(campaign.subprocess, "run", verify)
    assert campaign.cold_check(tmp_path, "model", ref, fingerprint, 1) is (fault is None)
    if fault != "missing":
        with pytest.raises(ValueError, match="already exists"):
            campaign.cold_check(tmp_path, "model", ref, fingerprint, 1)
