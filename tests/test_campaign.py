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


@pytest.mark.parametrize("args", [
    ["--rounds", "1"], ["--proposer", __file__], ["--proposer", __file__, "--rounds", "17"],
    ["--proposer", __file__, "--rounds", "0"], ["--proposer", __file__, "--rounds", "2", "--provider", __file__],
    ["--proposer", __file__, "--rounds", "1", "--atom", "physical_kv"],
])
def test_proposal_budget_and_scope_checked_before_model_load(args, tmp_path):
    from nanoxpu.evolution_cli import main
    with pytest.raises(SystemExit) as error:
        main(["campaign", "model", "--reference", "ref", "--output", str(tmp_path / "run"), *args])
    assert error.value.code == 1 and not (tmp_path / "run").exists()


@pytest.mark.parametrize("fault", ["epoch", "plan", "tokens", "trial", "healthy", "uncertain"])
def test_unproven_abort_stops_feedback(fault):
    from nanoxpu.engine.rank_change import ChangeRejected, ChangeUncertain
    runtime = SimpleNamespace(epoch=0, plan=SimpleNamespace(identity="base"))

    def apply(*args, **kwargs):
        if fault == "epoch":
            runtime.epoch += 1
        if fault == "plan":
            runtime.plan.identity = "other"
        if fault == "uncertain":
            raise ChangeUncertain("lost ack")
        raise ChangeRejected("abort")

    llm = SimpleNamespace(model_runner=SimpleNamespace(platform_atoms=runtime),
                          stage_worker_source=lambda *_: object(), apply_worker_atoms=apply,
                          apply_healthy=lambda: fault != "healthy",
                          trial_record=lambda: {"identity": "other" if fault == "trial" else "original"})
    with pytest.raises(RuntimeError, match="lost ack|cannot verify restored"):
        campaign.try_edit(llm, "bad.py", [], "original", lambda: fault != "tokens")


@pytest.mark.parametrize("outcome", ["invalid", "cold_failed", "cold_verified"])
def test_feedback_budget_and_first_verified_edit(tmp_path, monkeypatch, outcome):
    ref = tmp_path / "reference.json"
    ref.write_text("[]")
    script = tmp_path / "agent.py"
    script.write_text("import json, sys\nr = json.load(sys.stdin)\nprint('# round', r['round'])")
    closed = []

    def launch():
        scheduler = SimpleNamespace(block_manager=SimpleNamespace(invalidate_idle_prefixes=lambda: None))
        return SimpleNamespace(scheduler=scheduler, model_runner=SimpleNamespace(config=SimpleNamespace(max_model_len=8)),
                               trial_record=lambda: {"identity": "original"},
                               generate=lambda *a, **kw: [{"token_ids": [7]}],
                               export_trial=lambda directory: directory.mkdir(), exit=lambda: closed.append(True))

    def edit(llm, source, cases, baseline, matches):
        assert source.read_text().strip() == f"# round {len(closed) + 1}"
        if not closed:
            return {"outcome": "invalid", "error": "bad syntax"}
        if outcome == "invalid":
            return {"outcome": "invalid"}
        return {"outcome": "applied", "identity": "candidate"}

    monkeypatch.setattr(campaign, "try_edit", edit)
    monkeypatch.setattr(campaign, "cold_check", lambda *_: outcome == "cold_verified")
    args = (launch, [{}], [[1]], [], [[7]], tmp_path, "model", sha256_file(ref), script)
    selection = tmp_path / "selection.json"
    if outcome == "cold_verified":
        result = campaign.feedback_loop(*args, 3)
        assert result == json.loads(selection.read_text())
        assert result["selected"] == "candidate" and result["tested"] == 2
    else:
        with pytest.raises(RuntimeError, match="budget exhausted"):
            campaign.feedback_loop(*args, 2)
        assert not selection.exists()
    first, second = json.loads((tmp_path / "trials.json").read_text())
    assert json.loads((tmp_path / "2/request.json").read_text())["previous"] == first
    assert second["outcome"] == outcome and len(closed) == 2
