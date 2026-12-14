from dataclasses import replace

import pytest

from nanoxpu.deployment.controller import Controller, DeploymentError
from nanoxpu.deployment.evolution import RepositoryEvolution
from tests.deployment.test_controller import setup_controller


def setup(tmp_path, monkeypatch):
    base, fixture = setup_controller(tmp_path)
    base.up()
    runtime = base.plan.profile.runtime.model_copy(update={"expected_nano_xpu_revision": "b" * 40})
    profile = base.plan.profile.model_copy(update={"runtime": runtime})
    candidate = Controller(replace(base.plan, config_hash="c" * 64, profile=profile),
                           root=tmp_path, executor=fixture, http=base.http)
    original = fixture.request
    def rpc(ip, payload, timeout):
        result = original(ip, payload, timeout)
        if payload.get("expected_snapshot"):
            result["snapshot"] = payload["expected_snapshot"]
        return result
    fixture.request = rpc
    monkeypatch.setattr("nanoxpu.deployment.evolution.read_receipt",
                        lambda *_: {"revision": "b" * 40, "snapshot": "d" * 64, "baseline_revision": "a" * 40})
    return base, candidate, fixture


def test_repository_evolution_verifies_before_router_and_commits(tmp_path, monkeypatch):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    evolution = RepositoryEvolution(base)
    def verify(controller, infos):
        assert controller is candidate and len(infos) == len(candidate.plan.workers)
        assert fixture.records["router"]["phase"] == "STOPPED"
        assert evolution.read()["decision"] is None
        return True
    try:
        report = evolution.rollout(candidate, None, None, verify=verify, verify_base=lambda *_: True)
        assert report["ready"] and report["decision"] == "commit"
        assert evolution.read()["phase"] == "resumed"
        assert candidate.ledger.read()["plan"]["config_hash"] == "c" * 64
        candidate.down()
    finally:
        candidate.close()
        base.close()


def test_rejected_candidate_restores_old_configuration(tmp_path, monkeypatch):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    evolution = RepositoryEvolution(base)
    try:
        with pytest.raises(DeploymentError, match="candidate verification"):
            evolution.rollout(candidate, None, None, verify=lambda *_: False, verify_base=lambda *_: True)
        assert evolution.read()["decision"] == "abort"
        assert evolution.read()["phase"] == "resumed"
        assert base.status()["ready"]
        assert base.ledger.read()["plan"]["config_hash"] == base.plan.config_hash
        base.down()
    finally:
        candidate.close()
        base.close()


def test_failed_cleanup_blocks_normal_start_and_recovery(tmp_path, monkeypatch):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    evolution = RepositoryEvolution(base)
    fixture.unreachable = base.plan.workers[0].id
    try:
        # The health check itself refuses an unreachable base.
        with pytest.raises(DeploymentError, match="healthy"):
            evolution.rollout(candidate, None, None, verify=lambda *_: True, verify_base=lambda *_: True)
        fixture.unreachable = None
        def fail_stop(controller):
            raise DeploymentError("cleanup not proven")
        monkeypatch.setattr(evolution, "_stop", fail_stop)
        with pytest.raises(DeploymentError, match="cleanup"):
            evolution.rollout(candidate, None, None, verify=lambda *_: True, verify_base=lambda *_: True)
        assert evolution.read()["phase"] == "pending"
        with pytest.raises(DeploymentError, match="explicit recovery"):
            base.up()
    finally:
        candidate.close()
        base.close()


def test_commit_decision_survives_router_failure_and_recovery(tmp_path, monkeypatch):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    evolution = RepositoryEvolution(base)
    def verify(controller, infos):
        fixture.fail_start = "router"
        return True
    try:
        with pytest.raises(DeploymentError, match="committed candidate"):
            evolution.rollout(candidate, None, None, verify=verify, verify_base=lambda *_: True)
        assert evolution.read()["decision"] == "commit"
        assert evolution.read()["phase"] == "decided"
        with pytest.raises(DeploymentError, match="explicit recovery"):
            candidate.up()
        fixture.fail_start = None
        result = evolution.recover(controller_factory=lambda record: Controller.from_record(
            record, root=tmp_path, executor=fixture, http=base.http), verify=lambda *_: True)
        assert result["ready"] and evolution.read()["phase"] == "resumed"
        assert candidate.ledger.read()["plan"]["config_hash"] == "c" * 64
        candidate.down()
    finally:
        candidate.close()
        base.close()


def test_source_attestation_failure_does_not_stop_serving_baseline(tmp_path, monkeypatch):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    evolution = RepositoryEvolution(base)
    fixture.fail_preflight = base.plan.workers[0].id
    try:
        with pytest.raises(RuntimeError, match="preflight"):
            evolution.rollout(candidate, None, None, verify=lambda *_: True, verify_base=lambda *_: True)
        assert evolution.read() is None
        assert base.status()["ready"]
        assert not any(call["action"] == "stop" for call in fixture.calls)
    finally:
        fixture.fail_preflight = None
        base.down()
        candidate.close()
        base.close()


@pytest.mark.parametrize("fault", ["timeout", "generation", "transaction", "outcome", "instance"])
def test_missing_drain_proof_freezes_rollout_before_any_stop(tmp_path, monkeypatch, fault):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    evolution = RepositoryEvolution(base)
    rpc = fixture.request
    def inject(ip, payload, timeout):
        result = rpc(ip, payload, timeout)
        if payload["action"] == "drain" and payload["role_id"] == base.plan.workers[-1].id:
            if fault == "timeout":
                raise TimeoutError("lost receipt")
            result[fault] = "unconfirmed"
        return result
    fixture.request = inject
    try:
        with pytest.raises((TimeoutError, RuntimeError), match="receipt|drain proof"):
            evolution.rollout(candidate, None, None, verify=lambda *_: True, verify_base=lambda *_: True)
        record = evolution.read()
        assert record["decision"] is None and record["drained"] is False
        assert len(record["drain_outcomes"]) == len(base.plan.workers) - 1
        assert not any(call["action"] == "stop" for call in fixture.calls)
        assert all(entry["phase"] == "RUNNING" for entry in fixture.records.values())
        fixture.request = rpc
        ledger = base.ledger.read()
        original = ledger["roles"][0]["generation"]
        ledger["roles"][0]["generation"] = "replacement"
        base.ledger.write(ledger)
        with pytest.raises(DeploymentError, match="recorded baseline"):
            evolution.recover(controller_factory=lambda _: pytest.fail("must not stop"), verify=lambda *_: True)
        ledger["roles"][0]["generation"] = original
        base.ledger.write(ledger)
        restored = evolution.recover(controller_factory=lambda data: Controller.from_record(
            data, root=tmp_path, executor=fixture, http=base.http), verify=lambda *_: True)
        assert restored["ready"] and evolution.read()["decision"] == "abort"
        assert evolution.read()["drained"] is True
        assert {c["transaction"] for c in fixture.calls if c["action"] == "drain"} == {record["transaction_id"]}
        base.down()
    finally:
        candidate.close()
        base.close()


def test_legacy_worker_refused_before_starting_drain(tmp_path, monkeypatch):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    try:
        ledger = base.ledger.read()
        ledger["roles"][0]["metadata"].pop("drain_contract")
        base.ledger.write(ledger)
        evolution = RepositoryEvolution(base)
        with pytest.raises(DeploymentError, match="drain contract"):
            evolution.rollout(candidate, None, None, verify=lambda *_: True, verify_base=lambda *_: True)
        assert evolution.read() is None and base.status()["ready"]
        assert not any(call["action"] in ("drain", "stop") for call in fixture.calls)
    finally:
        base.down()
        candidate.close()
        base.close()


@pytest.mark.parametrize("invalid", [
    "missing", "owner", "generation", "transaction", "admitted", "duplicate", "current_owner",
    "current_generation", "router_owner", "spec", "profile", "drained", "decision",
])
def test_replay_requires_all_durable_drain_witnesses_before_any_stop(tmp_path, monkeypatch, invalid):
    base, candidate, fixture = setup(tmp_path, monkeypatch)
    evolution = RepositoryEvolution(base)
    def interrupt(_):
        raise DeploymentError("lost before stop")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(evolution, "_stop", interrupt)
            with pytest.raises(DeploymentError, match="lost before stop"):
                evolution.rollout(candidate, None, None, verify=lambda *_: True, verify_base=lambda *_: True)
        record, ledger = evolution.read(), base.ledger.read()
        assert record["drained"] is True
        first, *others = record["drain_outcomes"]
        proof = record["drain_outcomes"][first]
        if invalid == "missing":
            del record["drain_outcomes"][first]
        elif invalid == "duplicate":
            record["drain_outcomes"][others[0]]["drain_id"] = proof["drain_id"]
        elif invalid in ("owner", "generation", "transaction", "admitted"):
            proof[invalid] = "mismatch"
        elif invalid.startswith("current_"):
            ledger["roles"][0][invalid[8:]] = "mismatch"
        elif invalid == "router_owner":
            ledger["roles"][-1]["owner"] = "replacement"
        elif invalid == "spec":
            ledger["roles"][0]["spec"]["ip"] = "192.0.2.1"
        elif invalid == "profile":
            ledger["profile"]["served_model_name"] = "changed"
        elif invalid == "drained":
            record["drained"] = 1
        else:
            record["decision"] = "unexpected"
        evolution.write(record)
        base.ledger.write(ledger)
        with pytest.raises((DeploymentError, RuntimeError), match="drain proof|recovery|recorded"):
            evolution.recover(controller_factory=lambda _: pytest.fail("must not stop"), verify=lambda *_: True)
        assert not any(c["action"] == "stop" for c in fixture.calls)
        assert evolution.read() == record
    finally:
        candidate.close()
        base.close()
