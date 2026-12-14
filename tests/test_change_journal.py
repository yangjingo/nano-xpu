import pytest
from nanoxpu.change_journal import ChangeJournal


def test_restart_requires_new_generation_at_step_zero_and_preserves_old_fence(tmp_path, monkeypatch):
    from nanoxpu.change_journal import process_stamp
    monkeypatch.setattr("nanoxpu.change_journal.require_stopped", lambda _: None)
    journal = ChangeJournal(tmp_path / "steps.json")
    journal.begin("tx", "old", "new", generation="g1", step_epoch=7, processes=[process_stamp()],
                  base_epoch=3, target_epoch=4)
    journal.decide("tx", "commit")
    assert journal.query_decision("tx")["step_epoch"] == 7
    with pytest.raises(RuntimeError, match="rank proofs"):
        journal.recover(identity="new", generation="g2", stopped=lambda: True, verified=lambda: True, epoch=4)
    journal.prepare_restart(identity="new", generation="g2", stopped=lambda: True)
    report = dict(rank=0, ready=True, generation="g2", process=process_stamp(), plan_identity="new", epoch=4)
    def accept(reports):
        journal.accept_restart(identity="new", generation="g2", verified=lambda: True, epoch=4, reports=reports)
    for invalid in (None, [], [report], [dict(report, completed_steps=False)], [dict(report, completed_steps=7)]):
        with pytest.raises(RuntimeError, match="rank proof"):
            accept(invalid)
        assert journal.read()["phase"] == "recovering"
    accept([dict(report, completed_steps=0)])
    assert journal.read()["prior_safe_point"] == {"generation": "g1", "step_epoch": 7}
    assert journal.read()["step_epoch"] == 0
    journal.begin("next", "new", "next", generation="g2", base_epoch=4, target_epoch=5, step_epoch=2)
    journal.decide("next", "abort")
    journal.resumed("next", "new", epoch=4)
    for invalid in (None, 1, True):
        with pytest.raises(ValueError, match="step epoch"):
            journal.begin("back", "new", "next", generation="g2", base_epoch=4, target_epoch=5, step_epoch=invalid)


def _lost_coordinator(path, decision):
    from nanoxpu.change_journal import process_stamp
    journal = ChangeJournal(path)
    journal.begin("tx", "old", "new", generation="lost", base_epoch=7,
                  target_epoch=8, processes=[process_stamp()])
    if decision:
        journal.decide("tx", decision)
    # Exit without a Resume ACK.


@pytest.mark.parametrize("decision", [None, "abort", "commit"])
def test_fresh_coordinator_requires_generation_epoch_and_rank_witness(tmp_path, decision):
    import multiprocessing
    from nanoxpu.change_journal import process_stamp
    journal = ChangeJournal(tmp_path / "lost.json")
    process = multiprocessing.get_context("spawn").Process(
        target=_lost_coordinator, args=(journal.path, decision))
    process.start()
    process.join(10)
    assert process.exitcode == 0
    identity, epoch = ("new", 8) if decision == "commit" else ("old", 7)
    before = journal.read()
    with pytest.raises(RuntimeError, match="transaction changed"):
        journal.prepare_restart(identity=identity, generation="fresh", stopped=lambda: True,
                                expected={**before, "txid": "other"})
    journal.prepare_restart(identity=identity, generation="fresh", stopped=lambda: True, expected=before)
    report = dict(rank=0, generation="fresh", plan_identity=identity, ready=True,
                  epoch=epoch, process=process_stamp(), change_failed=False)
    def resume(reports):
        journal.accept_restart(identity=identity, generation="fresh", verified=lambda: True,
                               epoch=epoch, reports=reports)
    for invalid in [[], [report, report], *[[dict(report, **bad)] for bad in (
            {"generation": "lost"}, {"epoch": True}, {"rank": False}, {"ready": 1},
            {"change_failed": True}, {"process": before["processes"][0]}, {"plan_identity": "wrong"})]]:
        with pytest.raises(RuntimeError, match="rank proof"):
            resume(invalid)
        assert journal.read()["phase"] == "recovering"
    resume([report])
    assert journal.read()["decision"] == (decision or "abort")
    assert journal.read()["phase"] == "resumed"
    assert journal.read()["processes"] == [process_stamp()]


def test_query_decision_exposes_durable_epoch_and_rejects_wrong_transaction(tmp_path):
    journal = ChangeJournal(tmp_path / "change.json")
    assert journal.query_decision("missing")["decision"] == "unknown"
    journal.begin("tx", "old", "new", generation="g1", base_epoch=4, target_epoch=5)
    pending = journal.query_decision("tx")
    assert pending["decision"] == "pending"
    assert pending["phase"] == "pending"
    assert pending["base_epoch"] == 4 and pending["target_epoch"] == 5
    assert journal.query_decision("other")["decision"] == "unknown"
    with pytest.raises(ValueError, match="advance exactly once"):
        journal.begin("bad", "old", "newer", base_epoch=4, target_epoch=6)

    journal.decide("tx", "commit")
    reopened = ChangeJournal(journal.path)
    decided = reopened.query_decision("tx")
    assert decided["decision"] == "commit"
    assert decided["identity"] == "new"
    with pytest.raises(RuntimeError, match="resume epoch"):
        reopened.resumed("tx", "new", epoch=4)
    with pytest.raises(RuntimeError, match="resume epoch"):
        reopened.resumed("tx", "new")
    reopened.resumed("tx", "new", epoch=5)
    assert reopened.query_decision("tx")["phase"] == "resumed"
    with pytest.raises(ValueError, match="base epoch"):
        reopened.begin("stale", "new", "next", generation="g1", base_epoch=4, target_epoch=5)
    reopened.begin("next", "new", "next", generation="g1", base_epoch=5, target_epoch=6)


def test_epoch_aware_restart_acceptance_requires_matching_epoch(tmp_path, monkeypatch):
    import nanoxpu.change_journal as module
    monkeypatch.setattr(module, "require_stopped", lambda _: None)
    journal = ChangeJournal(tmp_path / "epoch-restart.json")
    journal.begin("tx", "old", "new", generation="g1", base_epoch=7, target_epoch=8)
    journal.decide("tx", "commit")
    journal.prepare_restart(identity="new", generation="g2", stopped=lambda: True)
    with pytest.raises(RuntimeError, match="restart acceptance epoch"):
        journal.accept_restart(identity="new", generation="g2", verified=lambda: True)
    with pytest.raises(RuntimeError, match="restart acceptance epoch"):
        journal.accept_restart(identity="new", generation="g2", verified=lambda: True, epoch=7)
    assert journal.read()["phase"] == "recovering"
    journal.accept_restart(identity="new", generation="g2", verified=lambda: True, epoch=8)
    assert journal.read()["phase"] == "resumed"


def test_epoch_aware_recover_requires_matching_decision_epoch(tmp_path, monkeypatch):
    import nanoxpu.change_journal as module
    monkeypatch.setattr(module, "require_stopped", lambda _: None)
    journal = ChangeJournal(tmp_path / "epoch-recover.json")
    journal.begin("tx", "old", "new", generation="g1", base_epoch=3, target_epoch=4)
    with pytest.raises(RuntimeError, match="recovery epoch"):
        journal.recover(identity="old", generation="g2", stopped=lambda: True, verified=lambda: True)
    with pytest.raises(RuntimeError, match="recovery epoch"):
        journal.recover(identity="old", generation="g2", stopped=lambda: True,
                        verified=lambda: True, epoch=4)
    assert journal.read()["phase"] == "pending"
    journal.recover(identity="old", generation="g2", stopped=lambda: True,
                    verified=lambda: True, epoch=3)
    assert journal.read()["decision"] == "abort"
    assert journal.read()["phase"] == "resumed"


def test_durable_commit_requires_restart_to_target(tmp_path):
    path = tmp_path / "change.json"
    journal = ChangeJournal(path)
    journal.begin("tx", "old", "new", generation="g1")
    journal.decide("tx", "commit")
    reopened = ChangeJournal(path)
    assert reopened.recovery_target() == "new"
    with pytest.raises(RuntimeError, match="irreversible"):
        reopened.decide("tx", "abort")
    with pytest.raises(RuntimeError, match="requires recovery"):
        reopened.begin("next", "new", "other")
    with pytest.raises(ValueError, match="durable identity"):
        reopened.recover(identity="old", generation="g2", stopped=lambda: True, verified=lambda: True)
    with pytest.raises(RuntimeError, match="proofs"):
        reopened.recover(identity="new", generation="g2", stopped=lambda: False, verified=lambda: True)
    reopened.recover(identity="new", generation="g2", stopped=lambda: True, verified=lambda: True)
    assert reopened.read()["phase"] == "resumed"
    reopened.begin("next", "new", "other", generation="g2")


def test_pending_recovery_aborts_only_after_fresh_verified_restart(tmp_path):
    journal = ChangeJournal(tmp_path / "change.json")
    journal.begin("tx", "old", "new", generation="g1")
    with pytest.raises(ValueError, match="new process generation"):
        journal.recover(identity="old", generation="g1", stopped=lambda: True, verified=lambda: True)
    journal.recover(identity="old", generation="g2", stopped=lambda: True, verified=lambda: True)
    assert journal.read()["decision"] == "abort"
    assert journal.recovery_target() == "old"


def test_journal_reconstructs_committed_snapshot_manifest(tmp_path):
    from nanoxpu.atoms import Atom, resolve
    from nanoxpu.source_snapshot import stage_provider, restore_snapshots
    source = tmp_path / "provider.py"
    source.write_text("from nanoxpu.atoms import Bound\ndef build(deps): return Bound(17)\n")
    atom = Atom("logic", "logic", "base", ("logic@1",))
    provider = stage_provider(atom, source, tmp_path / "store")
    base, target = resolve((atom,)), resolve((provider.atom,))
    journal = ChangeJournal(tmp_path / "decision.json")
    journal.begin("tx", base.identity, target.identity, generation="g1",
                  plans=(base.public_dict(), target.public_dict()))
    assert journal.selected_plan() == base
    journal.decide("tx", "commit")
    reopened = ChangeJournal(journal.path)
    plan = reopened.selected_plan()
    assert plan == target
    restored, = restore_snapshots(plan, tmp_path / "store")
    value = restored.factory({})
    assert value.value == 17
    value.close()
    reopened.recover(identity=plan.identity, generation="g2", stopped=lambda: True, verified=lambda: True)
    assert reopened.selected_plan() == target


def test_restart_authorization_does_not_release_gate_until_acceptance(tmp_path, monkeypatch):
    import nanoxpu.change_journal as module
    monkeypatch.setattr(module, "require_stopped", lambda _: None)
    journal = ChangeJournal(tmp_path / "change.json")
    journal.begin("tx", "old", "new", generation="g1")
    journal.decide("tx", "commit")
    journal.prepare_restart(identity="new", generation="g2", stopped=lambda: True)
    assert journal.read()["phase"] == "recovering"
    with pytest.raises(RuntimeError, match="requires recovery"):
        journal.begin("next", "new", "other")
    with pytest.raises(RuntimeError, match="verification rejected"):
        journal.accept_restart(identity="new", generation="g2", verified=lambda: False)
    assert journal.read()["phase"] == "recovering"
    with pytest.raises(ValueError, match="new process generation"):
        journal.prepare_restart(identity="new", generation="g2", stopped=lambda: True)
    journal.prepare_restart(identity="new", generation="g3", stopped=lambda: True)
    journal.accept_restart(identity="new", generation="g3", verified=lambda: True)
    assert journal.read()["phase"] == "resumed"


def test_collective_restart_candidate_only_commits_after_new_group_verification(tmp_path, monkeypatch):
    import nanoxpu.change_journal as module
    monkeypatch.setattr(module, "require_stopped", lambda _: None)
    from nanoxpu.atoms import Atom, resolve
    from dataclasses import replace
    op = Atom("op", "logic", "old", ("op@1",))
    base, target = resolve((op,)), resolve((replace(op, impl="new"),))
    journal = ChangeJournal(tmp_path / "change.json")
    journal.begin("tx", base.identity, target.identity, generation="old",
                  plans=(base.public_dict(), target.public_dict()), mode="restart")
    assert journal.selected_plan() == base
    assert journal.selected_plan(candidate=True) == target
    journal.prepare_restart(identity=target.identity, generation="candidate",
                            stopped=lambda: True, candidate=True)
    with pytest.raises(RuntimeError, match="verification rejected"):
        journal.accept_restart(identity=target.identity, generation="candidate", verified=lambda: False)
    assert journal.recovery_target() == base.identity
    journal.prepare_restart(identity=base.identity, generation="restored", stopped=lambda: True)
    journal.accept_restart(identity=base.identity, generation="restored", verified=lambda: True)
    assert journal.read()["decision"] == "abort"
    journal.begin("retry", base.identity, target.identity, generation="restored",
                  plans=(base.public_dict(), target.public_dict()), mode="restart")
    journal.prepare_restart(identity=target.identity, generation="candidate2",
                            stopped=lambda: True, candidate=True)
    journal.accept_restart(identity=target.identity, generation="candidate2", verified=lambda: True)
    assert journal.read()["decision"] == "commit"
    assert journal.selected_plan() == target


def test_recovery_refuses_live_recorded_process_even_with_external_stop_claim(tmp_path):
    import multiprocessing as mp
    import time
    from nanoxpu.change_journal import process_stamp
    ctx = mp.get_context("spawn")
    child = ctx.Process(target=time.sleep, args=(30,))
    child.start()
    try:
        journal = ChangeJournal(tmp_path / "change.json")
        journal.begin("tx", "old", "new", generation="g1", processes=[process_stamp(child.pid)])
        journal.decide("tx", "commit")
        with pytest.raises(RuntimeError, match="process still alive"):
            journal.prepare_restart(identity="new", generation="g2", stopped=lambda: True)
        child.terminate()
        child.join(5)
        assert not child.is_alive()
        journal.prepare_restart(identity="new", generation="g2", stopped=lambda: True)
        journal.accept_restart(identity="new", generation="g2", verified=lambda: True)
        assert journal.recovery_target() == "new"
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)
