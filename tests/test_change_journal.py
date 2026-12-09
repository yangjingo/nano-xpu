import pytest
from nanoxpu.change_journal import ChangeJournal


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
