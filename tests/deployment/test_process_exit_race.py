from unittest.mock import Mock

import psutil
import pytest

from nanoxpu.deployment import state


@pytest.mark.parametrize("operation", ["children", "terminate", "wait"])
def test_exit_during_owned_tree_shutdown_is_idempotent(monkeypatch, operation):
    identity = {"pid": 42, "owner": "test"}
    parent = Mock()
    parent.children.return_value = []
    getattr(parent, operation).side_effect = psutil.NoSuchProcess(42)
    calls = iter([parent, None])
    monkeypatch.setattr(state, "owned_process", lambda _: next(calls))
    state.stop_owned_tree(identity, 0.1)


def test_shutdown_does_not_swallow_identity_mismatch(monkeypatch):
    def reject(_):
        raise RuntimeError("process identity changed")
    monkeypatch.setattr(state, "owned_process", reject)
    with pytest.raises(RuntimeError, match="identity changed"):
        state.stop_owned_tree({"pid": 42}, 0.1)


def test_transient_proc_permission_denial_waits_for_positive_exit(monkeypatch):
    process = Mock()
    process.environ.side_effect = psutil.AccessDenied(42)
    process.status.side_effect = [psutil.STATUS_RUNNING, psutil.STATUS_ZOMBIE]
    monkeypatch.setattr(state.psutil, "Process", lambda _: process)
    with pytest.raises(psutil.ZombieProcess):
        state.process_identity(42, "owner")


def test_live_unreadable_identity_is_never_treated_as_exit(monkeypatch):
    process = Mock()
    process.environ.side_effect = psutil.AccessDenied(42)
    process.status.return_value = psutil.STATUS_RUNNING
    monkeypatch.setattr(state.psutil, "Process", lambda _: process)
    ticks = iter([0, 1])
    monkeypatch.setattr(state.time, "monotonic", lambda: next(ticks))
    with pytest.raises(psutil.AccessDenied):
        state.process_identity(42, "owner")


def test_transient_denial_can_recover_verified_identity(monkeypatch):
    process = Mock()
    process.environ.side_effect = [psutil.AccessDenied(42), {state.OWNER_ENV: "owner"}]
    process.status.return_value = psutil.STATUS_RUNNING
    process.create_time.return_value = 7
    process.username.return_value = "test"
    process.cmdline.return_value = ["worker"]
    monkeypatch.setattr(state.psutil, "Process", lambda _: process)
    assert state.process_identity(42, "owner") == {
        "pid": 42, "created_at": 7, "user": "test", "command_hash": state.command_hash(["worker"]), "owner": "owner"}
