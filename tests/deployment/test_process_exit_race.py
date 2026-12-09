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
