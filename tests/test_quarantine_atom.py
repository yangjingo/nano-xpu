import pytest
from nanoxpu.kv.quarantine import StageQuarantine


def test_quarantine_only_releases_after_both_fences():
    from types import SimpleNamespace
    released = []
    allowed = {"copy": False, "compute": False}
    state = StageQuarantine(released.append, lambda _: allowed["compute"], 1)
    state.retain("lease", "seq", SimpleNamespace(cancel_and_fence=lambda _: allowed["copy"]), True)
    assert not state.healthy
    with pytest.raises(RuntimeError, match="not fenced"):
        state.close()
    allowed["copy"] = True
    state.reap()
    assert not released and state.entries
    allowed["compute"] = True
    state.close()
    assert released == ["seq"] and not state.entries and not state.healthy
