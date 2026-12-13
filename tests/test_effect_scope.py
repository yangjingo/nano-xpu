import pytest
from nanoxpu.atoms import EffectScope


def test_effect_scope_reverses_registrations_and_retries_only_unfinished_undos():
    scope = EffectScope()
    events = []
    fail = [True]
    def undo():
        if fail[0]:
            raise RuntimeError("not fenced")
        events.append("middle")
    scope.defer(lambda: events.append("first"))
    scope.effect(lambda: undo)
    scope.defer(lambda: events.append("last"))
    with pytest.raises(RuntimeError, match="not fenced"):
        scope.close()
    assert events == ["last"]
    fail[0] = False
    scope.close()
    scope.close()
    assert events == ["last", "middle", "first"]
    with pytest.raises(ValueError):
        scope.defer(lambda: None)
