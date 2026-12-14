from unittest.mock import Mock

import pytest

from tests.helpers import process


@pytest.mark.parametrize("code,expire", [(32, False), (33, False), (32, True), (5, False)])
def test_temp_log_waits_only_for_transient_sharing_conflicts(monkeypatch, code, expire):
    error = PermissionError("log in use")
    error.winerror = code
    log = Mock()
    log.unlink.side_effect = [error, None]
    clock = iter([0, 4 if expire else 1])
    monkeypatch.setattr(process, "time", Mock(monotonic=lambda: next(clock)))
    if expire or code == 5:
        with pytest.raises(PermissionError):
            process.remove_temp_log(log)
        assert log.unlink.call_count == 1
    else:
        process.remove_temp_log(log)
        assert log.unlink.call_count == 2
