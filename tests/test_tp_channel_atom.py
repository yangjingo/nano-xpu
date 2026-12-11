from types import SimpleNamespace
import pytest

from nanoxpu.engine.tp_channel import TPChannel
from nanoxpu.atom_catalog import cuda_execution_plan


def test_tp_channel_owns_buffer_and_checks_command_boundaries():
    calls = []
    class Buffer:
        buf = bytearray(128)
        def close(self):
            calls.append("close")
        def unlink(self):
            calls.append("unlink")
    buffer = Buffer()
    event = SimpleNamespace(set=lambda: calls.append("set"), wait=lambda: None,
                            clear=lambda: calls.append("clear"))
    cfg = SimpleNamespace(instance_id="test", engine_generation="generation")
    writer = TPChannel(cfg, 0, [event], lambda: calls.append("barrier"), lambda **kw: buffer)
    reader = TPChannel(cfg, 1, event, lambda: calls.append("barrier"), lambda **kw: buffer)
    writer.start()
    reader.start()
    writer.write("run", [1, 2], True)
    assert reader.read() == ("run", [[1, 2], True])
    with pytest.raises(ValueError, match="capacity"):
        writer.write("run", "x" * 1000)
    reader.close()
    writer.close()
    assert calls.count("barrier") == 4 and calls.count("close") == 2
    assert calls.count("unlink") == 1 and not writer.ready
    assert any(a.id == "tp_channel" for a in cuda_execution_plan(True, 2).atoms)
    assert not any(a.id == "tp_channel" for a in cuda_execution_plan().atoms)
