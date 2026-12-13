from types import SimpleNamespace
from nanoxpu.platform import CUDADeviceOps
from nanoxpu.atom_catalog import cuda_execution_plan


def test_device_atom_routes_allocations_upload_and_graph_resources():
    calls = []
    tensor = SimpleNamespace(cuda=lambda **kw: calls.append(("upload", kw)) or "device")
    cuda = SimpleNamespace(mem_get_info=lambda: (3, 4), memory_stats=lambda: {"peak": 1},
                           empty_cache=lambda: calls.append("empty_cache"),
                           reset_peak_memory_stats=lambda: calls.append("reset_peak"),
                           synchronize=lambda: calls.append("sync"),
                           CUDAGraph=lambda: "graph", graph=lambda g, p: (g, p),
                           Stream=lambda: "stream", Event=lambda: "event")
    torch = SimpleNamespace(cuda=cuda, tensor=lambda x, **kw: calls.append((x, kw)) or tensor,
                            empty=lambda *s, **kw: s, zeros=lambda *s, **kw: s)
    device = CUDADeviceOps(torch)
    assert device.memory_info() == (3, 4)
    assert device.memory_stats() == {"peak": 1}
    assert device.upload([1], "int") == "device"
    assert calls == [([1], {"dtype": "int", "pin_memory": True}), ("upload", {"non_blocking": True})]
    assert device.empty(2, 3) == device.zeros(2, 3) == (2, 3)
    assert device.new_graph() == "graph" and device.capture("g", "p") == ("g", "p")
    assert device.stream() == "stream" and device.event() == "event"
    device.empty_cache()
    device.reset_peak()
    device.synchronize()
    assert calls[-3:] == ["empty_cache", "reset_peak", "sync"]
    assert any(a.provides == ("platform.device@1",) for a in cuda_execution_plan().atoms)
