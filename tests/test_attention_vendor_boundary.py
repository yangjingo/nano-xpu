"""The model-facing layer does not import vendor libraries when given an implementation."""
import runpy
import sys
from types import ModuleType


def test_attention_layer_does_not_import_cuda_vendor_for_injected_ops(monkeypatch):
    class Module:
        pass

    nn = ModuleType("torch.nn")
    nn.Module = Module
    torch = ModuleType("torch")
    torch.nn, torch.Tensor, torch.tensor = nn, object, lambda _: object()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", nn)
    # A direct import of these would fail; an injected backend does not need them.
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    monkeypatch.setitem(sys.modules, "nanoxpu.vendor.cuda.attention", None)
    layer = runpy.run_module("nanoxpu.layers.attention", run_name="_attention_atom_test")["Attention"]
    ops = object()
    assert layer(2, 4, 0.5, 1, ops).ops is ops
