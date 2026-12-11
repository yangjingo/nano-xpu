from dataclasses import replace
from types import SimpleNamespace

from nanoxpu.atom_catalog import CUDA_GQA, CUDA_PLATFORM, LOCAL_FFN, cuda_execution_plan
from nanoxpu.atoms import change_plan, resolve
from nanoxpu.layers.attention_ops import execute_gqa


class Buffer:
    def __init__(self, size):
        self.size = size

    def numel(self):
        return self.size


class Ops:
    def __init__(self):
        self.calls = []

    def store(self, *args):
        self.calls.append(("store", args))

    def prefill(self, *args, **kw):
        self.calls.append(("prefill", args, kw))
        return "prefill"

    def decode(self, *args, **kw):
        self.calls.append(("decode", args, kw))
        return "decode"


def test_gqa_prefill_warmup_and_prefix_and_decode_paths():
    q, k, v, kc, vc = object(), object(), object(), Buffer(4), Buffer(4)
    empty = Buffer(0)
    ctx = SimpleNamespace(is_prefill=True, block_tables=None, slot_mapping="slots")
    ops = Ops()
    assert execute_gqa(ops, q, k, v, empty, empty, ctx, 0.5) == "prefill"
    assert ops.calls == [("prefill", (q, k, v), {"context": ctx, "scale": 0.5})]
    ops.calls.clear()
    ctx.block_tables = "prefix"
    assert execute_gqa(ops, q, k, v, kc, vc, ctx, 0.5) == "prefill"
    assert ops.calls[0] == ("store", (k, v, kc, vc, "slots"))
    assert ops.calls[1][1] == (q, kc, vc)
    ops.calls.clear()
    ctx.is_prefill = False
    assert execute_gqa(ops, q, k, v, kc, vc, ctx, 0.5) == "decode"
    assert ops.calls[0][0] == "store" and ops.calls[1][1] == (q, kc, vc)


def test_gqa_provider_change_does_not_change_platform_identity():
    p = cuda_execution_plan()
    candidate = resolve(tuple(replace(a, impl="test.other") if a.id == CUDA_GQA.id else a for a in p.atoms), p.capabilities)
    result = change_plan(p, candidate)
    assert result["affected_atoms"] == ["cuda_gqa", "model_exec", "physical_kv", "step", "warmup"]
    assert result["unchanged_state_candidates"] == ["cuda_platform", "model_weights"]
    assert not result["retained_state"]


def test_rebuild_warmup_with_no_cache_and_paged_use_fail_closed():
    import pytest
    ctx = SimpleNamespace(is_prefill=True, block_tables=None, slot_mapping=[])
    ops = Ops()
    assert execute_gqa(ops, "q", "k", "v", None, None, ctx, 1) == "prefill"
    ctx.block_tables = [[0]]
    with pytest.raises(RuntimeError, match="bound KV pool"):
        execute_gqa(ops, "q", "k", "v", None, None, ctx, 1)
