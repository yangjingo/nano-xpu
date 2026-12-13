"""GQA execution contract; no device imports, no cache ownership."""
from typing import Protocol


class GQAOps(Protocol):
    def store(self, k, v, k_cache, v_cache, slots) -> None: ...
    def prefill(self, q, k, v, *, context, scale): ...
    def decode(self, q, k_cache, v_cache, *, context, scale): ...


def execute_gqa(ops: GQAOps, q, k, v, k_cache, v_cache, context, scale):
    """The caller owns cache buffers and provides the step metadata."""
    present = k_cache is not None and v_cache is not None and k_cache.numel() and v_cache.numel()
    if present:
        ops.store(k, v, k_cache, v_cache, context.slot_mapping)
    if context.is_prefill:
        if context.block_tables is not None:
            if not present:
                raise RuntimeError("paged prefill requires a bound KV pool")
            k, v = k_cache, v_cache
        return ops.prefill(q, k, v, context=context, scale=scale)
    if not present:
        raise RuntimeError("decode requires a bound KV pool")
    return ops.decode(q, k_cache, v_cache, context=context, scale=scale)
