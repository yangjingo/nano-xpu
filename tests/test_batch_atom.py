from types import SimpleNamespace
from nanoxpu.engine.batch import BatchBuilder
from nanoxpu.engine.sequence import Sequence
from nanoxpu.utils.context import get_context, reset_context


def test_batch_atom_paged_prefill_and_decode_mapping():
    torch = SimpleNamespace(int32="i32", int64="i64", float32="f32")
    builder = BatchBuilder(torch, SimpleNamespace(upload=lambda data, dtype: data), 4)
    seq = Sequence([10, 11, 12, 13, 14])
    seq.block_size = 4
    seq.block_table = [3, 7]
    seq.num_cached_tokens = 3
    seq.num_scheduled_tokens = 2
    try:
        ids, pos = builder.prepare_prefill([seq])
        ctx = get_context()
        assert ids == [13, 14] and pos == [3, 4]
        assert ctx.slot_mapping == [15, 28]
        assert ctx.block_tables == [[3, 7]]
        assert ctx.cu_seqlens_q == [0, 2] and ctx.cu_seqlens_k == [0, 5]
        ids, pos = builder.prepare_decode([seq])
        assert ids == [14] and pos == [4]
        assert get_context().slot_mapping == [28]
        assert get_context().context_lens == [5]
    finally:
        reset_context()


def test_decode_uses_rank_local_layout_after_tp_deserialization():
    import pickle
    seq = Sequence([10] * 300)
    seq.is_prefill = False
    seq.block_table = [3, 7]  # A private stage may reserve future blocks.
    peer = pickle.loads(pickle.dumps(seq))
    builder = BatchBuilder(SimpleNamespace(int32="i32", int64="i64"),
                           SimpleNamespace(upload=lambda data, dtype: data), 512)
    try:
        builder.prepare_decode([peer])
        assert get_context().slot_mapping == [3 * 512 + 299]
    finally:
        reset_context()
