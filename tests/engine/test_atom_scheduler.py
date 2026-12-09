from dataclasses import replace
from types import SimpleNamespace
import pytest

from nanoxpu.atom_catalog import PREFILL
from nanoxpu.engine.scheduler import Scheduler
from nanoxpu.engine.sequence import Sequence
from nanoxpu.sampling_params import SamplingParams


def test_invalid_atom_policy_cannot_allocate_blocks():
    class Bad:
        def admit(self, snapshot):
            return snapshot.remaining + 1
    config = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=4, eos=-1,
                             kvcache_block_size=4, num_kvcache_blocks=16)
    scheduler = Scheduler(config, prefill_policy=Bad(), policy_atom=replace(PREFILL, impl="test.bad"))
    seq = Sequence([1, 2, 3], SamplingParams(max_tokens=1))
    seq.block_size = 4
    scheduler.add(seq)
    with pytest.raises(ValueError, match="invalid prefill policy"):
        scheduler.schedule()
    assert list(scheduler.waiting) == [seq]
    assert not seq.block_table and not scheduler.block_manager.used_block_ids
    assert seq.num_scheduled_tokens == 0


def test_custom_chunk_cap_makes_progress_without_duplicate_sequence():
    class Cap:
        def admit(self, snapshot):
            return min(2, snapshot.remaining, snapshot.tokens)
    config = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8, eos=-1,
                             kvcache_block_size=4, num_kvcache_blocks=16)
    scheduler = Scheduler(config, prefill_policy=Cap(), policy_atom=replace(PREFILL, impl="test.cap"))
    seq = Sequence([1, 2, 3, 4, 5], SamplingParams(max_tokens=1))
    seq.block_size = 4
    scheduler.add(seq)
    chunks = []
    while not scheduler.is_finished():
        batch, prefill = scheduler.schedule()
        assert batch == [seq] and prefill
        chunks.append(seq.num_scheduled_tokens)
        assert len(chunks) <= 3
        scheduler.postprocess(batch, [42], prefill)
    assert chunks == [2, 2, 1]
    assert seq.completion_token_ids == [42] and not scheduler.block_manager.used_block_ids


def test_first_admission_zero_rejects_and_stops_candidate():
    class Deferred:
        def admit(self, snapshot):
            return 0
    config = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=4, eos=-1,
                             kvcache_block_size=4, num_kvcache_blocks=16)
    scheduler = Scheduler(config, prefill_policy=Deferred(), policy_atom=replace(PREFILL, impl="test.deferred"))
    seq = Sequence([1], SamplingParams(max_tokens=1))
    seq.block_size = 4
    scheduler.add(seq)
    with pytest.raises(ValueError, match="cannot defer"):
        scheduler.schedule()
    assert not seq.block_table
    with pytest.raises(RuntimeError, match="discard candidate"):
        scheduler.schedule()


def test_decode_policy_and_request_state_are_bound_without_replacing_allocator():
    from nanoxpu.atom_catalog import DECODE
    from nanoxpu.engine.sequence import SequenceStatus
    class Last:
        def select(self, candidates):
            return candidates[-1]
        def victim(self, candidates):
            return candidates[0]
    cfg = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8, eos=-1,
                          kvcache_block_size=4, num_kvcache_blocks=16)
    scheduler = Scheduler(cfg, decode_policy=Last(), decode_atom=replace(DECODE, impl="test.last"))
    seqs = [Sequence([i, i], SamplingParams(max_tokens=2)) for i in (1, 2)]
    for seq in seqs:
        seq.block_size = 4
        scheduler.add(seq)
    batch, prefill = scheduler.schedule()
    assert batch == seqs and prefill
    scheduler.postprocess(batch, [42, 43], prefill)
    assert scheduler.request_state.snapshot()["running"] == tuple(s.seq_id for s in seqs)
    batch, prefill = scheduler.schedule()
    assert batch == list(reversed(seqs)) and not prefill
    scheduler.postprocess(batch, [44, 45], prefill)
    assert scheduler.request_state.empty()
    assert all(s.status == SequenceStatus.FINISHED for s in seqs)
    assert not scheduler.block_manager.used_block_ids
