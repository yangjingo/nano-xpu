from dataclasses import replace
from types import SimpleNamespace
import pytest

from nanoxpu.atom_catalog import DECODE, PREFILL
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


def ownership(scheduler, seqs):
    blocks = scheduler.block_manager
    return (scheduler.request_state.snapshot(), tuple(blocks.free_block_ids), set(blocks.used_block_ids),
            dict(blocks.hash_to_block_id), [(b.ref_count, b.hash, tuple(b.token_ids)) for b in blocks.blocks],
            [(s.status, s.num_scheduled_tokens, s.num_cached_tokens, s.is_prefill, tuple(s.block_table)) for s in seqs])


@pytest.mark.parametrize("reuse", [False, True])
def test_late_prefill_rejection_preserves_idle_prefix_and_free_order(reuse):
    class BadSecond:
        def admit(self, snapshot):
            return -1 if snapshot.already_scheduled else snapshot.tokens

    cfg = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=16,
                          eos=-1, kvcache_block_size=4, num_kvcache_blocks=4)
    scheduler = Scheduler(cfg, prefill_policy=BadSecond(), policy_atom=replace(PREFILL, impl="test.bad"))
    first = Sequence([1] * 4, SamplingParams(max_tokens=1))
    first.block_size = 4
    scheduler.add(first)
    batch, prefill = scheduler.schedule()
    scheduler.postprocess(batch, [42], prefill)
    seqs = [Sequence([1 if reuse else 3] * 5), Sequence([2] * 4)]
    for seq in seqs:
        seq.block_size = 4
        scheduler.add(seq)
    before = ownership(scheduler, seqs)
    with pytest.raises(ValueError, match="invalid prefill"):
        scheduler.schedule()
    assert scheduler.policy_failed and ownership(scheduler, seqs) == before
    with pytest.raises(RuntimeError, match="discard candidate"):
        scheduler.schedule()


@pytest.mark.parametrize("failure,requests,blocks", [
    ("victim", 2, 2), ("second-select", 3, 4), ("second-victim", 4, 4), ("raises", 2, 2),
])
def test_decode_rejection_keeps_whole_batch_owned_and_cancellable(failure, requests, blocks):
    class Invalid:
        def select(self, ids):
            return -1 if failure == "second-select" and len(ids) < requests else ids[0]

        def victim(self, ids):
            if failure == "raises":
                raise ValueError("victim failed")
            if failure == "second-victim" and len(ids) == requests - 1:
                return ids[-1]
            return -1

    cfg = SimpleNamespace(max_num_seqs=requests, max_num_batched_tokens=requests * 4,
                          eos=-1, kvcache_block_size=4, num_kvcache_blocks=blocks)
    scheduler = Scheduler(cfg, decode_policy=Invalid(), decode_atom=replace(DECODE, impl="test.invalid"))
    seqs = [Sequence([i] * 4, SamplingParams(max_tokens=2)) for i in range(requests)]
    for seq in seqs:
        seq.block_size = 4
        scheduler.add(seq)
    batch, prefill = scheduler.schedule()
    scheduler.postprocess(batch, [42] * requests, prefill)
    before = ownership(scheduler, seqs)
    with pytest.raises(ValueError, match="invalid decode|victim failed"):
        scheduler.schedule()
    assert scheduler.policy_failed and ownership(scheduler, seqs) == before
    with pytest.raises(RuntimeError, match="discard candidate"):
        scheduler.schedule()
    for seq in seqs:
        scheduler.cancel(seq)
    assert scheduler.is_finished() and not scheduler.block_manager.used_block_ids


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


def test_empty_policy_rebind_preserves_state_and_rejects_busy_or_failed_candidate():
    cfg = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=4, eos=-1,
                          kvcache_block_size=4, num_kvcache_blocks=16)
    scheduler = Scheduler(cfg)
    class Cap:
        def admit(self, snapshot):
            return min(2, snapshot.remaining, snapshot.tokens)
    from nanoxpu.atom_catalog import DECODE
    atom, policy = replace(PREFILL, impl="test.cap2"), Cap()
    old = scheduler.atom_plan.identity
    before = {a["id"]: a["instance_id"] for a in scheduler.atoms.snapshot()["atoms"]}
    runtime = scheduler.atoms
    blocks, requests = scheduler.block_manager, scheduler.request_state
    args = dict(base_identity=old, prefill=policy, prefill_atom=atom,
                decode=scheduler.decode_policy, decode_atom=DECODE, quiesce=lambda: True,
                verify=lambda p, d: False)
    with pytest.raises(ValueError, match="verification failed"):
        scheduler.apply_policies(**args)
    assert scheduler.atom_plan.identity == old and scheduler.atoms.ready
    seq = Sequence([1, 2, 3], SamplingParams(max_tokens=1))
    seq.block_size = 4
    scheduler.add(seq)
    with pytest.raises(RuntimeError, match="empty"):
        scheduler.apply_policies(**{**args, "verify": lambda p, d: True})
    batch, prefill = scheduler.schedule()
    scheduler.postprocess(batch, [42], prefill)
    assert scheduler.is_finished()
    with pytest.raises(RuntimeError, match="quiescence"):
        scheduler.apply_policies(**{**args, "quiesce": lambda: False})
    result = scheduler.apply_policies(**{**args, "verify": lambda p, d: True})
    assert result["retained_state"] == ["blocks", "requests"]
    after = {a["id"]: a["instance_id"] for a in scheduler.atoms.snapshot()["atoms"]}
    assert scheduler.atoms is runtime
    for key in ("blocks", "requests", "decode"):
        assert before[key] == after[key]
    assert scheduler.block_manager is blocks and scheduler.request_state is requests
    assert not blocks.hash_to_block_id
    assert scheduler.atom_plan.identity != old
    with pytest.raises(ValueError, match="stale"):
        scheduler.apply_policies(**args)
    seq = Sequence([4, 5, 6], SamplingParams(max_tokens=1))
    seq.block_size = 4
    scheduler.add(seq)
    batch, prefill = scheduler.schedule()
    assert seq.num_scheduled_tokens == 2 and batch == [seq]
    scheduler.postprocess(batch, [42], prefill)
    batch, prefill = scheduler.schedule()
    scheduler.postprocess(batch, [43], prefill)
    assert seq.completion_token_ids == [43] and scheduler.is_finished()
