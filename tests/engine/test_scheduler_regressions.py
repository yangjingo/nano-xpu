from types import SimpleNamespace

import pytest

from nanoxpu.engine.block_manager import BlockManager
from nanoxpu.engine.scheduler import Scheduler
from nanoxpu.engine.sequence import Sequence, SequenceStatus
from nanoxpu.sampling_params import SamplingParams


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(Sequence, "block_size", 4)


def scheduler(blocks=16, budget=4, sequences=2):
    return Scheduler(SimpleNamespace(max_num_seqs=sequences, max_num_batched_tokens=budget,
                                    eos=99, kvcache_block_size=4, num_kvcache_blocks=blocks))


def run_to_completion(engine, token=42):
    batches = []
    for _ in range(100):
        if engine.is_finished():
            break
        batch, prefill = engine.schedule()
        batches.append((list(batch), prefill))
        assert sum(seq.num_scheduled_tokens for seq in batch) <= engine.max_num_batched_tokens
        engine.postprocess(batch, [token] * len(batch), prefill)
    assert engine.is_finished(), "scheduler did not make bounded progress"
    blocks = engine.block_manager
    assert not blocks.used_block_ids
    assert len(blocks.free_block_ids) == len(blocks.blocks)
    assert all(block.ref_count == 0 for block in blocks.blocks)
    return batches


@pytest.mark.parametrize("length", [1, 3, 4, 5, 8, 9])
def test_prompt_boundaries_and_chunk_budget(length):
    engine = scheduler()
    seq = Sequence(list(range(length)), SamplingParams(max_tokens=3))
    engine.add(seq)
    run_to_completion(engine)
    assert seq.completion_token_ids == [42, 42, 42]


@pytest.mark.parametrize("prompt", [[1, 2, 3], list(range(7))])
def test_cancel_releases_kv_after_prefill_step(prompt):
    engine = scheduler()
    seq = Sequence(prompt, SamplingParams(max_tokens=3))
    engine.add(seq)
    batch, prefill = engine.schedule()
    engine.postprocess(batch, [42], prefill)
    assert seq.block_table and not seq.is_finished
    engine.cancel(seq)
    engine.cancel(seq)
    assert seq.is_finished and engine.is_finished()
    assert not engine.block_manager.used_block_ids
    assert all(block.ref_count == 0 for block in engine.block_manager.blocks)


def test_multiple_sequences_finish_and_release_all_references():
    engine = scheduler(blocks=12, budget=8)
    sequences = [Sequence([index] * 7, SamplingParams(max_tokens=3)) for index in range(6)]
    for seq in sequences:
        engine.add(seq)
    run_to_completion(engine)
    assert all(seq.status == SequenceStatus.FINISHED and seq.num_completion_tokens == 3 for seq in sequences)


@pytest.mark.parametrize("budget,limit,blocks", [(1, 3, 6), (2, 3, 4), (5, 1, 4), (8, 2, 3)])
def test_all_steps_obey_both_token_and_active_request_limits(budget, limit, blocks):
    engine = scheduler(blocks=blocks, budget=budget, sequences=limit)
    requests = [Sequence([i] * 3, SamplingParams(max_tokens=4)) for i in range(5)]
    for seq in requests:
        engine.add(seq)
    for _ in range(80):
        if engine.is_finished():
            break
        batch, prefill = engine.schedule()
        assert 0 < sum(seq.num_scheduled_tokens for seq in batch) <= budget
        assert sum(bool(s.block_table) for s in requests) <= limit
        engine.complete_step(engine.step_epoch.next(), batch, [42] * len(batch), prefill)
        for block in engine.block_manager.blocks:
            assert block.ref_count == sum(block.block_id in s.block_table for s in requests)
    assert engine.is_finished() and all(s.completion_token_ids == [42] * 4 for s in requests)
    assert not engine.block_manager.used_block_ids
    engine.close()


def test_tightening_limit_allows_admitted_partial_prefill_to_finish_without_new_admissions():
    engine = scheduler(blocks=3, budget=4, sequences=2)
    first, partial, pending = [Sequence([i] * n, SamplingParams(max_tokens=2))
                               for i, n in ((1, 3), (2, 5), (3, 1))]
    for seq in (first, partial, pending):
        engine.add(seq)
    for seq in (first, partial):
        batch, prefill = engine.schedule()
        assert prefill and batch == [seq]
        engine.postprocess(batch, [42], True)
    assert partial.num_cached_tokens == 4 and partial.block_table
    store = engine.context_store
    store.commit(store.stage({"max_num_seqs": 1}, base_epoch=0))
    batch, prefill = engine.schedule()
    assert prefill and batch == [partial] and not pending.block_table
    engine.postprocess(batch, [42], True)
    run_to_completion(engine)
    assert all(s.completion_token_ids == [42, 42] for s in (first, partial, pending))
    engine.close()


def test_memory_pressure_preempts_and_resumes_without_duplicate_output():
    engine = scheduler(blocks=3, budget=8)
    first = Sequence([1, 2, 3, 4], SamplingParams(max_tokens=2))
    second = Sequence([5, 6, 7, 8], SamplingParams(max_tokens=2))
    engine.add(first)
    engine.add(second)
    batch, prefill = engine.schedule()
    assert batch == [first, second] and prefill
    engine.postprocess(batch, [41, 51], prefill)
    batch, prefill = engine.schedule()
    assert batch == [first] and not prefill
    assert second.status == SequenceStatus.WAITING
    assert not second.block_table
    engine.postprocess(batch, [42], prefill)
    run_to_completion(engine, token=52)
    assert first.completion_token_ids == [41, 42]
    assert second.completion_token_ids == [51, 52]


@pytest.mark.parametrize("tokens", [None, [], [42], [42, 43, 44], [42, False], [42, -1], [42, 100], [42, None]])
def test_incomplete_or_invalid_worker_output_never_publishes_a_partial_batch(tokens):
    engine = scheduler(blocks=2, budget=8)
    engine.vocab_size = 100
    for token in (1, 2):
        engine.add(Sequence([token] * 4, SamplingParams(max_tokens=1)))
    batch, prefill = engine.schedule()
    with pytest.raises(RuntimeError, match="step outputs"):
        engine.complete_step(engine.step_epoch.next(), batch, tokens, prefill)
    assert engine.step_epoch.number == 0 and len(engine.running) == 2
    assert [s.num_cached_tokens for s in batch] == [0, 0]
    assert not engine.block_manager.hash_to_block_id and len(engine.block_manager.used_block_ids) == 2
    for seq in batch:
        assert seq.num_completion_tokens == 0
        engine.cancel(seq)
    assert engine.is_finished() and not engine.block_manager.used_block_ids
    engine.close()


@pytest.mark.parametrize("ignore_eos,expected", [(False, 1), (True, 3)])
def test_eos_and_length_both_release_blocks(ignore_eos, expected):
    engine = scheduler()
    seq = Sequence([1, 2], SamplingParams(max_tokens=3, ignore_eos=ignore_eos))
    engine.add(seq)
    run_to_completion(engine, token=99)
    assert seq.num_completion_tokens == expected


def test_active_prefix_is_shared_until_last_owner_releases():
    blocks = BlockManager(4, 4)
    first, second = Sequence(list(range(9))), Sequence(list(range(9)))
    blocks.allocate(first, blocks.can_allocate(first))
    first.num_scheduled_tokens = 8
    blocks.hash_blocks(first)
    assert blocks.can_allocate(second) == 2
    blocks.allocate(second, 2)
    shared = first.block_table[:2]
    assert second.block_table[:2] == shared
    assert all(blocks.blocks[index].ref_count == 2 for index in shared)
    blocks.deallocate(first)
    assert all(blocks.blocks[index].ref_count == 1 and index in blocks.used_block_ids for index in shared)
    blocks.deallocate(second)
    assert not blocks.used_block_ids
    assert len(blocks.free_block_ids) == 4


def test_idle_prefix_reuse_and_hash_collision_cannot_return_wrong_tokens(monkeypatch):
    blocks = BlockManager(4, 4)
    monkeypatch.setattr(blocks, "compute_hash", lambda tokens, prefix=-1: 123)
    first = Sequence([1, 2, 3, 4, 5])
    blocks.allocate(first, 0)
    first.num_scheduled_tokens = 4
    blocks.hash_blocks(first)
    blocks.deallocate(first)
    identical = Sequence([1, 2, 3, 4, 9])
    different = Sequence([5, 6, 7, 8, 9])
    assert blocks.can_allocate(identical) == 1
    assert blocks.can_allocate(different) == 0
    blocks.allocate(identical, 1)
    blocks.deallocate(identical)
    blocks.allocate(different, 0)
    assert different.num_cached_tokens == 0
    blocks.deallocate(different)


def test_rejected_allocation_does_not_mutate_block_ownership():
    blocks = BlockManager(2, 4)
    seq = Sequence(list(range(9)))
    assert blocks.can_allocate(seq) == -1
    assert list(blocks.free_block_ids) == [0, 1]
    assert not blocks.used_block_ids
    assert not seq.block_table


def test_prefill_preview_observes_both_idle_eviction_and_shared_prefix():
    blocks = BlockManager(4, 4)
    initial = Sequence(list(range(8)))
    blocks.allocate(initial, 0)
    initial.num_scheduled_tokens = 8
    blocks.hash_blocks(initial)
    blocks.deallocate(initial)
    first, second = Sequence(list(range(5))), Sequence(list(range(5)))
    third = Sequence(list(range(8)) + [8])
    # Both pin page 0, then consume pages 2 and 3. A further two-page
    # suffix cannot fit; the last free page contains the second prefix.
    before = tuple(blocks.free_block_ids)
    assert list(blocks.preview_admissions([first, second, third])) == [(first, 1), (second, 1)]
    assert tuple(blocks.free_block_ids) == before
    evict = Sequence([9] * 9)
    assert list(blocks.preview_admissions([evict, first])) == [(evict, 0)]
    assert blocks.can_allocate(first) == 1
