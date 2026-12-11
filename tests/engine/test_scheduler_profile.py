from types import SimpleNamespace
from nanoxpu.engine.scheduler import Scheduler
from nanoxpu.engine.sequence import Sequence
from nanoxpu.sampling_params import SamplingParams
from nanoxpu.atom_catalog import GREEDY_PREFILL


def test_configured_scheduler_profile_selects_registered_atom():
    cfg = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=5, eos=-1,
                          kvcache_block_size=4, num_kvcache_blocks=16, scheduler_policy="greedy")
    scheduler = Scheduler(cfg)
    assert GREEDY_PREFILL in scheduler.atom_plan.atoms
    seqs = [Sequence([1, 2, 3], SamplingParams(max_tokens=1)),
            Sequence([4, 5, 6], SamplingParams(max_tokens=1))]
    for seq in seqs:
        seq.block_size = 4
        scheduler.add(seq)
    batch, prefill = scheduler.schedule()
    assert batch == seqs and prefill
    assert [s.num_scheduled_tokens for s in batch] == [3, 2]
    scheduler.postprocess(batch, [42, 43], prefill)
    batch, prefill = scheduler.schedule()
    assert batch == [seqs[1]]
    scheduler.postprocess(batch, [44], prefill)
    assert scheduler.is_finished() and not scheduler.block_manager.used_block_ids
