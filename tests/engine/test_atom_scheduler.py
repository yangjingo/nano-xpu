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
