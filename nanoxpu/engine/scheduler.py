from nanoxpu.config import Config
from nanoxpu.engine.sequence import Sequence, SequenceStatus
from nanoxpu.engine.block_manager import BlockManager
from nanoxpu.engine.policy import (FCFSPrefill, PrefillPolicy, PrefillSnapshot, checked_admission,
                                   DecodePolicy, FCFSDecode, checked_selection)
from nanoxpu.engine.request_state import RequestState
from nanoxpu.atoms import Bindings, Bound
from nanoxpu.atom_catalog import BLOCKS, PREFILL, REQUESTS, DECODE, scheduler_plan


class Scheduler:

    def __init__(self, config: Config, *, prefill_policy: PrefillPolicy | None = None, policy_atom=PREFILL,
                 decode_policy: DecodePolicy | None = None, decode_atom=DECODE):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        if (policy_atom == PREFILL) != (prefill_policy is None):
            raise ValueError("custom policy requires its own atom identity and implementation")
        if policy_atom.kind != "logic" or policy_atom.provides != ("sched.prefill@1",) or policy_atom.requires:
            raise ValueError("expected pure sched.prefill@1 logic atom")
        if (decode_atom == DECODE) != (decode_policy is None):
            raise ValueError("custom decode policy requires its own atom identity and implementation")
        if decode_atom.kind != "logic" or decode_atom.provides != ("sched.decode@1",) or decode_atom.requires:
            raise ValueError("expected pure sched.decode@1 logic atom")
        self.atom_plan = scheduler_plan(policy_atom, decode_atom)
        # The scheduler remains the owner; bind once, not in the hot path.
        atoms = Bindings(self.atom_plan, {
            BLOCKS.id: lambda _: Bound(BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)),
            policy_atom.id: lambda _: Bound(FCFSPrefill() if prefill_policy is None else prefill_policy),
            REQUESTS.id: lambda _: Bound(RequestState()),
            decode_atom.id: lambda _: Bound(FCFSDecode() if decode_policy is None else decode_policy),
            "scheduler": lambda _: Bound(self),
        }).start()
        self.atoms = atoms
        self.block_manager = atoms.get("kv.blocks@1")
        self.prefill_policy = atoms.get("sched.prefill@1")
        self.policy_failed = False
        self.request_state = atoms.get("sched.requests@1")
        self.decode_policy = atoms.get("sched.decode@1")
        self.waiting = self.request_state.waiting
        self.running = self.request_state.running

    def runtime_snapshot(self):
        result = self.atoms.snapshot()
        result["request_counts"] = {"waiting": len(self.waiting), "running": len(self.running)}
        result["used_blocks"] = len(self.block_manager.used_block_ids)
        result["policy_failed"] = self.policy_failed
        return result

    def is_finished(self):
        return self.request_state.empty()

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        if self.policy_failed:
            raise RuntimeError("scheduler policy failed; discard candidate and restart")
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            try:
                amount = checked_admission(self.prefill_policy, PrefillSnapshot(remaining, num_tokens, len(scheduled_seqs)))
            except Exception:
                # No mutation for this admission. Earlier valid admissions in this
                # batch may exist; never continue a failed candidate.
                self.policy_failed = True
                raise
            if amount == 0:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = amount
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
            if seq.num_cached_tokens + amount < seq.num_tokens:
                # Custom policies may cap a chunk below the remaining budget.
                # A partially processed head must not be scheduled again in this step.
                break

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self._select(self.running)
            self.running.remove(seq)
            while not self.block_manager.can_append(seq):
                if self.running:
                    victim = self._select(self.running, preempt=True)
                    self.running.remove(victim)
                    self.preempt(victim)
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _select(self, candidates, *, preempt=False):
        try:
            return checked_selection(self.decode_policy, candidates, preempt=preempt)
        except Exception:
            self.policy_failed = True
            raise

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
