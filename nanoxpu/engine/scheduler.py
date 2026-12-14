from nanoxpu.config import Config, scheduler_declarations
from nanoxpu.context import ConfigStore
from nanoxpu.execution_epoch import StepEpoch
from nanoxpu.engine.sequence import Sequence, SequenceStatus
from nanoxpu.engine.block_manager import BlockManager
from nanoxpu.engine.policy import (FCFSPrefill, PrefillPolicy, PrefillSnapshot, checked_admission,
                                   DecodePolicy, FCFSDecode, checked_selection, GreedyPrefill)
from nanoxpu.engine.request_state import RequestState
from nanoxpu.atoms import Bound, change_plan
from nanoxpu.atom_registry import bind_registered, Provider
from nanoxpu.atom_catalog import BLOCKS, PREFILL, REQUESTS, DECODE, GREEDY_PREFILL, scheduler_plan, scheduler_profile_plan


class Scheduler:

    def __init__(self, config: Config, *, prefill_policy: PrefillPolicy | None = None, policy_atom=PREFILL,
                 decode_policy: DecodePolicy | None = None, decode_atom=DECODE, context_store=None):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.vocab_size = getattr(getattr(config, "hf_config", None), "vocab_size", None)
        self.step_epoch = StepEpoch(getattr(config, "engine_generation", "standalone"), 0)
        self.block_size = config.kvcache_block_size
        self.context_store = context_store if context_store is not None else ConfigStore(scheduler_declarations(config))
        if (policy_atom == PREFILL) != (prefill_policy is None):
            raise ValueError("custom policy requires its own atom identity and implementation")
        if policy_atom.kind != "logic" or policy_atom.provides != ("sched.prefill@1",) or policy_atom.requires:
            raise ValueError("expected pure sched.prefill@1 logic atom")
        if (decode_atom == DECODE) != (decode_policy is None):
            raise ValueError("custom decode policy requires its own atom identity and implementation")
        if decode_atom.kind != "logic" or decode_atom.provides != ("sched.decode@1",) or decode_atom.requires:
            raise ValueError("expected pure sched.decode@1 logic atom")
        default = scheduler_plan(policy_atom, decode_atom)
        profile = self.context_store.inspect()["bindings"]["scheduler_policy"]["value"]
        if profile != "fcfs" and (prefill_policy is not None or decode_policy is not None):
            raise ValueError("named scheduler profile conflicts with explicit policy providers")
        selected = default if profile == "fcfs" else scheduler_profile_plan(profile)
        alternatives = () if prefill_policy is not None else (
            Provider(GREEDY_PREFILL, lambda _: Bound(GreedyPrefill())),
        )
        # The scheduler remains the owner; bind once, not in the hot path.
        def bind_scheduler(deps):
            self._plan_reader = deps.context
            self.record_profile()
            self.max_num_seqs = deps.context.config("max_num_seqs")
            self.max_num_batched_tokens = deps.context.config("max_num_batched_tokens")
            self.block_size = deps.context.config("kvcache_block_size")
            deps.context.on_config("max_num_seqs", lambda value: setattr(self, "max_num_seqs", value))
            return Bound(self)

        def bind_blocks(deps):
            size = deps.context.config("kvcache_block_size")
            blocks = deps.context.lease_buffer("logical_blocks", lambda: BlockManager(config.num_kvcache_blocks, size))
            return Bound(blocks)

        atoms = bind_registered(default, {
            BLOCKS.id: bind_blocks,
            policy_atom.id: lambda _: Bound(FCFSPrefill() if prefill_policy is None else prefill_policy),
            REQUESTS.id: lambda d: Bound(d.context.lease_buffer("request_queues", RequestState)),
            decode_atom.id: lambda _: Bound(FCFSDecode() if decode_policy is None else decode_policy),
            "scheduler": bind_scheduler,
        }, selected=selected, alternatives=alternatives, config_store=self.context_store).start()
        self.atom_plan = atoms.plan
        self.atoms = atoms
        self.block_manager = atoms.get("kv.blocks@1")
        self.prefill_policy = atoms.get("sched.prefill@1")
        self.policy_failed = False
        self._changing_policy = False
        self.request_state = atoms.get("sched.requests@1")
        self.decode_policy = atoms.get("sched.decode@1")
        self.waiting = self.request_state.waiting
        self.running = self.request_state.running

    def close(self):
        self.atoms.close()

    def record_profile(self):
        with self._plan_reader.plan_scope("scheduler"):
            return self._plan_reader.config("scheduler_policy")

    def runtime_snapshot(self):
        result = self.atoms.snapshot()
        result["request_counts"] = {"waiting": len(self.waiting), "running": len(self.running)}
        result["used_blocks"] = len(self.block_manager.used_block_ids)
        result["policy_failed"] = self.policy_failed
        result["config_epoch"] = self.context_store.epoch
        result.update(generation=self.step_epoch.generation, completed_steps=self.step_epoch.number)
        return result

    def complete_step(self, step, seqs, token_ids, is_prefill):
        self.atoms._check_owner()
        self.step_epoch.next().require(step)
        if (not isinstance(token_ids, (list, tuple)) or len(token_ids) != len(seqs)
                or any(type(t) is not int or t < 0 or (self.vocab_size is not None and t >= self.vocab_size)
                       for t in token_ids)):
            raise RuntimeError("missing, extra or invalid worker step outputs")
        self.postprocess(seqs, token_ids, is_prefill)
        self.step_epoch = step

    def apply_policies(self, *, base_identity, prefill, prefill_atom, decode, decode_atom,
                       quiesce, verify):
        """Restricted, owner-local empty-engine change. No imports or device hot reload.

        Caller owns the external admission gate and quiescence proof. Only pure
        policy providers may change. The independent verifier must accept the
        candidate before publication. A failure leaves old bindings in service.
        """
        self.atoms._check_owner()
        if self._changing_policy or self.policy_failed or not self.is_finished() or self.block_manager.used_block_ids:
            raise RuntimeError("policy change requires an empty healthy scheduler")
        if base_identity != self.atom_plan.identity:
            raise ValueError("stale policy plan identity")
        for atom, contract in ((prefill_atom, "sched.prefill@1"), (decode_atom, "sched.decode@1")):
            if atom.kind != "logic" or atom.provides != (contract,) or atom.requires or atom.owner:
                raise ValueError("only pure policy providers may change")
        for contract, atom, value, current in (
            ("sched.prefill@1", prefill_atom, prefill, self.prefill_policy),
            ("sched.decode@1", decode_atom, decode, self.decode_policy),
        ):
            previous = next(a for a in self.atom_plan.atoms if contract in a.provides)
            if atom == previous and value is not current:
                raise ValueError("changed policy requires a new declared identity")
        target = scheduler_plan(prefill_atom, decode_atom)
        impact = change_plan(self.atom_plan, target)
        providers = {prefill_atom.id: lambda _: Bound(prefill), decode_atom.id: lambda _: Bound(decode)}
        replacements = {key: providers[key] for key in impact["changed_atoms"] if key in providers}
        self._changing_policy = True
        try:
            result = self.atoms.apply(
                target, base_identity=base_identity, replacements=replacements, quiesce=quiesce,
                verify=lambda values: verify(values["sched.prefill@1"], values["sched.decode@1"]),
                before_commit=self.block_manager.invalidate_idle_prefixes,
            )
            if result["action"] != "no_change":
                self.atom_plan = self.atoms.plan
                self.prefill_policy = self.atoms.get("sched.prefill@1")
                self.decode_policy = self.atoms.get("sched.decode@1")
                result["action"] = "empty_policy_rebind"
            return result
        finally:
            self._changing_policy = False
            if not self.atoms.ready:
                self.policy_failed = True
            else:
                self.atom_plan = self.atoms.plan
                self.prefill_policy = self.atoms.get("sched.prefill@1")
                self.decode_policy = self.atoms.get("sched.decode@1")

    def is_finished(self):
        return self.request_state.empty()

    def add(self, seq: Sequence):
        self.atoms._check_owner()
        if self._changing_policy or not self.atoms.ready or self.policy_failed:
            raise RuntimeError("scheduler admission is closed")
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        self.atoms._check_owner()
        if self._changing_policy or not self.atoms.ready:
            raise RuntimeError("scheduler admission is closed during policy change")
        if self.policy_failed:
            raise RuntimeError("scheduler policy failed; discard candidate and restart")
        scheduled_seqs = []
        num_batched_tokens = 0

        admissions = []
        for seq, cached in self.block_manager.preview_admissions(self.waiting):
            # A partially prefilled request already owns its slot, even when a
            # live limit reduction temporarily leaves more owners than slots.
            if cached is not None and len(self.running) + len(admissions) >= self.max_num_seqs:
                break
            remaining = self.max_num_batched_tokens - num_batched_tokens
            num_tokens = seq.num_tokens - (seq.num_cached_tokens if cached is None else cached * self.block_size)
            try:
                amount = checked_admission(self.prefill_policy, PrefillSnapshot(remaining, num_tokens, len(admissions)))
            except Exception:
                self.policy_failed = True
                raise
            if amount == 0:
                break
            admissions.append((seq, cached, amount))
            num_batched_tokens += amount
            if amount < num_tokens or amount == remaining or len(admissions) == self.max_num_seqs:
                break

        for seq, cached, amount in admissions:
            if cached is not None:
                self.block_manager.allocate(seq, cached)
            seq.num_scheduled_tokens = amount
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # Validate the whole decode batch before touching queues or KV. A shared
        # page gives us capacity only when the last planned owner releases it.
        remaining = list(self.running)
        victims, released = [], {}
        free = len(self.block_manager.free_block_ids)
        while remaining and len(scheduled_seqs) < min(self.max_num_seqs, self.max_num_batched_tokens):
            seq = self._select(remaining)
            remaining.remove(seq)
            needed = max(0, seq.num_blocks - len(seq.block_table))
            while free < needed and remaining:
                victim = self._select(remaining, preempt=True)
                remaining.remove(victim)
                victims.append(victim)
                for page in victim.block_table:
                    released[page] = released.get(page, 0) + 1
                    if released[page] == self.block_manager.blocks[page].ref_count:
                        free += 1
            if free < needed:
                victims.append(seq)
                break
            free -= needed
            scheduled_seqs.append(seq)
        if not scheduled_seqs:
            raise RuntimeError("insufficient KV capacity for decode")
        for victim in victims:
            self.preempt(victim)
        for seq in scheduled_seqs:
            seq.num_scheduled_tokens = 1
            seq.is_prefill = False
            self.block_manager.may_append(seq)
        self.running.clear()
        self.running.extend(scheduled_seqs)
        self.running.extend(remaining)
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

    def cancel(self, seq: Sequence):
        self.atoms._check_owner()
        if seq.is_finished:
            return
        queue = self.waiting if seq.status == SequenceStatus.WAITING else self.running
        queue.remove(seq)
        self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.FINISHED

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        self.atoms._check_owner()
        if self._changing_policy:
            raise RuntimeError("scheduler admission is closed during policy change")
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
