"""Host-side step coordination. Worker and scheduler own their resources."""
from nanoxpu.atoms import ServiceRef


class HostStep:
    def __init__(self, scheduler, runner):
        self.scheduler, self.runner = scheduler, runner

    def run(self):
        # Resolve both handles before allowing either owner to mutate its state.
        scheduler = self.scheduler.get() if isinstance(self.scheduler, ServiceRef) else self.scheduler
        runner = self.runner.get() if isinstance(self.runner, ServiceRef) else self.runner
        step = scheduler.step_epoch.next()
        seqs, is_prefill = scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = runner.call("run", seqs, is_prefill, step)
        scheduler.complete_step(step, seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens
