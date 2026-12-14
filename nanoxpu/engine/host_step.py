"""Host-side step coordination. Worker and scheduler own their resources."""


class HostStep:
    def __init__(self, scheduler, runner):
        self.scheduler, self.runner = scheduler, runner

    def run(self):
        step = self.scheduler.step_epoch.next()
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.runner.call("run", seqs, is_prefill, step)
        self.scheduler.complete_step(step, seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens
