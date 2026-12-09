"""Pure orchestration of a model step; injected execution, metadata and sampling."""


def execute_step(seqs, is_prefill, rank, prepare_prefill, prepare_decode,
                 prepare_sample, run_model, sampler, reset_context):
    try:
        input_ids, positions = prepare_prefill(seqs) if is_prefill else prepare_decode(seqs)
        temperatures = prepare_sample(seqs) if rank == 0 else None
        logits = run_model(input_ids, positions, is_prefill)
        return sampler(logits, temperatures).tolist() if rank == 0 else None
    finally:
        reset_context()


class StepExecutor:
    """Bound step invocation; no registry lookups in the request hot path."""
    def __init__(self, rank, prepare_prefill, prepare_decode, prepare_sample, run_model, sampler, reset_context):
        self.rank = rank
        self.prepare_prefill, self.prepare_decode = prepare_prefill, prepare_decode
        self.prepare_sample, self.run_model = prepare_sample, run_model
        self.sampler, self.reset_context = sampler, reset_context

    def __call__(self, seqs, is_prefill):
        return execute_step(seqs, is_prefill, self.rank, self.prepare_prefill, self.prepare_decode,
                            self.prepare_sample, self.run_model, self.sampler, self.reset_context)
