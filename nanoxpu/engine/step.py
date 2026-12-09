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
