"""Local generation through the production LLM host."""
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nano-xpu generate")
    parser.add_argument("model", help="Local safetensors checkpoint")
    parser.add_argument("prompt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

    from nanoxpu import LLM, SamplingParams
    llm = LLM(args.model, device=args.device, max_num_seqs=1, max_num_batched_tokens=256,
              max_model_len=4096, enforce_eager=True)
    try:
        tokens = llm.tokenizer.encode(args.prompt)
        if not tokens or len(tokens) + args.max_tokens > llm.model_runner.config.max_model_len:
            parser.error("prompt plus max_tokens must fit the model context")
        params = SamplingParams(temperature=0, max_tokens=args.max_tokens)
        result, = llm.generate([tokens], params, use_tqdm=False)
        print(json.dumps(result, ensure_ascii=True))
    finally:
        llm.exit()
