from dataclasses import dataclass
from typing import Protocol

from nanoxpu.server.config import ServerConfig
from nanoxpu.server.schema import ChatRequest


class InvalidRequest(ValueError):
    """Rejected before any engine generation state is modified."""


class EndedByChange(RuntimeError):
    """A request was stopped at a fenced step boundary for a trusted change."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    kv_transfer_params: dict | None = None


@dataclass(frozen=True)
class CompletionDelta:
    text: str = ""
    finish_reason: str | None = None


class Engine(Protocol):
    def start(self) -> None: ...
    def complete(self, request: ChatRequest) -> Completion: ...
    def close(self) -> None: ...


class NanoEngine:
    """Serve a colocated Nano-XPU CPU or CUDA engine."""

    def __init__(self, config: ServerConfig):
        self.config = config
        self.llm = None
        self.capabilities = None

    def start(self):
        if self.config.role != "colocated":
            raise RuntimeError("Production P/D requires a validated device connector; no simulated fallback is provided")
        import torch
        if self.config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("selected device requires CUDA, which is unavailable")
        from transformers import AutoConfig
        from nanoxpu import LLM

        config = self.config
        hf_config = AutoConfig.from_pretrained(config.model, local_files_only=True)
        if hf_config.model_type not in (("qwen2", "qwen3") if config.device == "cpu" else ("qwen3",)):
            raise ValueError("unsupported model for selected device")
        if config.max_model_len > hf_config.max_position_embeddings:
            raise ValueError("max_model_len exceeds the model context limit")
        if config.device == "cuda" and torch.cuda.device_count() < config.tensor_parallel_size:
            raise ValueError("not enough visible CUDA devices for tensor_parallel_size")
        for name in ("num_attention_heads", "num_key_value_heads", "hidden_size", "intermediate_size", "vocab_size"):
            if getattr(hf_config, name) % config.tensor_parallel_size:
                raise ValueError(f"model {name} must be divisible by tensor_parallel_size")
        self.llm = LLM(
            config.model,
            tensor_parallel_size=config.tensor_parallel_size,
            distributed_port=config.distributed_port,
            instance_id=config.instance_id,
            engine_generation=config.engine_generation,
            max_model_len=config.max_model_len,
            max_num_batched_tokens=config.max_num_batched_tokens,
            max_num_seqs=config.max_num_seqs,
            gpu_memory_utilization=config.gpu_memory_utilization,
            enforce_eager=config.enforce_eager,
            scheduler_policy=config.scheduler_policy,
            device=config.device,
            cpu_kv_blocks=config.cpu_kv_blocks, track_trial=config.track_trial,
        )
        from nanoxpu.server.metadata import Capabilities, Fingerprints, model_fingerprints
        fingerprints = self.llm.trial_record()["inputs"]["model"] if config.track_trial else model_fingerprints(config.model)
        self.capabilities = Capabilities(fingerprints=Fingerprints(**fingerprints))

    def prepare_request(self, request):
        from nanoxpu import SamplingParams

        tokens = self.llm.tokenizer.apply_chat_template(
            [message.model_dump() for message in request.messages],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        if not tokens:
            raise InvalidRequest("chat template produced an empty prompt")
        total = len(tokens) + request.max_tokens
        if total > self.config.max_model_len:
            raise InvalidRequest("prompt plus max_tokens exceeds max_model_len")
        blocks = self.llm.scheduler.block_manager
        required_blocks = (total + blocks.block_size - 1) // blocks.block_size
        if required_blocks > len(blocks.blocks):
            raise InvalidRequest("request exceeds total KV cache block capacity")
        return tokens, SamplingParams(temperature=request.temperature, max_tokens=request.max_tokens)

    def finish_reason(self, token_id):
        return "stop" if token_id == self.llm.tokenizer.eos_token_id else "length"

    def complete(self, request):
        tokens, params = self.prepare_request(request)
        output = self.llm.generate([tokens], params, use_tqdm=False)[0]
        generated = output["token_ids"]
        text = self.llm.tokenizer.decode(generated, skip_special_tokens=True)
        return Completion(text, len(tokens), len(generated), self.finish_reason(generated[-1]))

    def complete_abortable(self, request, stop):
        tokens, params = self.prepare_request(request)
        llm = self.llm
        if stop.is_set():
            raise EndedByChange("ended by change")
        seq = llm.add_request(tokens, params)
        while not seq.is_finished:
            if stop.is_set():
                llm.abort_request(seq)
                raise EndedByChange("ended by change")
            llm.step()
        generated = seq.completion_token_ids
        text = llm.tokenizer.decode(generated, skip_special_tokens=True)
        return Completion(text, len(tokens), len(generated), self.finish_reason(generated[-1]))

    def stream(self, request):
        from tokenizers.decoders import DecodeStream

        tokens, params = self.prepare_request(request)
        decoder = DecodeStream(skip_special_tokens=True)
        return self._stream(tokens, params, decoder)

    def _stream(self, tokens, params, decoder):
        llm = self.llm
        tokenizer = llm.tokenizer
        seq = llm.add_request(tokens, params)
        parts = []
        try:
            while not seq.is_finished:
                previous = seq.num_completion_tokens
                llm.step()
                # Incomplete prefill chunks can advance KV without sampling a token.
                text = (decoder.step(tokenizer.backend_tokenizer, seq.last_token)
                        if seq.num_completion_tokens > previous else None)
                if text:
                    parts.append(text)
                yield CompletionDelta(text or "")
            # DecodeStream holds incomplete UTF-8 bytes. Flush using the full decode
            # so cancellation aside, max_tokens truncation matches the JSON result.
            text = tokenizer.decode(seq.completion_token_ids, skip_special_tokens=True)
            sent = "".join(parts)
            if not text.startswith(sent):
                raise RuntimeError("streaming decoder returned a different text prefix")
            yield CompletionDelta(text[len(sent):], self.finish_reason(seq.last_token))
        finally:
            if not seq.is_finished:
                llm.abort_request(seq)

    def plan_worker_change(self, target, base_identity):
        return self.llm.model_runner.plan_change(target, base_identity)

    def apply_worker_atoms(self, target, *, base_identity, verify, base_epoch=None):
        if self.llm is None:
            raise RuntimeError("engine not initialized")
        return self.llm.apply_worker_atoms(target, base_identity=base_identity, verify=verify, base_epoch=base_epoch)

    def apply_host_atoms(self, target, *, base_identity, verify):
        return self.llm.apply_host_atoms(target, base_identity=base_identity, verify=verify)

    def apply_scheduler_profile(self, profile, *, base_identity):
        return self.llm.apply_scheduler_profile(profile, base_identity=base_identity)

    def inspect_atoms(self):
        snapshot = self.llm.inspect_atoms()
        if self.config.track_trial:
            from nanoxpu.trial import trial_record
            snapshot["trial"] = trial_record(self.llm, snapshot)
        return snapshot

    def apply_healthy(self):
        return self.llm is not None and self.llm.apply_healthy()

    def close(self):
        if self.llm is not None:
            self.llm.exit()
            self.llm = None
