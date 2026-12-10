from dataclasses import dataclass
from typing import Protocol

from nanoxpu.server.config import ServerConfig
from nanoxpu.server.schema import ChatRequest


class InvalidRequest(ValueError):
    """Rejected before any engine generation state is modified."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    kv_transfer_params: dict | None = None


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
            cpu_kv_blocks=config.cpu_kv_blocks,
        )
        from nanoxpu.server.metadata import Capabilities, Fingerprints, model_fingerprints
        self.capabilities = Capabilities(fingerprints=Fingerprints(**model_fingerprints(config.model)))

    def complete(self, request):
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
        params = SamplingParams(temperature=request.temperature, max_tokens=request.max_tokens)
        output = self.llm.generate([tokens], params, use_tqdm=False)[0]
        generated = output["token_ids"]
        reason = "stop" if generated[-1] == self.llm.tokenizer.eos_token_id else "length"
        text = self.llm.tokenizer.decode(generated, skip_special_tokens=True)
        return Completion(text, len(tokens), len(generated), reason)

    def apply_worker_atoms(self, target, *, base_identity, verify):
        if self.llm is None:
            raise RuntimeError("engine not initialized")
        return self.llm.apply_worker_atoms(target, base_identity=base_identity, verify=verify)

    def apply_host_atoms(self, target, *, base_identity, verify):
        return self.llm.apply_host_atoms(target, base_identity=base_identity, verify=verify)

    def apply_scheduler_profile(self, profile, *, base_identity):
        return self.llm.apply_scheduler_profile(profile, base_identity=base_identity)

    def inspect_atoms(self):
        return self.llm.inspect_atoms()

    def apply_healthy(self):
        return self.llm is not None and self.llm.apply_healthy()

    def close(self):
        if self.llm is not None:
            self.llm.exit()
            self.llm = None
