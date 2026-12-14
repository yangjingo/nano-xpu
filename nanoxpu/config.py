from __future__ import annotations

import os
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING
from nanoxpu.engine.identity import new_identity, shared_memory_name
from nanoxpu.context import ConfigDecl, ConfigStore

if TYPE_CHECKING:
    from transformers import AutoConfig


# A configured max_num_seqs bounds warmup and serves as the live limit ceiling.
CONFIG_BINDINGS = MappingProxyType({
    "max_num_seqs": ("live", "scheduler"),
    "max_num_seqs_capacity": ("startup", "worker.warmup", "worker.graph"),
    "scheduler_policy": ("plan", "scheduler"),
    "max_num_batched_tokens": ("startup", "worker.warmup", "scheduler"),
    "max_model_len": ("startup", "worker.warmup", "worker.graph"),
    "enforce_eager": ("startup", "worker.graph", "worker.step"),
    "gpu_memory_utilization": ("startup", "worker.physical_kv"),
    "kvcache_block_size": ("startup", "worker.physical_kv", "worker.batch", "worker.graph", "scheduler", "blocks"),
    "distributed_port": ("startup", "worker.collective"),
    "cpu_kv_blocks": ("startup", "worker.physical_kv"),
    "device": ("startup", "worker"),
    "model": ("startup", "worker.model_weights", "host.tokenizer"),
    "tensor_parallel_size": ("startup", "host.workers", "worker"),
})


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    distributed_port: int = 2333
    instance_id: str = field(default_factory=new_identity)
    engine_generation: str = field(default_factory=new_identity)
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    scheduler_policy: str = "fcfs"
    device: str = "cuda"
    cpu_kv_blocks: int = 16

    def __post_init__(self):
        from transformers import AutoConfig

        if self.scheduler_policy not in ("fcfs", "greedy"):
            raise ValueError("unknown scheduler profile")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("unsupported device")
        if self.device == "cpu":
            if self.tensor_parallel_size != 1 or self.cpu_kv_blocks < 1:
                raise ValueError("CPU requires TP=1 and positive cpu_kv_blocks")
            self.enforce_eager = True
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        shared_memory_name(self.instance_id, self.engine_generation)
        self.hf_config = AutoConfig.from_pretrained(self.model)
        if self.device == "cpu" and self.hf_config.model_type not in ("qwen2", "qwen3"):
            raise ValueError("CPU supports full-attention Qwen2 and Qwen3 models")
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)


def scheduler_declarations(config):
    return (
        ConfigDecl("max_num_seqs", "scheduler", int, config.max_num_seqs, "live", ("scheduler",),
                   validator=lambda value: 1 <= value <= config.max_num_seqs),
        ConfigDecl("scheduler_policy", "scheduler", str, getattr(config, "scheduler_policy", "fcfs"), "plan", ("scheduler",),
                   validator=lambda value: value in ("fcfs", "greedy")),
        ConfigDecl("max_num_batched_tokens", "scheduler", int, config.max_num_batched_tokens, "startup",
                   ("scheduler", "warmup"), validator=lambda value: value > 0),
        ConfigDecl("kvcache_block_size", "physical_kv", int, config.kvcache_block_size, "startup",
                   ("physical_kv", "batch", "cuda_graph", "scheduler", "blocks"), validator=lambda value: value > 0),
    )


def config_declarations(config):
    return scheduler_declarations(config) + (
        ConfigDecl("max_num_seqs_capacity", "warmup", int, config.max_num_seqs, "startup",
                   ("warmup", "cuda_graph"), validator=lambda value: value > 0),
        ConfigDecl("max_model_len", "model_weights", int, config.max_model_len, "startup",
                   ("warmup", "cuda_graph"), validator=lambda value: value > 0),
        ConfigDecl("enforce_eager", "step", bool, config.enforce_eager, "startup", ("cuda_graph", "step")),
        ConfigDecl("gpu_memory_utilization", "physical_kv", float, config.gpu_memory_utilization, "startup",
                   ("physical_kv",), validator=lambda value: 0 < value < 1),
        ConfigDecl("distributed_port", "collective", int, config.distributed_port, "startup",
                   ("cuda_platform", "tp_channel"), validator=lambda value: 1 <= value <= 65535),
        ConfigDecl("cpu_kv_blocks", "physical_kv", int, config.cpu_kv_blocks, "startup",
                   ("physical_kv",), validator=lambda value: value > 0),
        ConfigDecl("device", config.device + "_device", str, config.device, "startup",
                   ("cpu_device", "cuda_device", "cpu_gqa", "cuda_gqa", "warmup"),
                   validator=lambda value: value in ("cpu", "cuda")),
        ConfigDecl("model", "model_weights", str, config.model, "startup",
                   ("model_weights", "host_tokenizer")),
        ConfigDecl("tensor_parallel_size", "collective", int, config.tensor_parallel_size, "startup",
                   ("collective", "cuda_platform", "tp_channel", "host_workers", "physical_kv"),
                   validator=lambda value: 1 <= value <= 8),
    )


def config_store(config):
    return ConfigStore(config_declarations(config))
