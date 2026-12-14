<p align="left">
  <img src="assets/nanoxpu-banner-v2.png" width="100%" alt="Nano-XPU">
</p>

**Nano-XPU** is a lightweight LLM inference runtime built on [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm).
Engineers and coding agents can trace component dependencies, change an implementation,
and verify it against an independent baseline. First-party production code is capped at 12,000 lines.

[Guide](docs/guide.md) · [Agent instructions](AGENTS.md) · [RFCs](docs/rfcs/README.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE)

## QUICKSTART

- **Manual setup** · [Run Qwen3 locally and send a chat request](examples/server.md#qwen3-cpu-启动与请求)
- **Docker image** · Image and launch instructions planned for a future release.

## Architecture

The planner builds the deployment topology. The Router directs requests, and the Scheduler
manages admission and KV allocation at each step. Versioned Atom contracts connect these
components to their dependencies at startup.

![Host, Scheduler, CUDA Worker and injected PD Stage composition](docs/rfcs/images/agent-native-runtime-scopes.svg)

[Atom Core](docs/rfcs/0003-agent-native-evolution.md) · [Evolution workflow](docs/rfcs/images/agent-native-nanoxpu-evolution-loop.svg) · [GQA experiment](docs/guide.md#cpu-feedback)

## Validation

Linux CI at `7921c46` passed **738 CPU tests** and checked Qwen3-0.6B token output,
crash recovery, and HTTP streaming through the Router. [CI run](https://github.com/yangjingo/nano-xpu/actions/runs/49230472637) · [Reproduce the checks](docs/guide.md#验证)

## Roadmap

Planned Atom backends target NVIDIA and AMD GPUs and Huawei Ascend 910B and 910C NPUs.
Each requires hardware validation. Other work covers coding-agent trials and disaggregated serving.
[Roadmap and acceptance criteria](docs/guide.md#路线图)

## Related work

- [RSInfer](https://github.com/open-agent-infra/RSInfer) informed the Atom Core’s unit contracts and lifecycle design.
- [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) pairs multi-agent optimization with a hot-swappable inference runtime.
- [InferRSI](https://github.com/InferMatrixLab/InferRSI) compares agent-generated changes against a baseline and checks output quality.
