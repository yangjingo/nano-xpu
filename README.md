<p align="left">
<img width="100%" src="assets/nanoxpu-banner-v2.png" alt="Nano-XPU — lightweight LLM inference runtime">
</p>

# Nano-XPU

**Agent-Native. Under 12K Lines (design budget). Built to Evolve.**

Nano-XPU is a lightweight LLM inference runtime forked from
[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), designed to make
inference systems easy for agents and humans to understand, modify, verify,
and continuously improve.

Our design priorities are Agent First, Keep It Nano (a hard target of at most
12,000 lines of first-party production code), Easy by Default, and Vendor over
Reinvention. PD, EPD, AFD and heterogeneous hardware are research scenarios
for validating architectural evolvability. The target and proposed verification
gates are described in [RFC-0003](docs/rfcs/0003-agent-native-evolution.md); the fixed candidate `9788856` was audited at 6,607 nonblank first-party production/build/config lines.

Two follow-on design proposals exercise the shared Atom Core after its
acceptance gates: [KV Data Plane](docs/rfcs/0004-composable-kv-data-plane.md) (Mooncake / NIXL /
MFlashKV) and [Execution Plane](docs/rfcs/0005-composable-execution-plane.md) (DeepInfer-inspired
GPU/NPU vendor operators). Both are proposals, not shipped features.

> 🚧 Cross-vendor / cross-generation disaggregation (PD · EPD · AFD) is on the
> roadmap, not yet implemented. The current release ships the nano-vllm
> inference base. See [Roadmap](#roadmap).

## Key Features

Available today (inherited and extended from nano-vllm):

- 🚀 **Fast offline inference** — comparable inference speed to vLLM
- 📖 **Readable codebase** — explicit atom ownership with a 12K first-party code budget
- ⚡ **Optimization suite** — prefix caching, tensor parallelism, chunked
  prefill, torch compilation, and CUDA graph
- 🧱 **Plug-in model backends** — Qwen3 supported out of the box

## Installation

```bash
pip install 'nano-xpu[cuda] @ git+https://github.com/yangjingo/nano-xpu.git'
```

The Python package is `nanoxpu`; the distribution and CLI are `nano-xpu`.
For existing installations, see the [package migration steps](docs/deployment.md).

## CPU quick start

Use Python 3.12 and a CPU build of PyTorch. Install from this checkout.

```bash
python -m pip install -r .github/ci/requirements.txt
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
python -m pip install -r tests/requirements-real-cpu.txt
python -m pip install --no-deps --no-build-isolation -e .
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir ./qwen-cpu
OMP_NUM_THREADS=4 nano-xpu generate ./qwen-cpu "The capital of France is" --max-tokens 8
```

On Linux with a clean editable checkout and the [pinned Router](.github/ci/build_router.py)
on PATH (including its adjacent `.source.json` receipt), start a local Router
and CPU Worker without YAML or SSH:

```bash
nano-xpu serve ./qwen-cpu --device cpu --detach
curl --noproxy '*' -sS --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-cpu","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":8}'
nano-xpu serve down --name qwen-cpu
```

Use `--router-bin /absolute/path/to/vllm-router` if the Router is not on PATH.
Local defaults are FP32 eager, one sequence, a 512-token context and 8 KV blocks.
For other settings use the [CPU deployment profile](examples/deploy.md#qwen3-cpu-合部部署).
See the [serve and curl example](examples/server.md#qwen3-cpu-启动与请求) for both modes.
See [CPU acceptance](docs/testing.md#real-qwen3-cpu-acceptance) for CI evidence.
For direct single-rank worker access, see the [streaming curl request](examples/server.md#本机流式请求).

## Model Download

To download model weights manually:

```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py`. The API mirrors vLLM's interface with minor differences in
`LLM.generate`:

```python
from nanoxpu import LLM, SamplingParams

llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-XPU."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for the benchmark script.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: randomly sampled between 100–1024 tokens
- Output Length: randomly sampled between 100–1024 tokens

**Performance Results:**

| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|------------------|---------------|----------|-----------------------|
| vLLM             | 133,966       | 98.37    | 1361.84               |
| Nano-XPU         | 133,966       | 93.41    | 1434.13               |

## Repository evolution

Stage a reviewed Git commit, compare dependency impact, verify a candidate in
disposable source trees, and activate a prepared deployment with a durable
commit/abort decision. Run `nano-xpu evolve --help` for commands and see
[RFC-0003 §4.12](docs/rfcs/0003-agent-native-evolution.md) for prerequisites and
recovery. Whole-repository changes use a verified cold rollout, not arbitrary
in-process module reload. Use `nano-xpu evolve distribute` to materialize the verified Git bundle on
nodes with the updated helper; configure the matching trusted runtime environment
and launcher before rollout. See [RFC-0003 §4.13](docs/rfcs/0003-agent-native-evolution.md). Device gates remain independent.

## Inspect implemented atoms

```bash
nano-xpu inspect atoms
nano-xpu inspect contracts --scope worker/graph/tp2 --unit cuda_graph
nano-xpu inspect inventory
```

These CPU-safe commands report composition plans, source ownership and contract
dependencies. Omit both filters from `inspect contracts` to enumerate all scopes.
Each entry includes the literal manifest, direct consumers, and conservative
source impact with required tests. Shared files can affect multiple units.
`registered_replacement` describes changing one trusted implementation without
changing its interface. It does not authorize reuse of a running instance.
See the [CPU replacement and recovery checks](docs/testing.md#cpu-p0).
See [R5 recovery and acceptance](docs/testing.md#r5-acceptance) for the
generation and admission checks required before a cold rollout. Use
`nano-xpu inspect manifest PLAN.json --base BASE.json --changed-file PATH`
for offline source-aware change analysis. The local `LLM.inspect_atoms()`
method reports actual host/scheduler/local-worker binding states. See
[RFC-0003 §4.11](docs/rfcs/0003-agent-native-evolution.md) for local source
staging, empty-runtime apply and verified restart. `nano-xpu inspect change INSTANCE`
reports the durable decision and restart identity. TP collective-bearing changes
require a verified full group restart, not online graph recapture. It is not a device
readiness check or a claim that all runtime components are replaceable.

## Roadmap

Nano-XPU prioritizes agent-friendly, verifiable evolution. The proposed
evolution track introduces explicit component contracts, structured inspection,
independent experiments, a code-budget gate, and hardware-specific Vendor
extensions. The following architecture and hardware research directions remain
**planned** (not yet implemented) and welcome contributions:

- **Cross-vendor acceleration** — coordinate NVIDIA GPUs, Ascend NPUs, and other
  AI accelerators within one inference pipeline.
- **Cross-generation resource reuse** — place each inference stage on the
  hardware generation best suited to its compute, memory, and bandwidth
  characteristics.
- **Stage-disaggregated serving** — Prefill–Decode (PD), Encode–Prefill–Decode
  (EPD), and Attention–FFN (AFD) disaggregation.
- **Unified data exchange** — standardize KV cache, multimodal embedding,
  activation, and routing-metadata exchange across heterogeneous backends.
- **Lightweight & hackable** — preserve nano-vllm's compact architecture for
  research, debugging, and rapid backend development.

For the full stage-by-stage plan — including the Ascend-first PD path
(A2 → A3 → cross-generation → cross-vendor) and the Week 1 milestones — see
**[docs/roadmap.md](docs/roadmap.md)**.

The serving plan is **[RFC-0001: `nano-xpu serve`, model splitting, and CPU-first
validation](docs/rfcs/0001-serve-qwen-colocated.md)**. The
[real Qwen3 CPU verification](docs/testing.md#real-qwen3-cpu-acceptance)
uses an explicit CPU Worker, not an automatic fallback from CUDA.
CUDA and multi-GPU TP serving still require separate hardware validation.

For cluster deployments, prepare the profile and hosts as described in the
[deployment guide](docs/deployment.md), save the YAML blocks from the
[deployment examples](examples/deploy.md) into your working directory, then use:

```bash
nano-xpu serve plan -f ./cluster-colocated.yaml
nano-xpu serve -f ./cluster-colocated.yaml --detach
nano-xpu serve status --name qwen-colocated
nano-xpu serve logs --name qwen-colocated
nano-xpu serve down --name qwen-colocated
```

`serve MODEL --device cpu` is the single-host shortcut. Do not combine it
with `-f`. The old `deploy` command stays retired and `_worker` is internal.

For new proposals, use the [RFC template](.github/ISSUE_TEMPLATE/rfc.md) and
the [RFC writing guide and index](docs/rfcs/README.md).
For bug reports, feature requests, and pull requests, see the
[Issue and PR templates](.github/README.md).

See [Contributing](CONTRIBUTING.md) and [CPU CI](docs/ci.md) for local checks,
the CI scope, and GitHub setup instructions.

## Acknowledgements

Nano-XPU is built upon [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
by [@GeeeekExplorer](https://github.com/GeeeekExplorer). Full credit for the
core inference engine goes to the nano-vllm project.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yangjingo/nano-xpu&type=Date)](https://www.star-history.com/#yangjingo/nano-xpu&Date)

## License

[MIT](LICENSE)

### Atom architecture audit

`nano-xpu inspect inventory` classifies every package Python source into declared atom ownership or a stable framework/contract boundary. It fails on unclassified, stale or overlapping paths. This is not device or hot-reload acceptance. The shared owner-local transaction requires verified quiescence; full distributed apply remains gated. See [RFC-0003 §4.9](docs/rfcs/0003-agent-native-evolution.md).
