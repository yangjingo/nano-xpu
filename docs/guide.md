# Nano-XPU 使用与验证指南

[部署](#部署) · [验证](#验证) · [路线图](#路线图) · [CI 与 Runner](ci.md)

## 部署

| 场景 | 从这里开始 |
| --- | --- |
| 单机 Linux | [准备 Qwen3 权重、启动服务并发送请求](../examples/server.md#qwen3-cpu-启动与请求)。单机命令使用本地进程，Router 和 Worker 只监听 `127.0.0.1`。 |
| YAML 与 SSH | 按[配置示例](../examples/deploy.md)填写节点、路径和版本。先用 `nano-xpu serve plan -f cluster.yaml` 离线检查，再用 `nano-xpu serve -f cluster.yaml` 启动合部服务。 |
| P/D 分离 | 当前可[规划拓扑](../examples/deploy.md#pd-部署)。生产 P/D 启动和设备传输仍待[独立验收](rfcs/0002-router-oneclick-pd.md)。 |

### 主机与版本前提

使用干净的 Git checkout 可编辑安装，执行 `nano-xpu runtime-info` 核对导入路径和提交。
[固定版本 Router](../.github/ci/build_router.py) 需要相邻的 `.source.json`。单机入口依次查找
`--router-bin`、`NANO_XPU_ROUTER_BIN` 和 `PATH`。

使用 SSH 时，预先配置非交互登录和主机密钥。各节点的 Worker 与 helper 应从同一份源码导入，
版本与 `runtime.expected_nano_xpu_revision` 一致。控制器在启动 Router 前核对 Worker 的模型指纹与代次。

**停机与恢复**　沿用同一部署名和状态目录。单机示例先运行 `nano-xpu serve status --name qwen-cpu`，
按需运行 `nano-xpu serve logs --name qwen-cpu`，再用 `nano-xpu serve down --name qwen-cpu` 停止整组服务。
节点失联或身份核对失败时保留账本，恢复连通并核实归属后重试。升级或回退前先停机。

## 验证

[基础回归与 Linux 集成](ci.md#本地复现) · [测试目录](../tests/README.md) · [CPU 结果](#cpu-p0-results) · [NVIDIA 验收](#nvidia-qwen3-验收)

<a id="real-qwen3-cpu-acceptance"></a>

### Qwen3 CPU 复验

在仓库根目录按[环境准备](../examples/server.md#准备依赖和权重)安装依赖，下载固定版本的 Qwen3-0.6B。
权重 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。

```bash
export MODEL="$PWD/qwen-cpu"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m tests.manual.real_cpu "$MODEL" --report real-cpu.json --reference-output hf-reference.json
```

查看 `real-cpu.json` 中的组件调用、排空、接管与独立冷验结果。脚本逐 token 对照 Hugging Face 参考，
再故意改错长输入的最后一个期望 token。复验必须拒绝错误参考，并保留原成功收据。

<a id="cpu-feedback"></a>

### CPU GQA 两轮实验

沿用上面的环境和 `hf-reference.json`，选择尚未创建的输出目录。

```bash
nano-xpu evolve campaign "$MODEL" --reference hf-reference.json --output feedback-trials \
  --proposer tests/manual/cpu_feedback.py --rounds 2
```

[固定脚本](../tests/manual/cpu_feedback.py) 首轮注入 prefill 错误。检查 `trials.json` 中的
`rejected` 与 `baseline_verified=true`。第二轮根据反馈提交单页读取实现，独立进程验证通过后才写入
`selection.json`。配置对照和其他 GQA 候选的命令见 [CPU CI 脚本](../.github/ci/real_cpu.sh)。

<a id="cpu-p0"></a>
<a id="r5-acceptance"></a>
<a id="r5-draincolocated"></a>

### 变更、排空与接管

用 `nano-xpu inspect contracts --scope worker/cpu/tp1 --unit cpu_gqa` 查看共享文件影响和单个实现的替换条件。
运行时须另行核对实例、代次、执行步和空载状态。仓库变更默认经验证后冷重启。[Atom Core 设计](rfcs/0003-agent-native-evolution.md)

| 检查 | 通过条件 |
| --- | --- |
| [调度](../tests/engine/test_atom_scheduler.py)与[契约](../tests/test_component_matrix.py) | 无效的 prefill 决策终止该候选，队列和 KV 引用保持一致。127 个契约位置用模拟资源检查替换、重启与清理。 |
| [本地排空](../tests/manual/cpu_drain.py) | 忙时默认拒绝。等待允许旧请求完成，协作中止在执行步边界处理。超时保留资源所有权，直到确认在途工作结束。 |
| [部署排空](../tests/deployment/test_evolution.py) | 逐份核对实例、代次和排空回执。缺失、超时或不匹配时保留原组与账本。 |
| [崩溃接管](../tests/manual/real_cpu.py) | 确认旧组退出，核对线程数、KV 容量与计划。Commit 恢复候选，Abort 或未决定时恢复基线。独立验证通过后才能恢复服务。 |
| [注入式 P/D](../tests/engine/test_stage_engine.py) | 用 CPU 数组检查 KV 可见性、租约和隔离。设备 DMA、NIXL 传输与跨机恢复需单独验证。 |

<a id="cpu-p0-results"></a>

### 单机 Linux 验收结果

| 固定提交 | 结果 |
| --- | --- |
| [`d6bf643` · CI #205](https://github.com/yangjingo/nano-xpu/actions/runs/49203366735) | 738 项 CPU 回归、8 个 Worker 组件探针、3 个崩溃点、19 项 Router/SSH 集成及 2 种真实模型启动方式通过。 |
| [`7921c46` · CI](https://github.com/yangjingo/nano-xpu/actions/runs/49230472637) | 738 项 CPU 回归通过。真实模型任务确认 `wrong_token_rejected: true`。第一方生产代码为 11,056 / 12,000 非空行。 |

### NVIDIA Qwen3 验收

Linux 真机需准备 CUDA PyTorch、NCCL、Triton、FlashAttention、`server` 和 `deploy` 依赖，
以及 `curl` 和 `nvidia-smi`。以下四项均需独立实测。

#### CUDA RSI 验收顺序

```bash
export MODEL=/models/Qwen3-0.6B
CUDA_VISIBLE_DEVICES=0 python -m nanoxpu doctor --device cuda
CUDA_VISIBLE_DEVICES=0 python -m tests.manual.nvidia_acceptance "$MODEL" --output artifacts/rsi-eager
CUDA_VISIBLE_DEVICES=0 python -m tests.manual.nvidia_acceptance "$MODEL" --graph --output artifacts/rsi-graph
CUDA_VISIBLE_DEVICES=0,1 python -m tests.manual.nvidia_acceptance "$MODEL" --tp 2 --block-size 512 --output artifacts/rsi-tp2
CUDA_VISIBLE_DEVICES=0,1 python -m tests.manual.nvidia_acceptance "$MODEL" --tp 2 --graph --block-size 512 --output artifacts/rsi-tp2-graph
```

| 次序 | 判定条件 |
| --- | --- |
| 单卡 eager | 空载换 GQA 前后保持同一个权重对象；独立 HF 参考验证 prefill 和 decode。人为拒绝第二个候选后，确认 plan、epoch、KV 容量恢复，重新验证短长文本及 SSE。 |
| 单卡 Graph | 同上，并核对变更后 Graph 实例已重建，用候选和回滚后的实现重跑生成。 |
| 双卡 eager / Graph | 两个 rank 启动成功，直接推理使用 512-token KV 页，长输入跨过 512-token 页边界。核对 HF token、每个 prefill chunk 的实际长度、重复请求省去的完整页数。HTTP Worker 使用其默认页大小。 |
| 公开部署 | 追加 `--cluster-config ./cluster-colocated.yaml`，配置匹配卡数及 Graph 模式，`max_model_len` 至少设为 768。保存 Router curl、down 及日志。 |

每轮在同一提交上使用独立输出目录，保存 `report.json`、Worker 日志、设备与驱动版本。
额外验证 collective 故障、设备挂死、P/D 传输和多机恢复。

### Windows 本地复现

在 Python 3.12 虚拟环境中从仓库根目录运行基础套件。HTTP 接口可用[合成 Worker](../examples/server.md#cpu-服务启动)检查。

```powershell
python -m pip install -r tests/requirements-cpu.txt
python -m pip install --no-deps -e .
python -m pytest -q tests --ignore=tests/integration --strict-markers
```

## 路线图

- **编码 Agent**　R6.4 固定任务、模型与预算，对照有无反馈时的独立通过率。R6.5 扩展到 GQA 之外的组件。
- **Atom 后端**　计划接入 NVIDIA、AMD GPU 和昇腾 910B、910C NPU。各后端分别验证生成结果、资源生命周期和多卡执行。
- **架构解耦**　PD 在阶段间传递 KV，EPD 增加编码器特征交接。AFD 在层内拆分 Attention 和 FFN，可与两种拓扑并用。
- **组合验收**　[数据面](rfcs/0004-composable-kv-data-plane.md)依赖 A0 和原 P/D 验收，[执行面](rfcs/0005-composable-execution-plane.md)依赖 A0 和原 CUDA/Qwen 验收。

## 历史记录

- [阶段验证记录](https://github.com/yangjingo/nano-xpu/blob/7921c46eea26c20c85a010a2da469c93c0e53a5f/docs/testing.md)
- [早期完整版路线图](https://github.com/yangjingo/nano-xpu/blob/7921c46eea26c20c85a010a2da469c93c0e53a5f/docs/roadmap.md)
- [CUDA 耦合审计明细](https://github.com/yangjingo/nano-xpu/blob/7921c46eea26c20c85a010a2da469c93c0e53a5f/docs/cuda-coupling-audit.md)
- [原部署控制说明](https://github.com/yangjingo/nano-xpu/blob/7921c46eea26c20c85a010a2da469c93c0e53a5f/docs/deployment.md)
