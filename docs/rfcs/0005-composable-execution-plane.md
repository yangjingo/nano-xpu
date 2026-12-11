# RFC-0005：基于 Atom Core 组装 GPU/NPU 高性能 Execution Plane

- 方案状态：草案，待评审。
- 实施状态：新增 Vendor 算子未实现。RFC-0003 已实现现有 GQA、Dense、Pointwise、Collective、FFN、ModelWeights/ModelExecution、Device、Batch、Sampler、Graph 与 Step 的原子组合；A0 仍未通过，DeepInfer GPU/NPU 算子尚未接入。
- 验证状态：源码证据已阅读；未执行实现、CI、真实设备与 Agent 对照实验。
- 作者 / 维护人：根据项目讨论整理；维护人待确认。
- 创建 / 更新日期：2026-12-08。
- 当前核查版本：Nano-XPU `69b7f92b3e5bc37042add731ee172883c5c8e204`；未读取本地未提交工作区。设计依赖本 PR 中 RFC-0003 的修订。
- 关联：[RFC-0003](0003-agent-native-evolution.md)（共同 Atom Gate A0）、[RFC-0004](0004-composable-kv-data-plane.md)（KV 数据面）、[RFC-0001](0001-serve-qwen-colocated.md)（原有设备验收）。
- 反馈对象：维护者；确认算子语义、Vendor 版本和设备矩阵、首批模型、量化与融合边界。

## 1. 摘要

RFC-0003 完成后，Nano-XPU 不以移植 DeepInfer Engine 或为每个设备复制 ModelRunner 为目标，而是将 DeepInfer 使用的外部高性能库作为 Vendor 来源，通过独立的 Platform、Operator、Collective、Strategy、Graph 和 State Atom 组装执行路径。Agent 可替换满足契约的算子或策略并独立验证；模型语义、权重布局和资源所有权保持显式。DeepSeek 特有 MLA/DSA/mHC/MoE 不等价于 Qwen3 Dense 的普通 GQA/MLP，不能强行互换。

## 2. 背景与已核实源码

Nano-XPU 基线 [Attention.forward](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/layers/attention.py) 直接调用 flash_attn_varlen_func、flash_attn_with_kvcache 与 Triton store_kvcache；[Linear](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/layers/linear.py) 直接依赖 torch.distributed 的 rank 与 all_reduce；[RMSNorm](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/layers/layernorm.py) 使用 torch.compile；[ModelRunner](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/engine/model_runner.py) 管理 NCCL、CUDA 设备、显存与 Graph。因此当前尚不具备只改组合清单即可切换 GPU/NPU 的能力。先实现 A0，保持 CUDA 参考路径。

DeepInfer 的固定核查版本为 `68f0edbe7f273b2465303b014a5b763b0d3643df`。其 [README](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/README.md) 声明 SM100 与 Ascend 950（aarch64，CANN 9.3），11 月 28 日更新报告 Ascend 融合 Attention、Mega Gate、Mega-MHC、FP8 einsum、DeepSelect、UDMA EPLB 与 HugePages 等优化；性能结论属于上游作者，不代表 Nano-XPU。其 [build_vendor.sh](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/scripts/build_vendor.sh) 对不同平台构建相应 wheel；[Platform](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/platform.py) 在主仓处理设备、NCCL/HCCL 与环境；[TileLang ops](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/layers/tilelang_ops/ops.py) 按平台选择实现。高性能实现并不全在独立 Vendor 中，例如 [load_paged_kv_cache](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py) 仍包含 NPU 专项 index_batch_size 条件；Nano-XPU 拟将这类选择放在 Strategy Atom。

### 2.1 固定 Vendor 候选来源

下表为 DeepInfer 固定版本 gitlink 对应的提交，不是已完成 Nano-XPU 构建的 lock。

| 库 | DeepInfer vendor gitlink | 语义与限制 |
| --- | --- | --- |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA/tree/bfba1fdfafc28fd9eb9b8e91319033976339940c) | bfba1fdfafc28fd9eb9b8e91319033976339940c | CUDA/ASCEND 构建目标；MLA/sparse 路径需匹配模型与缓存格式 |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf) | 09e7d8e7edfb12b84042526bff814844b2c1dbbf | GPU GEMM、专项融合与量化能力需查接口 |
| [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) | fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7 | NPU GEMM，不能假设与 CUDA 全 API/shape 一致 |
| [DeepEP](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219) | 091d508330867de3e77c00c2c1afda14bb6e1219 | GPU expert dispatch/combine |
| [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend/tree/f5ea3045ba7f5c181b10f804f1eabd572db7b431) | f5ea3045ba7f5c181b10f804f1eabd572db7b431 | NPU expert communication，需真实组验证 |
| [DeepSelect](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13) | e90f113014a2b8ad49082ecc4829c4511b1e9c13 | CUDA/ASCEND 构建；具体选择语义与输入输出按版本核实 |

TileKernels/TileLang 为额外来源，非上述 gitlink；应从实际 requirements 和构建环境锁定，不编造 commit。Ascend build 还调用 build_shmem.sh。所有 Vendor 需核对许可证、wheel ABI、torch/CUDA/CANN、host arch、驱动和目标 SKU；不从模块同名推导能力兼容。

## 3. 目标、非目标与前置

- **目标**：复用共同 Gate A0；实现可组装的 GPU/NPU 执行原子，形成同模型 reference→optimized 的验证路径；支持按能力选取算子、组合融合路径与策略。
- **非目标**：不移植整个 DeepInfer，不把 DeepSeek 模型特有语义塞入 Qwen3，不支持所有设备/shape/quantization，不自研算子库，不直接实现通用线上热加载。
- **约束**：全部第一方生产代码（含 wrapper、binding、strategy、build glue）计入 10K；外部真实独立 Vendor 才排除。先测预算；现有设备 Gate 不变。

## 4. 组装 Execution Plane

![Execution plane atoms](images/execution-plane-atoms.svg)

**Figure 1: Execution plane atom composition.** 同一个模型执行语义消费不同实现；权重、KV、通信、Graph 的生命周期独立声明。图中为目标职责分区，不意味着所有路径都可在运行时互换。

| Atom | kind | provides（拟议） | requires（拟议） |
| --- | --- | --- | --- |
| platform | state | platform@1 | device profile |
| weights | state | weights@1 | model identity, platform |
| attention_gqa | logic | attention.gqa@1 | kv.pool@1, platform, weights |
| gemm_dense | logic | linear.dense@1 | weights, platform |
| norm / rope / activation | logic | 对应模型语义的版本接口 | platform |
| attention_mla_sparse | logic | attention.mla_sparse@1 | 对应模型/latent cache/index state |
| moe_dispatch / combine | logic | moe.route_exchange@1 | communicator, expert layout |
| moe_gemm | logic | moe.experts@1 | expert weights, quant metadata |
| strategy | logic | exec.policy@1 | hardware/model capability snapshot |
| workspace / communicator | state | exec.resource@1 / comm@1 | platform, topology |
| graph_plan | artifact | exec.graph@1 | 已绑定的算子、权重、KV、workspace、comm |

以类型化 Protocol 表达每一类语义；不使用一个通用 `run(op_name, **kwargs)` 吞掉差异。Atom Registry 只在初始化时解析。ModelRunner 按现有 Step 语义调用预绑定实现；不要为每次 kernel launch 增加跨进程或反射层。

### 4.1 先组装普通 Dense，再探索 DeepSeek 专用融合

| 能力 | CUDA 基线/候选 | Ascend 基线/候选 | 进入条件 |
| --- | --- | --- | --- |
| GQA prefill / decode | 当前 FlashAttention | torch_npu 对应推理 attention；专项实现待 spike | Qwen3 shape、mask、page table、数值验收 |
| KV write/gather | 当前 Triton；DeepInfer TileLang 候选 | torch_npu/Triton-Ascend/TileLang 候选 | 对应 RFC-0004 layout；写入可见性 |
| Dense Linear / Norm / RoPE / SiLU | PyTorch 参考与现有路径 | torch_npu/专项库 | FP/BF16 语义、residual、权重格式一致 |
| Quant GEMM | DeepGEMM | DeepGEMM-Ascend | FP8/FP4 格式、scale、packing、对齐、shape 支持 |
| MLA / sparse attention | FlashMLA | FlashMLA ASCEND target | 引入真正支持相应模型的 model adapter 与 KV/state schema |
| MoE dispatch/combine | DeepEP | DeepEP-Ascend | 真实 expert 路由、rank group、buffer、reduce 顺序 |
| mHC / Mega Gate / Mega-MoE | DeepInfer 调用链与外部库候选 | 对应 Ascend 融合实现候选 | 模型语义、组合边界、权重、workspace 与 Graph 明确 |
| Sampling / selection | Reference + DeepSelect 候选 | Reference + native DeepSelect 候选 | 单独定义选择/随机/确定性语义，不将 DeepSelect 当作通用 sampler |

源码依据：[Attention Backend](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/layers/attention_backend.py) 调用 flash_mla_sparse_fwd、flash_mla_with_kvcache 与 fused_norm_rope_attn_rope_cast；[mHC ops](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/models/v4_modules/mhc_ops.py) 使用 DeepGEMM prenorm 和 TileKernels mHC 操作。上述调用用于定位能力，尚未对 Nano-XPU 逐项验证可直接复用。

第一阶段使用 Qwen3 Dense 的 BF16/TP1/eager，先以原 CUDA 路径与 NPU reference 验证 Platform、GQA、Linear、Norm、RoPE、KV 操作，再切换高性能实现。DeepInfer 专用 MLA/DSA、MoE、mHC 的完整测试需要新增受支持模型 adapter；不为演示 Vendor 接入修改 Qwen3 的计算定义。融合 Atom 可覆盖多个语义操作，但必须声明等价边界、输入输出和所有副作用。

### 4.2 一次具体组装：替换 Attention 实现

拟议声明示例（不是当前可用配置）：

```yaml
profile: qwen3-npu-dense-candidate
atoms:
  platform: vendor.ascend.platform
  weights: builtin.weights
  kv_pool: builtin.paged_kv
  attention: vendor.ascend.gqa_reference
  linear: vendor.ascend.dense_linear
  strategy: builtin.conservative
  graph_plan: disabled
```

Agent 先通过 `inspect` 找到 attention.gqa@1 的实现，读契约、输入形状、KV 写入语义和 reference 测试；然后替换为满足相同契约的优化 Atom 并声明 capability（device SKU、dtype、head_dim、GQA ratio、mask、layout、graph-capturable）。Planner 验证组合，输出影响范围；候选通过 operator golden、layer golden、端到端 Qwen、真实设备 benchmark 后提升基线。

如果引入 FlashMLA，需要切换到相应 MLA 模型及缓存契约，变更范围可能涉及模型、weight loader、KVPool、descriptor、Graph 与策略。不能通过同名 attention interface 抹平这些差异。AFD 则将 FFN 放入独立角色；Vendor 融合不能越过 A/F 边界而不修改执行契约。

### 4.3 Vendor 构建与调用合同

参照 DeepInfer 平台专项构建，Nano-XPU 拟采用可审计 vendor lock + 对应平台 wheel/submodule；NVIDIA/Ascend 环境分别安装，避免同名 wheel 混装。禁止隐式下载 latest 或在 import 时编译所有 Vendor；构建信息记录版本、hash、ABI、目标架构、许可证、编译 flag。未安装或不匹配时，doctor/plan 拒绝该候选。Reference 与 fallback 必须是显式选项；禁止设备错误静默降级后仍报告 optimized benchmark。

接口上 Platform 拥有 device/stream/event/memory/collective 生命周期；Operator 接收类型化 TensorSpec、StepContext 与已有资源引用，返回符合契约的输出或受控异步完成句柄；Strategy 只决定合法组合和参数，不能直接释放状态；Graph 按绑定实施失效校验。首版配置启动选择实现，暂不热换 native .so；真正替换已加载扩展或通信组时默认重启相关进程。

### 4.4 状态与派生产物失效规则

| 改动 | 可保留条件 | 需重新验证/重建 |
| --- | --- | --- |
| Chunk/batch 参数 | 现有容量与 shape profile 支持 | Scheduler 回放、Graph bucket 能力 |
| 同语义 GEMM/Attention 实现 | 模型、layout、数值语义和资源 ABI 兼容 | 算子/layer golden；旧 Graph 默认失效；新编译产物 |
| Quant packing / KV layout | 不默认保留 packed weights 或 KV | 新权重/缓存格式、传输兼容；排空 |
| Collective/backend/topology | 仅保留无依赖资源 | 通信组、注册 buffer、collective graph，重启 |
| 设备异常 / OOM | 未知状态不复用 | 停止候选、明确 fence；不能仅凭异常释放仍在使用资源 |

## 5. 与传统 vLLM-Ascend、DeepInfer 的演进区别

[vLLM-Ascend AGENTS.md](https://github.com/vllm-project/vllm-ascend/blob/3126cdba2e755f95344143a91912b54cda505548/AGENTS.md) 明确通过注册、继承、组合和必要 Patch 适配上游；[插件入口](https://github.com/vllm-project/vllm-ascend/blob/3126cdba2e755f95344143a91912b54cda505548/vllm_ascend/__init__.py) 注册 NPUPlatform 及多类连接器。vLLM 的外置插件本身已有明显扩展性，不能把它概括为必须 fork。DeepInfer 的 Vendor 依赖和内部 Platform/TileLang 路径更适合模型硬件协同。Nano-XPU 继承两者的优势，同时增加可被 Agent 查询和独立验证的原子边界。

![Execution evolution comparison](images/execution-evolution-comparison.svg)

**Figure 2: Different integration and evolution boundaries.** 比较典型路径而非断言三个框架必然按固定方式开发。Nano-XPU 尚为设计目标。

| 场景 | vLLM / vLLM-Ascend | DeepInfer | Nano-XPU 目标 |
| --- | --- | --- | --- |
| 新增 NPU 执行路径 | Platform/Worker/ModelRunner/CustomOp 扩展，必要 patch | 同仓平台与模型协同，按设备构建 Vendor | 组装已定义 Platform/Operator/State Atom；缺失语义显式补契约 |
| 接入一个新 GEMM | 注册 custom op/backend，适配上游模型 | 更新 Vendor/wrapper/调用路径 | 增加或替换 linear Atom + capability/golden，Core 调用不变（兼容时） |
| 融合优化 | 适配 compile/graph/模型路径 | 按模型与设备重排融合路径 | 声明 fused atom 的语义覆盖范围及依赖/副作用；组合计划检查 |
| 后续 Agent 搜索 | 现有插件、PR、CI、专项动态更新 | Profiling、设备 benchmark、版本迭代 | 统一 Atom identity、影响范围、可复现回放及独立晋升；实测需要再热更 |

首次新设备和新模型接入仍需要系统工程。原子化的收益假设是减少重复适配和后续实验成本；插件外置并不必然降低总代码量，必须测量所有第一方适配和跨仓依赖。若 Core 为每个新算子不断增加 vendor 分支，则说明边界需要调整。

## 6. 实施拆分

| 任务 | 依赖 | 交付 / Gate |
| --- | --- | --- |
| E5-01 | RFC-0003 A0 | 原 CUDA 执行路径等价，Platform/Operator/State 最小接口 |
| E5-02 | E5-01 | NVIDIA/Ascend Vendor lock、build 与 doctor，真实 wheel import/API smoke |
| E5-03 | E5-01/02 | BF16 Qwen3 GQA/Dense Reference NPU 路径；TP1/eager 设备验收 |
| E5-04 | E5-03 | 选择具有相同语义的优化 Attention/GEMM/KV 操作，逐项 golden |
| E5-05 | E5-04 + model adapter | 独立 MLA/稀疏/量化 spike，明确模型与 KV 契约依赖 |
| E5-06 | E5-02 + model adapter | MoE/DeepEP dispatch-combine 与 expert GEMM，真实多 rank |
| E5-07 | E5-04/05/06 按需 | Graph、融合、workspace 与硬件 Strategy；兼容性/失效验证 |
| E5-08 | T3-08 + runnable baseline | 固定 Agent 任务和反复优化；对照 vLLM/DeepInfer 适配成本 |

E5-05/06 不作为 Qwen3 首版的必要条件。EPD/AFD/跨设备接入依赖 RFC-0003 的相应架构契约及 RFC-0004 的传输验收，不以算子 smoke 替代。

## 7. 验证设计

| Gate | 固定输入与判定 | 状态 |
| --- | --- | --- |
| E-ABI | 固定 wheel、版本、SKU、shape/dtype，unsupported 明确拒绝 | 未执行 |
| E-Operator | Reference vs Vendor：GQA/Linear/KV、边界 shape/mask、NaN/Inf；预先定义容差 | 未执行 |
| E-Layer | 固定权重/输入；残差、RoPE、KV 状态和 logits 一致性 | 未执行 |
| E-Device | CUDA 与 Ascend 同模型分别对照 reference；TP1→TP2 独立验证 | 未执行 |
| E-MoE | route/dispatch/combine、多 rank 空批、顺序与异常清理 | 未执行 |
| E-Graph | eager vs captured；更换算子/资源后旧 Graph 不得 replay | 未执行 |
| E-Evolution | 相同 Agent/任务/验收及设备资源，测首次接入与 20 次独立候选 | 未执行 |

指标包括 operator latency、bandwidth、workspace、编译耗时、TTFT/TPOT/goodput、设备利用率及 Agent tokens、文件变更、LoC、反馈时间、GPU/NPU hours。固定模型、权重、输入、dtype、shape、硬件、版本、预热、重复次数、误差阈值；不同模型或 SKU 不直接比较性能。独立验收器不得由优化 Agent 自行放宽。随机采样与跨厂商数值漂移单独定义，不以逐字相同作为所有后端唯一标准。

## 8. 反串讲与待决

先把普通 GQA 路径变成稳定 Atom，再尝试 NPU 优化实现；若只改同语义实现，模型、调度和 KV Owner 不必重写。若采用 DeepSeek 的 FlashMLA/mHC/Mega-MoE，则需要模型与资源契约共同演进，不假装只是选择不同 kernel。收益来自可验证的局部替换和跨场景复用，代价是契约维护和能力矩阵。若适配器增长失控、性能或正确性退化、Agent 成本不降，则收缩或修订 Atom 粒度。

待决：首批设备与版本是否可取得、Vendor ABI 和许可、GQA reference 方案、模型新增范围、融合粒度、LoC 实测、在线更新必要性。

## 9. 评审与证据

本 RFC 为设计草案，未修改生产代码、未实际构建 Vendor、未执行设备测试。第 2 节固定 gitlink 只是候选来源。插图属于目标设计，浏览器视觉渲染待核对。所有实现依赖共同 Atom Gate A0，不将新底座或 GPU/NPU 高性能算子视为已经交付。
