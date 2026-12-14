# RFC-0003：以 Agent 友好和持续演进为 Nano-XPU 的首要设计目标

- 方案状态：草案，待评审。
- 实施状态：Atom 组合、配置绑定、受限 Apply、源码快照、整仓候选和部署恢复已落地。真实 CPU 合部验收覆盖公开 `serve -f`。
- 验证状态：`483573b` 基线通过 405 项基础 CPU、19 项 Router/SSH 和真实 Qwen2.5 CPU 专项。公开 `serve -f` 加 `curl` 的单独用例见 §7 TC-08，结果见 [PR #8 当前 CI](https://github.com/yangjingo/nano-xpu/pull/8/checks)。完整 A0 开放。
- 作者 / 维护人：根据项目讨论整理；维护人待确认。
- 创建 / 更新日期：2026-12-07 / 2026-12-13。
- 历史问题分析基线：yangjingo/nano-xpu@69b7f92b3e5bc37042add731ee172883c5c8e204，main；未读取本地未提交工作区。
- 关联：[Roadmap](../roadmap.md)、[RFC-0001](0001-serve-qwen-colocated.md)、[RFC-0002](0002-router-oneclick-pd.md)、[RFC-0004](0004-composable-kv-data-plane.md)、[RFC-0005](0005-composable-execution-plane.md)、[Synapse 图文调研 PR #26](https://github.com/yangjingo/Synapse/pull/26)。
- 反馈对象：项目维护者；重点确认代码预算统计范围、插件边界、变更控制与设备验收顺序。

## 1. 摘要

Nano-XPU 的首要目标是使 Agent 能低成本理解、修改、验证和持续演进推理系统。易用性与第一方核心生产代码不超过 12,000 行是硬约束。PD、EPD、AFD、跨代际和跨厂商适配是检验这些目标的场景。本文提出轻量的架构扩展点、Vendor Plugin 与独立优化循环；不要求本轮实现通用热更新或任意计算图编排。

## 2. 背景、现状与问题

当前文本 PD 设计通过 StageEngine 进行 Prefill/Decode 角色控制，通过 KVDescriptor 描述 KV，通过 KVConnector 传输，并由 LeaseTable 保证资源生命周期。真实 NIXL/P/D 和设备验证仍受既有 RFC 门槛约束。若直接为每种架构和每种硬件复制执行路径，核心复杂度将随组合增长。

| 已核查事实 | 基线证据 | 影响 |
| --- | --- | --- |
| 调度决策与 Block 操作在 Scheduler 中关联 | [scheduler.py](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/engine/scheduler.py) | 先分离决策与资源操作，避免为每个实验修改账本。 |
| ModelRunner 管理 CUDA、NCCL、模型和 Graph | [model_runner.py](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/engine/model_runner.py) | 逐步明确平台、执行逻辑和资源所有权。 |
| StageEngine 只接受 P/D，要求 TP=1 | [stage_engine.py](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/engine/stage_engine.py) | EPD 新增 E→P 契约；AFD 不能仅新增角色。 |
| KVConnector 已定义可见性与 fence | [connector.py](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/kv/connector.py) | Feature/Activation 可复用传输安全机制，不能复用数据语义。 |

## 3. 目标、非目标与约束

1. Agent First：组件、契约、结构化诊断和独立验收允许 Agent 完成局部变更。
2. Keep It Nano：核心第一方生产代码 ≤12,000 LoC；代码预算纳入 CI。2026-12-11 经项目负责人确认，将原 10K 上限提升至 12K，以支持 R5 事务与故障边界收口；统计口径及禁止规避规则不变。
3. Easy by Default：同一 CLI、声明式配置、部署预检和可读错误供人和 Agent 使用。
4. Vendor over Reinvention：优先复用外部算子库和硬件专项优化，不把设备判断扩散至核心。
5. Built to Evolve：建立可复现基线；先独立实例验证，后按实测瓶颈引入受限热更新。

非目标：本轮不复制 RSInfer 微内核，不实现全量动态热加载，不承诺完整 EPD/AFD 或跨厂商数据面，不修改既有 RFC 的设备 Gate，不保证性能领先。

LoC 第一阶段采用固定仓内 stdlib 脚本 .github/ci/code_budget.py，按非空物理行（含注释与构建配置）保守统计，对所有第一方生产源码（Python/C++/CUDA 等）、CLI、控制面、构建/插件胶水与第一方专项实现计入，测试、文档、生成文件和真正独立维护的第三方库不计入。禁止靠目录移动、压缩格式或拆仓规避。先建立实际基线与可审计文件清单；若超预算，先减复杂度，不能默认为已有余量。统计脚本已加入 static CI；未来若排除独立第三方库，须明确审计路径。

## 4. 设计方案

### 4.1 职责与完整流程

核心定义请求、资源、调度和通信语义；架构扩展点定义执行边界；Vendor 扩展点提供具体设备实现；外部 Agent 负责优化闭环。

![Nano-XPU proposed core, architecture and vendor extension boundaries](images/agent-native-nanoxpu-overview.svg)

**Figure 1: Nano-XPU evolution boundaries.** Agent 通过 CLI、配置和独立评测驱动演进；Core 定义语义和生命周期，架构扩展点与 Vendor 扩展点分别定义执行结构及设备实现。虚线框标识第一方生产代码预算；框外的第一方生产扩展实现同样计入预算，不以目录或仓库边界规避。目标设计，非当前实现。

EPD：先建立多模态合部基线。Encoder 产生 embedding 及模型所需的位置信息，FeatureDescriptor 标识布局、请求与 generation，FeatureConnector 使 P 侧获得计算可见的数据。P 侧执行模型融合输入，依照 RFC-0002 向 D 侧交接 KV。Feature 资源仅在消费或明确 fence 后回收。E+PD 和 E/P/D 均需能力校验；纯文本不调用 Encoder。

![Proposed EPD topology with feature and KV handoffs](images/agent-native-nanoxpu-epd.svg)

**Figure 2: Proposed EPD topology.** Router 选择角色；E→P Feature 和 P→D KV 使用独立的数据契约。绿色实线表示 payload 方向，虚线表示完成通知的逻辑方向，不代表固定传输发起方。ACK、计算可见性和安全释放的具体顺序以对应 Connector 契约为准。拟议设计。

AFD：先在现有 Qwen3DecoderLayer 内把 FFN 调用提取为本地执行器，再增加 RemoteFFN。A 侧保留 Attention、KV、LayerNorm、residual 与模型层序，F 侧加载所需 FFN 权重并返回 activation。每次传输绑定 request/batch、step、layer、microbatch、generation；响应匹配后 A 才进入下一层。首版同步 Dense，后续异步流水线与 MoE 需要单独验收。

![Proposed AFD layer exchange with local residual and remote FFN](images/agent-native-nanoxpu-afd.svg)

**Figure 3: Proposed AFD layer exchange.** A 侧保留 LayerNorm、residual、Attention KV 和层序；F 侧保留 FFN 权重并返回 Activation。每层等待相应结果后推进，首版采用同步 Dense；MoE 与异步流水线待单独设计验证。

硬件：Plugin 通过显式配置和能力声明选择 Platform、Operator、Communication、Graph 与 Strategy；Core 校验形状、格式、设备能力和生命周期。Vendor 的高性能实现通过版本固定的 wheel/submodule 引入。第一方适配计入 LoC。独立的架构插件和硬件插件仅为设计边界，不要求第一版新增通用插件框架。

![Outer architecture development and inner recursive optimization loop](images/agent-native-nanoxpu-evolution-loop.svg)

**Figure 4: Two evolution loops.** 外循环以设计、实现和独立设备验收建立可运行基线；内循环在基线上反复进行诊断、候选变更、评测和基线提升。首次架构开发不要求热更新，失败的候选不得成为新基线。图示为拟议过程。

### 4.2 接口与代码落点

| 路径 / 符号 | 调用方与时机 | 输入 / 输出及校验 | 前置 / 后置条件 |
| --- | --- | --- | --- |
| engine/scheduler.py（已有）；Policy Protocol（拟议） | Scheduler 每步 | immutable snapshot → decision；预算/序列校验 | Policy 不直接修改 Block/Lease |
| engine/stage_engine.py（已有）；EncoderStage（拟议） | Router 选定 E | media → FeatureDescriptor | 绑定模型/processor/generation |
| kv/connector.py（已有）；独立 Feature/Activation 契约（拟议） | 消费方传输 | 类型化 descriptor 与 handle | wait_compute_visible 成功才能计算 |
| models/qwen3.py（已有）；FFNExecutor（拟议） | DecoderLayer | layer/step/context + hidden → hidden | 返回匹配请求和 generation；禁止错层消费 |
| Platform/Backend Registry（拟议） | Worker 初始化 | capability/profile → implementation | 不支持组合显式拒绝 |
| deployment/planner.py（已有）；inspect/doctor/verify（拟议） | 启动前与运行时 | 配置/结构化结果 | 无设备时不能伪造推理结果 |

保留现有 `nano-xpu serve plan -f cluster.yaml` 与 `serve -f cluster.yaml`。新命令先定义 JSON schema 和退出码，不承诺已经可用；任何配置格式调整应保证现有配置兼容或提供明确迁移。

### 4.3 状态、资源与失败处理

| 场景 | 对外行为 | 资源处理 | 恢复条件 |
| --- | --- | --- | --- |
| 插件缺失、能力或版本不匹配 | plan/doctor 拒绝 | 不启动候选 | 安装匹配版本并重新预检 |
| Feature/KV/Activation 超时 | 返回失败或停止受影响批次 | 不凭超时释放；保留或 quarantine | 正向 fence 证明无访问 |
| Graph、layout 或权重不兼容 | 拒绝局部替换 | 排空、重建或重启 | 独立正确性验证通过 |
| Agent 候选失败 | 不提升基线 | 保留原基线；停止候选实例 | 独立验收后才提升 |
| 代码预算超限 | CI Gate 失败（拟议） | 不降低验收标准 | 删除冗余或缩小设计 |

### 4.4 设计与实现差异

本 RFC 为新提案，未实施上述接口和 Gate；既有 PD 契约以 RFC-0002 为准。CPU 测试与真实设备验证结果仍在 [testing.md](../testing.md) 中维护。

### 4.5 最小 Atom Contract：数据面和执行面共用的前置抽象

**Atom 是可独立定位、替换和验证的语义组件；Vendor Plugin 提供其外部实现。** 原子粒度以独立测试和资源边界为准，不是每个函数都要变成 Atom。RFC-0004（数据面）与 RFC-0005（执行面）在此契约验收后，通过组合 Atom 开展实验，不各自新增一套 Registry、状态机或变更协议。

| 类别 | 典型 Atom | 生命周期 |
| --- | --- | --- |
| Logic | Policy、Stage、Attention、FFN、LayoutTransform、Transfer/Store 操作 | 可独立选择实现；只通过类型化契约访问状态 |
| State | Weights、KVPool、Lease、Communicator、IO Queue、Workspace | 由明确 Owner 创建、持有、fence、释放；不会因 Logic 替换自动释放 |
| Artifact | Graph、编译产物、Packed Weight、传输注册 | 从具体实现与状态派生；绑定失效时重建，不假设可保留 |

以下为拟议的静态声明示例（不是现有 YAML，也不要求引入通用 DI 容器）：

```yaml
atoms:
  - id: kv_pool
    kind: state
    provides: [kv.pool@1]
    impl: builtin.paged_kv
  - id: attention
    kind: logic
    provides: [attention.gqa@1]
    requires: [kv.pool@1, platform@1]
    impl: vendor.cuda.flash_attn
  - id: decode_graph
    kind: artifact
    requires: [attention.gqa@1, kv.pool@1]
    impl: vendor.cuda.graph
```

每个 Atom 描述稳定 ID、提供/依赖的版本化契约、设备/模型能力、实现及依赖版本、状态所有者、失效条件和独立测试入口。具体 shape、dtype、layout、同步/异步和错误语义定义在对应 Protocol；不使用无类型 dict 隐藏不兼容。组合在启动前确定，Planner 拒绝缺失/重复 provider、版本或能力不匹配、不可解析依赖；首版只验证初始化依赖 DAG（运行时请求循环不属于 DAG），按依赖顺序初始化，失败逆序清理，Graph Capture 后热路径使用预绑定调用，不在每 token 做通用插件查找。

变更计划先用显式规则区分 Config、Logic、State/Artifact/Topology；生成 `affected_atoms`、`retained_state`、`invalidate_artifacts`、`required_tests`。同一接口不保证同一数值或状态语义；未知兼容性按排空/冷启动处理。候选身份记录代码、配置、模型指纹、Vendor 构建版本及拓扑。首版采用隔离候选实例和独立冷启动验收，在线 Apply 只在 T3-09 有实测需求且验证通过后实现。

共同前置 Gate A0：T3-01/02/03/04/08 的最小相关能力须有可执行证据，包括 LoC 基线、Atom 契约解析、原 CUDA 路径回归、资源所有权/故障清理、候选身份及独立测试入口；任一缺失时 RFC-0004/0005 可做独立 CPU/API spike，但不得宣称完成原子组合验收。新增能力如果要求 Core 改动，应记录原因并重新审视原子边界，不以零 Core 修改为强制假象。

![Atom composition shared by data and execution planes](images/agent-native-atom-composition.svg)

**Figure 5: Shared atom contracts.** 两个 RFC 复用同一个组合计划、状态生命周期和独立评测机制。图示为目标职责，不代表新增运行时层或已经实现的 API。

### 4.6 第一阶段落地与职责分界（2026-12-09）

![Overall Nano-XPU architecture with control, composition, execution and data planes](images/agent-native-overall-v2.svg)

**Figure 6: Overall target architecture.** Client 请求经 Router 路由，而部署期 Atom Planner 预先解析组合；两者不串联在每个请求的热路径中。PD/EPD 是阶段拓扑，AFD 是可叠加的层内执行拓扑。Shared Atom Core 管理声明、绑定与失效分析；Execution Plane 与 Data Plane 使用共同的状态契约。外部库映射为候选来源，不代表已支持。

| 代码 | 已实现行为 | 边界 |
| --- | --- | --- |
| nanoxpu/atoms.py | Atom、resolve、Plan、Bindings、change_plan、candidate_identity | 版本化契约、唯一 provider、能力检查、确定性 DAG、owner-thread 初始化与逆序关闭；离线影响分析，冷启动不保留 live state。candidate_identity 绑定调用方已验证的 fingerprints，不伪造 attestation。 |
| engine/policy.py + scheduler.py | 不可变 PrefillSnapshot → token admission；BlockManager、Policy 与 Scheduler 构成实际绑定计划 | 首版只验证单次 prefill admission。§4.17 已将 prefill、decode 和抢占改为整批预演；拒绝不改队列或 KV，不承诺撤销已经执行的设备写入。 |
| platform.py + model_runner.py | CUDA/NCCL 初始化与关闭通过独立 PlatformLifecycle Atom 绑定 | 未抽象 device memory、stream、event、graph 与 operator，也未接入 NPU。工厂负责自身未完成初始化的清理；真实设备故障验收仍待完成。 |
| atom_catalog.py + cli.py | 实际 scheduler 与 CUDA lifecycle 的静态 plan / identity；nano-xpu inspect atoms 无设备导入 | 不是全引擎 inventory 或 device doctor。 |
| .github/ci/code_budget.py | 12K 非空物理行预算门禁 | 包含第一方 Python/native/build/config 与 vendor glue；当前无第三方源码排除。测试和文档排除。 |
| tests/test_atoms.py + tests/engine/test_atom_scheduler.py | 依赖异常、变更传播、owner-thread、逆序关闭失败、候选身份、Policy 替换/非法进度、CUDA lifecycle fake | CPU 证据；不代替实际设备、传输和 Graph 测试。 |

首版实现提交 [5bff fda](https://github.com/yangjingo/nano-xpu/commit/5bfffdaddf03022ed63e3f89415d3e350ae3ed7d) 的 [static](https://github.com/yangjingo/nano-xpu/actions/runs/48214732213/job/147999546981) 与 [CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48214732213/job/147999546664) 通过：4,196 非空生产/构建配置行、283 项 CPU 测试通过（无失败/错误/跳过）。这只是首版提交的证据，后续修订需重新执行 CI。

**A0 状态：部分通过，不解除 RFC-0004/0005 的组合验收前置。** T3-01 的预算门禁已实现；T3-02 的 inspect/AGENTS、T3-03 的 prefill policy、T3-04 的 CUDA lifecycle、T3-08 的候选身份为最小切片。未完成全引擎契约、独立设备/故障测试、Vendor 实际版本锁、实验记录与真实 Qwen/CUDA 路径回归。原 RFC-0001/0002 真实设备门槛保留。热更新仍不属于本轮。

### 4.7 按组件实施的 Atom 组合（2026-12-09）

本轮参考 RSInfer 固定提交 `2cb4788363fc743792a8a34550f5c1d2ca670175` 的 [Unit Runtime](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/doc/specs/unit-runtime.md)、[State Weights](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/engine/core/state/weights/unit.toml)、[Allocator](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/engine/core/state/alloc/unit.toml) 与 [State Changes](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/doc/specs/state-changes.md)。借鉴版本化服务、声明依赖、先提供后消费、逆序卸载与派生产物失效；不复制在线 import/reload、proxy、分布式 apply 或状态迁移。RSInfer 原状态迁移规格已注明被 empty-apply 替代，不应将旧方案当成其当前实现。

![Implemented worker atom dependency graph](images/agent-native-worker-atoms.svg)

**Figure 7: Implemented CUDA worker composition.** 节点是现有代码中的真实绑定；边为初始化依赖，而非请求数据流。Eager 不包含 Graph，Graph 模式下 Step 额外依赖 Graph。Scheduler 与 CPU 注入式 PD Stage 是不同作用域；跨进程传输尚未交付。

| Atom | 真实实现 / 依赖 | 范围与限制 |
| --- | --- | --- |
| cuda_platform | CUDAPlatform；NCCL init、set_device、sync/close | 尚未抽象所有 stream、memory、collective。 |
| cuda_gqa | GQAOps + vendor.cuda.attention；依赖 platform | 保留原 CUDA GQA；MLA/NPU 不可直接替换。 |
| local_ffn | LocalFFNExecutor；Qwen3 层透传 | 保留权重与 residual；未实现远端 FFN。 |
| model_weights | ModelWeights；依赖平台、GQA、FFN | 持有加载后的模型对象和参数，不是可迁移裸权重。 |
| sampler | Sampler；依赖平台 | 原采样不变；无新随机数语义。 |
| physical_kv | PagedKVPool；依赖平台、model、sampler（warmup） | rank-local 布局与层 view；逻辑块账本仍由 Scheduler 所有。 |
| cuda_graph | CUDAGraphRunner；依赖平台、model、physical KV | 可选 artifact；失效分析为离线冷启动；真实 capture/replay 待验证。 |
| step | StepExecutor；依赖 model、sampler、physical KV、可选 Graph | 初始化 warmup 走独立路径；稳态使用预绑定 callable。 |
| stage_model / stage_scheduler / stage_transport / stage_lease | StageEngine 注入式计划 | 只绑定现有 CPU 测试 adapter 或调用者提供的实现，不启用生产 NIXL。 |

`Bindings` 先记录 Bound 的所有权，再调用可选 start。关闭失败停止逆序清理，防止释放下游仍访问的 provider。StageModel/KVConnector 的 close 必须可处理部分初始化并在不能 fence 时抛错。对于 CUDA/native 集合通信的异常路径，CPU 测试仅证明调用顺序；真实设备安全与 fail-stop 尚需验证。

### 组件提交记录

| Commit | 组件 | 交付 |
| --- | --- | --- |
| [8137b0d](https://github.com/yangjingo/nano-xpu/commit/8137b0d) | Atom runtime | 记录 partially started Bound，再 start；失败 close 阻断依赖释放。 |
| [56cb84b](https://github.com/yangjingo/nano-xpu/commit/56cb84b) | Stage / Transfer / Lease | 绑定注入式 StageModel、Scheduler、KVConnector、LeaseTable；维持源租约及目标隔离。 |
| [53bd901](https://github.com/yangjingo/nano-xpu/commit/53bd901) | GQA | GQAOps 与原有 FlashAttention/Triton 语义。 |
| [666ddc7](https://github.com/yangjingo/nano-xpu/commit/666ddc7) | FFN | LocalFFNExecutor 接入模型层。 |
| [0efb902](https://github.com/yangjingo/nano-xpu/commit/0efb902) | Model | 修复 Qwen3 注入透传，覆盖真实构造路径的 CPU 桩测试。 |
| [361c797](https://github.com/yangjingo/nano-xpu/commit/361c797) | Weights | ModelWeights State 持有模型与参数；保守冷启动。 |
| [fbf9038](https://github.com/yangjingo/nano-xpu/commit/fbf9038) | Sampler / Step | 独立采样及 step finally reset_context。 |
| [8d30c88](https://github.com/yangjingo/nano-xpu/commit/8d30c88) | Physical KV | PagedKVPool 持有显存和层视图；逻辑 BlockManager 不变。 |
| [4de8cf1](https://github.com/yangjingo/nano-xpu/commit/4de8cf1) | KV test | 修正 BF16 GQA 测试容量计算。 |
| [04b5f02](https://github.com/yangjingo/nano-xpu/commit/04b5f02) | Graph | 独立 Artifact、捕获/重放、释放前同步及 bucket 边界。 |
| [89ee14b](https://github.com/yangjingo/nano-xpu/commit/89ee14b) | Context | 元数据和 Graph 契约不依赖 torch runtime import。 |
| [3c7b4d0](https://github.com/yangjingo/nano-xpu/commit/3c7b4d0) | Vendor | CUDA GQA 具体实现移入 vendor/cuda；注入路径不导入 FlashAttention/Triton。 |
| [a23c046](https://github.com/yangjingo/nano-xpu/commit/a23c046) | StepExecutor | 实际绑定 step，依赖 model/physical KV/sampler/可选 graph。 |

`nano-xpu inspect atoms` 输出实际内置 scheduler、CUDA eager execution 与 CUDA Graph execution 组合。CLI 中的计划是静态能力声明，不是运行中的设备自省；StageEngine 的动态 adapter 计划由其实际注入对象决定。计划变更影响沿新旧依赖图传播，当前策略始终冷启动；`retained_state` 为空。GQA 实现变化会影响已绑定 model、physical KV、Graph 和 Step，而不代表可直接保留权重或旧 KV。

**本轮不宣称全部 A0 通过。** GPU/TP 设备回归、真实 PD/NIXL、其他算子/设备操作（Linear、Norm、RoPE、collective、memory/stream/event）、通用 Vendor 版本锁和完整 Agent benchmark 仍待完成。未实施热更新、跨厂商、Mooncake/MFlashKV 或 DeepInfer 新算子接入；后续必须沿 RFC-0004/0005 的设备门槛推进。

### 4.8 第二阶段：完整现有主执行链的原子边界与最小 RSI 策略变更（2026-12-09）

本轮目标是继续原子化已有 Qwen3/CUDA、Scheduler、注入式 PD Stage 和 Host 编排，不将尚不存在的 NPU、生产 NIXL、EPD/AFD 等新能力冒充本轮实现。

![Current host, scheduler, worker and stage atom scopes](images/agent-native-runtime-scopes.svg)

**Figure 8: Runtime composition scopes.** Host、Scheduler、rank-local CUDA Worker 与注入式 PD Stage 都使用同一 Bindings/Plan 机制。控制面 Router/部署 Planner 仍是外部编排边界，不是每个请求都经过 Atom Registry。图示是已有源码分组，不表示所有设备已验证。

| 作用域 | 真实绑定组件 | 尚未覆盖的范围 |
| --- | --- | --- |
| Host | WorkerProcesses、ModelRunner、Tokenizer、Scheduler、HostStep | Router 与部署控制流程仍为独立外部控制组件；跨 Rank 的实时自省与事务未实现。 |
| Scheduler | BlockManager、RequestState、Prefill、Decode/Preemption、Scheduler | 局部纯策略变更可在 owner-local 空状态应用；未开放生产 HTTP Apply。 |
| CUDA Worker | CUDAPlatform、CUDADeviceOps、GQA、Dense/Embedding、Collective、Pointwise、LocalFFN、ModelWeights、ModelExecution、Sampler、BatchBuilder、PhysicalKV、可选 Graph、Step、可选 TPChannel | CUDA/TP/Graph 真实设备尚未验证；其它设备、算子和模型未适配。 |
| PD Stage | StageModel、Scheduler、Transfer、LeaseTable | 当前仍为注入式实现及 CPU 测试；生产 NIXL/Mooncake 不可用。 |

**关键依赖变化：** ModelWeights 是模型结构及参数 State，只依赖 Platform/Device；ModelExecution 负责注入 GQA、FFN、Dense、Collective、Pointwise。GQA vendor 实现变更只会沿 Logic 依赖影响 ModelExecution、PhysicalKV（容量测量依赖 warmup）、Graph 和 Step，不再直接标记权重状态失效。权重仍由 PyTorch 模型模块承载，尚未实现完全独立的裸 Tensor Store，也没有在线保留权重的实际事务。PhysicalKV 的兼容容量、缓存内容与旧 Graph 地址仍必须重新验证，不能凭相同 shape 假定可复用。

**受限 RSI 变更：** `Scheduler.apply_policies()` 只接受纯 Prefill/Decode providers，检查旧 plan identity、空队列、无活动 block、owner thread、正向 quiescence 回调与 verifier 回调。通过后重绑定，复用 RequestState 与 BlockManager 对象，清除 idle prefix；验证/安全点失败时旧组合继续保留。它是同步的 owner-local API，外部调用者负责关闭真实请求入口、设备 quiescence 和独立验证，不支持任意模块热加载或跨 Rank Apply。通用 `change_plan` 仍保守返回 cold_restart，且不声称实时状态保留。

**Manifest / Inspect：** `nano-xpu inspect atoms` 输出 Host、Scheduler、CUDA eager/Graph/TP 的静态计划；`LLM.inspect_atoms()` 返回 Host、Scheduler 与 local rank 的实际 Bindings 状态；注入式 StageEngine 提供 owner-local runtime_snapshot。JSON manifest 可以离线加载、解析和对照，但不从 manifest 动态 import 或执行任意实现。changed-file 依据声明的 sources 推导影响范围；未映射的文件按全图影响处理。依赖声明与 source revision 仍需要可信构建和独立验收，非自动全量 import 依赖追踪。

### 组件提交记录（第二阶段）

| Commit | 组件 | 实现 |
| --- | --- | --- |
| [06ef523](https://github.com/yangjingo/nano-xpu/commit/06ef523) | Dense / TP Collective | Linear、Embedding、TP reduce/gather 的版本化实现接口；保留 shard 权重布局。 |
| [abceee9](https://github.com/yangjingo/nano-xpu/commit/abceee9) | Pointwise | RMSNorm、RoPE、SiLU/Mul 的独立执行供应者。 |
| [e97dc73](https://github.com/yangjingo/nano-xpu/commit/e97dc73) | Numerical fix | FP32 residual 独立拷贝；新增实际 Torch CPU 手工对照脚本。 |
| [a57ebd6](https://github.com/yangjingo/nano-xpu/commit/a57ebd6) | Scheduler | 请求队列 State、Decode/Preemption Policy；默认 FCFS 保持。 |
| [3df9d71](https://github.com/yangjingo/nano-xpu/commit/3df9d71) | Model execution | ModelWeights 不再依赖 GQA/FFN/算子 Logic；独立 ModelExecution 绑定。 |
| [b62ea74](https://github.com/yangjingo/nano-xpu/commit/b62ea74) | Device | 内存统计/分配、H2D、同步、Stream/Event 与 Graph 设备契约。 |
| [8d19f0f](https://github.com/yangjingo/nano-xpu/commit/8d19f0f) | Batch | 从 ModelRunner 提取 BatchBuilder，按计划绑定。 |
| [503666d](https://github.com/yangjingo/nano-xpu/commit/503666d) | Introspection | Owner-local Bindings 实例、生命周期和 plan identity。 |
| [60f225f](https://github.com/yangjingo/nano-xpu/commit/60f225f) | Restricted RSI | 空 Scheduler 的受限纯策略重绑定，保留 BlockManager/RequestState；清除 idle prefix。 |
| [57a60f2](https://github.com/yangjingo/nano-xpu/commit/57a60f2) | RoPE state | 单模型共享、跨模型隔离，去除全局缓存。 |
| [e8dbd1f](https://github.com/yangjingo/nano-xpu/commit/e8dbd1f) | TP IPC | 按 world_size 组装 TPChannel State；关闭及大小检查。 |
| [8f7b5e9](https://github.com/yangjingo/nano-xpu/commit/8f7b5e9) | Manifest | 严格 JSON 解析、changed-file 影响传播；未知文件保守重启。 |
| [f85e9ec](https://github.com/yangjingo/nano-xpu/commit/f85e9ec) | Host | Worker Group、Local Runner、Tokenizer、Scheduler、HostStep 的真实组合。 |

### CPU 验收与剩余 Gate

代码提交 [8f7b5e9](https://github.com/yangjingo/nano-xpu/commit/8f7b5e96769148849912f57902b43349ea60626e) 的 [static](https://github.com/yangjingo/nano-xpu/actions/runs/48245878637/job/148104268823) 与 [CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48245878637/job/148104268571) 已通过：4,962 行非空第一方生产/构建配置行，325 项 CPU 测试通过，无失败/错误/跳过。Host 提交后需新 CI，不能以旧结果代替。

本轮执行环境实际使用 PyTorch 2.10.0 CPU，在同步复制的 vendor pointwise 源码上对 FP32/BF16 的 SiLU/Mul、RMSNorm、Add-RMSNorm（含 residual）、RoPE 做数值对照，修复原 FP32 residual 别名后共 8 项通过。独立脚本：`tests/manual/pointwise_cpu.py`。环境 DNS 无法直接 clone GitHub，因此完整仓库回归采用远程 CPU CI；该局部 CPU 数值对照不是完整模型或设备验收。

完整 Gate A0 未关闭：真实 CUDA/Qwen、TP、Graph、生产 PD/NIXL，配置驱动的通用 provider 装载、Vendor 实际版本锁、独立 Agent 对照实验仍需执行。最小 Scheduler RSI 已具备真实状态复用路径，但完整 RSInfer 的 runtime code reload、epoch、分布式事务、Graph 在线重录、commit/recovery 尚未实现；不得将本轮称为完整 RSI 或宣称 GPU/NPU、Mooncake、MFlashKV、DeepInfer 新算子已可用。

### 4.9 Third-stage cross-plane atomization and acceptance (2026-12-09)

The scope is the existing first-party runtime, not the unimplemented vendor roadmap. Every
Python source is classified by `nano-xpu inspect inventory`: 78 files, 55 atom-owned
sources and 23 stable framework/contract/entry sources, with no unclassified, stale or
overlapping entries (repository tree audit). This measures source ownership, not semantic
completeness, independently swappable code, or device readiness. Stable framework changes
require restart; the lifecycle kernel must not replace itself.

| Commit | Actual change |
| --- | --- |
| 3037a47 | Shared owner-local empty-runtime transaction: dependency closure, verification, rollback, instance identity |
| f5459c4 | Scheduler uses shared transaction, retains unaffected state |
| df2c05f | Trusted provider registry used by host, scheduler, worker and stage |
| 444b903 | Architecture topology and external router adapters |
| 91a178c | Control ledger, RPC transport, readiness and controller |
| 44ddb0c | Frontend admission, request codec and engine-thread lifecycle |
| 124da81 | Deployment-configured scheduler profile selection (fcfs/greedy) |
| 20defae | Worker warmup and step use explicit provider dependencies |
| 408dac0 | Bound launch planner and updated dependency regression |
| a80a138 | PD destination quarantine state and fencing |
| 5979036 | Host forwards trusted worker manifest/provider selection |
| 8fc91dc | Node command dispatch uses bound providers |
| 87f27a9 | Source-boundary inventory and regression guard |
| 6cbc604 | Verified-process shutdown exit-race handling |

`Bindings.apply` accepts trusted replacement factories only, requires a positive
quiescence proof and candidate verification, and unloads affected atoms in reverse
dependency order. Unaffected state survives; affected state requires explicit empty
rebuild authorization. Rollback reconstructs old affected atoms, not arbitrary mutable
state. Failed fencing or rollback leaves the runtime unavailable. Scheduler now uses this
shared path. No source-file dynamic import, all-rank commit barrier, or automatic GPU
quiescence is implied. Host and worker startup can select trusted registered providers;
the external router binary remains external. Node RPC scope does not own detached
processes; the stable supervisor and ledger retain ownership.

Evidence at `a80a138`: static passed, 5,463 nonblank first-party lines under the 10K
budget, 342 CPU tests passed without errors/skips. [CPU log](https://github.com/yangjingo/nano-xpu/actions/runs/48300387231/job/148291080846).
At `8fc91dc`, CPU had 342 passed and one failure in process shutdown; the exit-race
guard and regression were added in `6cbc604`. Latest-head CI must pass before acceptance.
Superseding pushes can cancel older integration jobs. Current development environment
could not clone GitHub directly, so full checkout regression is via GitHub CPU CI.

**Open acceptance gates:** full latest-head integration, real CUDA Qwen/TP/graph and PD
transport, general runtime provider replacement across worker/host/frontend scopes,
distributed transaction and recovery, device-native dependency lock/provenance, and
production Agent efficiency benchmark. RFC-0004/0005 new hardware/vendor integration
remains future work. Do not mark A0 or full RSInfer parity complete based on source coverage.

### 4.10 Fourth-stage actual empty apply (2026-12-09)

Reference: RSInfer at `2cb4788363fc743792a8a34550f5c1d2ca670175`,
[empty apply](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/doc/specs/empty-apply.md)
and [change transaction](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/doc/specs/change.md).
The design follows their empty-engine gate, invalidation and all-rank commit
before resumption. The implementation is intentionally smaller; it does not
claim the upstream snapshot/import, durable distributed decision or full
native-device recovery mechanisms.

| Scope | Actual implemented change |
| --- | --- |
| Worker | Registered execution providers; device synchronization; weight retention; rebuild physical KV at unchanged logical capacity; recapture affected graph; refresh Step; rollback or fail closed. |
| Host | Empty healthy host gate, prefix invalidation and registered HostStep apply; retain worker/scheduler ownership. |
| Scheduler | Built-in FCFS/greedy profile replacement using shared Bindings transaction and fixed admission checks. |
| Frontend | Admission closes before drain, wait/refuse, owner-thread worker/host/scheduler apply; registered codec replacement on event-loop thread. |
| TP | Startup-only edge keeps command channel alive across Step change; private ACK pipes, prepare/commit/abort/resume, matching identities and group snapshots. A missing post-commit ACK requires group restart rather than rollback. |
| Control | Authenticated GET /internal/atoms and POST /internal/atoms/scheduler. Only built-in registered policy names, base identity and bounded wait; no arbitrary code upload. |

Native platform, weights/structure and physical KV implementation changes
remain restart-required. TP in-place mutation currently permits step-local
noncollective logic only; collective-bearing warmup/KV/Graph changes require
device qualification. The independent verifier for TP must be trusted,
spawn-picklable and noncollective. Production PD/NIXL, EPD/AFD, new vendor
backends, automatic source snapshots/reload, durable distributed recovery
and real CUDA/TP/Graph correctness are not established by CPU tests.

Component commits:
`1ad259d` worker apply and KV capacity; `578ebee` host/frontend gate;
`8e4af27` startup-only edges; `d7dd06a` rank protocol;
`e6c69cb` actual TP command path; `9e3857f` CPU worker path and fence tests;
`c7824c8` host/codec apply; `e73497b` authenticated policy/inspect;
`8c930ab` group identity and lost-commit ACK; `b92571d` transient process
identity permission-denial fix.

Fixed commit `8c930ab`: [363 CPU tests passed, no failures/errors/skips](https://github.com/yangjingo/nano-xpu/actions/runs/48305565491/job/148309184668);
[static passed, 6,196 nonblank lines](https://github.com/yangjingo/nano-xpu/actions/runs/48305565491/job/148309184162).
Real CPU spawn tests cover rank commit/abort and lost ACK. CPU fake providers
exercise the actual worker method, graph invalidation and retained weights,
not CUDA graph capture. At `e73497b` a real Supervisor cleanup test had a
transient psutil.AccessDenied; the bounded retry at `b92571d` preserves
positive ownership checks. Latest-head full CI and native acceptance remain
required. Full A0 is not accepted.

### 4.11 第五阶段：源码版本、持久化决定与执行组重启（2026-12-09）

本轮补齐局部变更从可信源码输入到持久化恢复的路径，继续参考 RSInfer 固定版本的
[Empty Apply](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/doc/specs/empty-apply.md)
与 [Change Transaction](https://github.com/open-agent-infra/RSInfer/blob/2cb4788363fc743792a8a34550f5c1d2ca670175/doc/specs/change.md)。
RSInfer 对提交后确认失败采用整组重启恢复，而不是撤销已决定的 Commit。Nano-XPU
仍采用更小的本机 owner-local 实现，不将其宣称为 RSInfer 的完整源码快照或多机控制面。

| 组件 | 实际接口与语义 | 边界 |
| --- | --- | --- |
| SourceSnapshot | stage_provider / SnapshotFactory / restore_snapshots；SHA-256 固定 Python 源码，语法检查后再装载 | 可信本地单文件 Logic Provider；不是沙箱，不接受网络上传任意代码；依赖模块/native 扩展仍来自已安装环境 |
| Worker change plan | plan_change 区分 no_change、empty_apply、restart_group | TP 原地变更仍仅支持不涉及 collective 的 Step；其它 TP Graph/KV/Operator 采用整组重启 |
| ChangeJournal | begin、decide、resumed；保存 base/target manifest、generation、进程身份；决定先持久化后发送 | 每实例最新事务记录，不是跨机共识日志；POSIX 同步目录 rename |
| Recovery | prepare_restart、accept_restart；核对旧 PID/创建时间、新 generation、各 Rank plan identity 与独立 verifier | 必须由可信调用方提供外部停止证明、独立验收；本轮未自动接入 detached supervisor 的跨机重启 |
| Restart group | LLM.prepare_worker_restart；停旧 Host，持久化未提交候选；新 LLM 以 restart_candidate=True 启动 | 候选验收前保留 base，失败则重新启动 base；不保证保留权重或 KV，不是在线 Graph 重录 |
| Inspection | nano-xpu inspect change INSTANCE | 只读记录，不允许 CLI 直接伪造恢复成功 |

实际 Python API 入口（需要可用的 CUDA 模型与可信独立验收器，非 CPU 生产推理示例）：

```python
target = llm.stage_worker_source("step", "/trusted/step_provider.py")
base = llm.inspect_atoms()["local_worker"]["plan_identity"]
impact = llm.model_runner.plan_change(target, base)
# 独立 verifier 由调用方提供，不能用固定 True 作为设备正确性验收。
if impact["action"] == "empty_apply":
    llm.apply_worker_atoms(target, base_identity=base, verify=verify_candidate)
elif impact["action"] == "restart_group":
    llm.prepare_worker_restart(target, base_identity=base)
    # 旧执行组停止并退出后，在新的进程/generation 中：
    # LLM(model, instance_id=..., engine_generation=...,
    #     restart_candidate=True, recovery_stopped=prove_old_group_stopped,
    #     recovery_verify=verify_fresh_group)
```

原子源码文件必须提供对应契约的 build(deps) → Bound，不能在初始化失败时遗留
未登记资源。SnapshotFactory 在装载时重新核对内容摘要，候选拒绝后从旧版本重建。
恢复提交前新组不得接收业务；不能证明旧组退出或候选正确性时继续阻断。

本轮组件提交：a1d468b、e028f3f、dfe6c8e、583ff3f、eed72ac、806d988、9788856。
固定代码提交 [9788856](https://github.com/yangjingo/nano-xpu/commit/978885697d8707eca0837401b8f3e93cf6fad136)：
[CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48314766356/job/148341279143)
377 passed（无失败、错误或跳过），[Static](https://github.com/yangjingo/nano-xpu/actions/runs/48314766356/job/148341278726)
通过，6,607 非空第一方生产/构建/配置行。验证包括真实 CPU 子进程存活检测、
源码版本回退、持久化决定，以及 CPU 假设备驱动的实际 Host 重启入口。
真实 Router/SSH 集成状态以本次 Actions 记录为准；不外推到新提交。

**剩余验收边界：** 自动捕获整个仓库的变更与共享模块依赖、原生构建快照、生产
TP 集合通信原地重建、跨机事务恢复编排、真实 CUDA/Qwen/Graph/PD/NIXL、GPU/NPU
设备与独立 Agent 效率实测均未完全交付。整组重启是可执行的保守策略，不等同于
TP 在线重录。完整 A0 不签署；RFC-0004/0005 新 Vendor 能力仍按其独立门槛推进。

### 4.12 第六阶段：整仓版本演进与多节点恢复（2026-12-09）

在单 Atom Empty Apply 之外增加 Repository Evolution：Agent 提交经评审的 Git revision，
控制面固定整仓源码、分析共享依赖、独立构建验证并切换部署。框架、共享模块及 native
变更保守地进入整组重启，不进行未验证的 sys.modules 全局清除。

| 模块 | 实际能力 | 验收边界 |
| --- | --- | --- |
| repository_snapshot.py | 固定 Git SHA，提取全部受跟踪 blob；SHA-256、文件大小、可执行属性，内容校验 | 拒绝 symlink/submodule、超限；不含未跟踪工作区 |
| repository_impact.py | 新旧 Python AST import 图反向闭包、跨作用域 Atom 影响 | 动态 import、未知来源与框架变更保守扩大范围；不承诺精确在线 reload |
| repository_candidate.py | 临时副本、源码来源、预算、编译、inventory、CPU JUnit、wheel 摘要；基线测试与基线预算脚本 | 可信代码与独立进程，非安全沙箱；依赖环境指纹不是 native/GPU 验收 |
| deployment/evolution.py | 持久化 base/target 部署计划、先停旧 Router/Worker、验证新 Worker、写 Commit 再启动 Router；abort 恢复 base，commit 后故障恢复 target | 每节点须预先准备相应可信 checkout/环境；不自动同步源码或构建 native 库 |
| deployment/helper.py | source-only 预检、全 tracked tree 内容核对；不占用候选端口就能检查源码 | 预检失败不停止现有集群；切换期间有服务中断 |
| evolution_cli.py | stage / plan / verify / rollout / recover | rollout/recover 明确触发；须指定独立可信验收脚本 |

整仓与局部变更是两条路径，不能把所有 repository impact 当作可在线换绑的 Atom。
部署提交决定在新 Router 启动前落盘；Router 启动失败不撤销已经决定的 commit。
若节点清理不能证明成功，冻结普通启动，保留账本供 recover。取消启动的 nonce 各自持久化，
旧 STOPPED 记录不允许误杀不同 owner。进程退出竞争仍要求身份完全匹配或正向退出证明。

```bash
nano-xpu evolve stage /repo BASE_SHA --store /snapshots
nano-xpu evolve stage /repo TARGET_SHA --store /snapshots
nano-xpu evolve plan /snapshots/BASE_ID /snapshots/TARGET_ID
nano-xpu evolve verify /snapshots/TARGET_ID --baseline /snapshots/BASE_ID --receipt /evidence/receipt.json
nano-xpu evolve rollout --name my-cluster -f candidate.yaml --snapshot /snapshots/TARGET_ID --receipt /evidence/receipt.json --verifier /trusted/check.py --baseline-verifier /trusted/check-base.py
nano-xpu evolve recover --name my-cluster --verifier /trusted/check-recovery.py
```

CLI 验收脚本从 stdin 获取 plan/worker metadata，只有进程退出 0 且 stdout 精确返回
`{"accepted": true}` 才接受。实际部署 profile 必须固定目标 revision、节点工作目录与
可执行程序；所有参与节点的实际 checkout 必须与已验证快照一致。脚本是可信操作员代码，
不从仓库候选或远程请求自动选取。真实设备独立数值/性能验证由该脚本承担，禁止以固定
True 代替生产验收。

本轮提交：9e635af、97ea13a、c8760d1、d4730d2、f48deb3、7e44f48、d36f342、
ae70f6c、e5a2106、28bf324、00f256b。上一轮 f301588 完整 CI 通过。本轮 28bf324
Static 通过、7,235 非空第一方行；CPU 389 passed/4 failed，失败为旧身份测试桩缺失
create_time，00f256b 补齐桩，最新回归待核实。CI 新增真实整仓 stage/verify（同一固定
快照的双重回归），与真实基线→候选的独立演进实验不同，不能把测试脚本存在当成通过证据。

**仍待验收：** 最新整仓 CI、真实 SSH 多节点 rollout/recover 的专项集成、实际 CUDA/TP/PD、
TP collective Graph/KV 原地在线重建、整仓共享模块的在线 reload、native 构建和跨节点
分发自动化。整仓切换目前采用冷重启，且只支持同一集群账本及拓扑模式。
完整 A0 不签署，RFC-0004/0005 仍有独立设备门禁。

### 4.13 第七阶段：独立 Unit 声明、实例依赖、可撤销绑定与节点物化（2026-12-10）

参考 RSInfer 固定版本 `b7872204b21d1497feb34b098b604cdcff8a0dad` 的
[Unit Runtime](https://github.com/open-agent-infra/RSInfer/blob/b7872204b21d1497feb34b098b604cdcff8a0dad/doc/specs/unit-runtime.md)、
[Context](https://github.com/open-agent-infra/RSInfer/blob/b7872204b21d1497feb34b098b604cdcff8a0dad/doc/specs/context.md)、
[NodeAgent](https://github.com/open-agent-infra/RSInfer/blob/b7872204b21d1497feb34b098b604cdcff8a0dad/doc/specs/nodeagent.md)、
[Change](https://github.com/open-agent-infra/RSInfer/blob/b7872204b21d1497feb34b098b604cdcff8a0dad/doc/specs/change.md) 与
[Empty Apply](https://github.com/open-agent-infra/RSInfer/blob/b7872204b21d1497feb34b098b604cdcff8a0dad/doc/specs/empty-apply.md)。

| 组件 | 已实现 | 取舍 |
| --- | --- | --- |
| Unit Manifest | 55 份独立声明（含变体和 node_snapshot），内置实际 Plan 从声明装载 | 使用可被 Python 3.10 标准库解析的纯字面量 `nanoxpu/units/*.py`，通过 ast.literal_eval 读取，不执行。声明归稳定框架输入；变更默认整仓重启，非 RSInfer TOML 格式。 |
| Runtime | 每个实例记录捕获的 Provider InstanceId；ServiceRef 拒绝已卸载/替换的服务；UnitRuntime 暴露单调递增的进程内 registry_epoch，注册/注销/重试支持 expected_epoch 乐观并发检查 | HostStep 和 Worker Step 实际使用 generation-checked handle；registry_epoch 只用于本进程注册表自省，不等同于调度域/TP 全局事务 epoch；其它内部 provider 可直接传递，未实现透明代理全集。 |
| EffectScope | 逆序可撤销登记；ModelExecution 绑定 attention/ffn/dense/collective/pointwise 并恢复原对象；SourceSnapshot 装载/关闭模块注册 | 安全 fence/undo 失败阻断上游释放，保留重试资源；未引入 RSInfer 通用 ctx.register/config hook 全集。 |
| Source package | Python 目录快照、包内相对 import、私有模块命名空间；完整内容哈希，旧版本回滚及 journal 恢复 | 仅明确提供的纯 Python logic 包，外部绝对 import 仍使用已安装环境；native/framework 变化走 restart，非整仓在线 sys.modules 清理。 |
| Node snapshot | 固定 Git revision 的 bundle 分块上传、digest、续传、原子物化到本地 checkout、再次核对完整 tracked tree | 通过既有 SSH Helper；bundle 包含该提交可达历史，必须经操作员授权且限制 128 MiB。不能自动安装依赖、分配 GPU 或覆盖旧运行 checkout。 |
| SSH distribution test | 新增真实 localhost SSH 分发、远端 checkout 与实际 import 来源测试 | 尚需最新 Integration CI 证据，非真实多机 rollout/GPU 验收。 |

使用入口：

```python
# provider/__init__.py 声明 build(deps) -> Bound，
# 包内依赖通过相对 import，stage_source 也兼容单文件。
target = llm.stage_worker_source("step", "/trusted/provider")
llm.apply_worker_atoms(target, base_identity=base, verify=verify_candidate)
```

```bash
nano-xpu evolve distribute /trusted/repository --snapshot /snapshots/TARGET_ID --receipt /evidence/receipt.json -f cluster.yaml
```

分发在候选验收后执行。结果返回各节点的 checkout 路径；调用方须配置对应可信运行环境、
helper 与 worker 启动器，再执行 evolve rollout。分发不会启动角色、停止旧版本或写入
部署决定。节点必须先更新到支持 snapshot RPC 的 Helper。相同 bundle 摘要可复用，
同一 Git revision 重新打包不保证跨 Git 版本字节相同；不同摘要仍以完整 checkout 校验为准。

本轮提交：4683943、22b5e39、51263ed、beea0c3、3130afd、5caeac1、c9493d6。
上一轮 [9949d6f 完整 CI](https://github.com/yangjingo/nano-xpu/actions/runs/48342677216)
已通过，393 CPU tests，7,235 行且整仓 stage/verify gate 通过。
[51263ed CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48495705546/job/148977490611)
完成成功，398 tests，无失败/错误/跳过，含整仓 gate。
[3130afd CPU 日志](https://github.com/yangjingo/nano-xpu/actions/runs/48496241509/job/148979301843)
记录 401 tests 与报告通过，但该 Job 最终因后续推送被取消，不能称完整 CI。
[5caeac1 Static](https://github.com/yangjingo/nano-xpu/actions/runs/48496572773/job/148980417874)
通过，7,611 非空第一方行。最新 node 与 SSH 验收需要独立核实。

**剩余：** RSInfer 通用 config live/plan/startup 绑定、全组件透明依赖代理、完整仓库
共享模块在线重载与 native build hook/锁、节点原生依赖环境一致性、生产多机恢复与
TP collective 原地 Graph/KV 重建、真实 CUDA/NPU/PD。现有两条演进路径保守保持
边界；不将 CPU fixture 或源码归属计数等同完整 A0。

### 4.14 第八阶段：真实模型 CPU、配置绑定与构建身份

**CPU Worker 复用现有请求路径。** 单 rank eager plan 使用 CPU GQA、本地
collective、Torch Dense 和 eager pointwise。Host、Scheduler、BatchBuilder、
ModelExecution、Step 和 PagedKVPool 保持原有职责。Qwen2.5 适配 QKV bias、
完整因果注意力、默认 RoPE 和共享 embedding 权重。

**空载换 GQA 时保留权重和 KV 页。** CPU 的物理 KV 只在首启依赖 Warmup。
换 GQA 前 Host 清除空闲前缀索引。独立验证通过真实 model step 确认首 token，
再记录 Commit。候选执行报错时恢复已提交实现，重新执行请求核对 token。
同一 Worker 的 epoch 只在完成提交时前进。查询 rank 组时核对实例代号、
plan identity 与 epoch。已保留的旧 Step 句柄按依赖实例编号判定失效。

**配置在声明的读取时机生效。** `LLM.inspect_config()` 返回配置值、读取方和
epoch。`LLM.apply_config(..., base_epoch=...)` 让 `max_num_seqs` 在原启动
容量内于下一步生效，`scheduler_policy` 使用原有空载 Apply 重编组合。
设备、模型、TP、KV 容量和启动预算需要核验后切换 Worker。在进程内修改
startup 字段、通用配置钩子及任意 Provider 配置重绑定仍未覆盖。

**整仓候选可核验 Cargo 产物。** 受信提交可声明根目录 `native-build.json`，
包含 `toolchain`、`binary`、`lock_sha256` 和可选 `features`。
候选在一次性 checkout 以固定 Rust 版本运行 `cargo build --locked`，
构建前后验证 Cargo.lock，并记录二进制 SHA-256。Router CI 复用同一构建
入口。Native 库安装、设备 ABI 和多机运行验收仍需单独进行。

当前 CPU 验收使用 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
固定 revision `c1899de289a04d12100db370d81485cdf75e47ca`。接口、复现命令和
实际结果见 [CPU 验收记录](../testing.md#real-qwen3-cpu-acceptance)。
通用进程内共享模块重载、真实 CUDA/NPU/TP/P/D 和 A0 保持开放。

### 4.15 第九阶段：运行身份、冷验证和设备变更

- **实验层**。在真实 LLM 上设置 `track_trial=True`，启动时记录源文件、依赖与锁文件、设备、模型及 tokenizer 指纹。`trial_record()` 绑定 Host/Scheduler/Worker 组合、有效配置和实际 KV 容量。变更日志关联基线与候选试验身份，调用方传 `base_trial` 可拒绝配置已经漂移的提案。`export_trial(directory)` 归档所选 Python Provider；独立进程从该归档重建，身份一致且每个 greedy token 与外部参考一致才写冷验收据。
- **控制面**。单文件和包均在 stage 时检查显式跨组件导入、可见的模块状态、工厂直接读取的依赖和直接构造 Graph 的代码。声明和运行时依赖映射共同约束 Provider。Python 的动态分派尚不能通过这项检查获得全程序隔离证明。
- **执行面**。Graph 声明模型执行的 by-value 和 KV 的 by-address 依赖，每次 replay 前核验实例、存储地址和分配代次。Planner 输出需要重载、重建或重启的操作。跨 rank 准备阶段核对实际完成步数、代号、plan 和 generation-scoped Bindings Epoch；Prepare/Commit/Abort/Resume 消息携带 base/target epoch，所有 rank 必须从同一 base epoch 提交到 base+1，否则拒绝并冻结执行组。ChangeJournal 持久化 base/target epoch，并提供按 txid 查询的 QueryDecision。该 Epoch 在同一 engine generation 内跨 TP ranks 一致，不是跨重启的永久计数器。Coordinator KeepAlive 已在本地候选执行期间续租，并覆盖 Commit/Abort 确认阶段；参与者等待决策或 Resume 时接受心跳。Lease 超时后，参与者通过独立 QueryDecision 消息向协调者查询；协调者 reader thread 从 ChangeJournal 返回 unknown/pending/commit/abort 及身份/Epoch，pending 续租、commit/abort 按持久化决策处理，unknown 或查询不可达时 fail-stop。Worker 等待所有 rank 完成准备后才允许 Execute，所有候选验证通过后才允许决定 Commit。协调者崩溃后由新进程按 §4.16 冷恢复。两 rank 的单次、已暂停事务另有有界 TLA+ 模型；启用双轮屏障时遍历 46 个不同状态，去掉全员确认后能产生提前恢复的反例。模型未覆盖所有 Python 执行及 NCCL 故障。CPU 注入可验证拒绝路径，GPU 重录和 NCCL 恢复需要设备结果。
- **Drain 进展补充**。Colocated Engine/Frontend Apply 已接入拒绝、等待及受限协作 force drain；单 rank SSE 等待在途 step 和 iterator 关闭后才释放 admission。成功 Apply 返回 `drain_outcomes`，并按实例和代次持久化。实现及测试范围见 [R5 Drain](../testing.md#r5-draincolocated)。
- **Unit 与配置**。Host 和 Scheduler 共享配置存储，Worker 在自己的进程内记录实际读取配置的 Unit、实例及阶段。绑定时可获取依赖句柄；提供者重新绑定后，旧句柄会拒绝访问。HTTP 服务在引擎所属线程中先注册能力检查，再注册真实引擎 Unit。引擎完成启动后激活等待中的检查，两者就绪才开放请求。动态注册表另有依赖恢复和失败重试测试；Scheduler 与 Worker 执行计划仍由 Bindings 管理。
- **算子身份**。内置 CPU/CUDA GQA 从 KernelCatalog 选择并锁定实现。运行快照、Apply 目标和冷验使用计划实际选中的锁；替换为源码候选时，归档中的源文件摘要标识该实现。
- **优化回路**。`evolve campaign` 使用相同权重与独立 token 参考，枚举内置调度策略和并发上限。每组清除空闲前缀、热身一次，记录每轮耗时。按中位耗时依次冷验数值正确的候选，首个通过者写入选择记录。外部 Agent 可重复传 `--provider`，在固定配置下提交代码候选；每次提交前通过真实 Scheduler/Step 检查完整参考序列。CI 另比较两个采用不同 KV 读法的 CPU GQA 源码，长期自主 GPU kernel 实验仍开放。
- **节点与设备**。沿用 SSH 快照物化、Cargo 锁定构建及部署恢复。部署 profile 可通过 `runtime.expected_packages` 指定 Worker 依赖版本，控制器在启动任何角色前比对每个节点实际解释器报告的包版本。真实多机原生环境一致性、任意 CUDA 扩展重载、collective 内原地迁移、任意可变 GPU 状态 refit 和故障恢复仍需实现或设备验收。CUDA 四项门禁的命令及通过条件见 [设备测试](../testing.md#cuda-rsi-验收顺序)。

### 4.16 R5 事务与 Agent 验收（2026-12-13）

1. Worker 的 Prepare 检查原计划、epoch、候选工厂、设备同步与空载证明。收齐 Prepared 后才发送 Execute。收齐 Executed 并完成本地校验后写 Commit，所有 rank 确认决定后才能发送 Resume。低层协议为既有调用保留单屏障兼容入口，ModelRunner 传入显式 prepare。
2. 协调者退出后，受信调用方用 `LLM.recover_group(model, instance_id=..., txid=..., verify=..., **options)` 发起冷恢复。要求完整进程记录、旧组退出、相同 TP 规模和可重建计划。Commit 选目标，Abort 或未决定的 Apply 选基线。新组报告必须逐 rank 匹配进程、代次、epoch、计划及健康状态。独立验证通过才记录 resumed。存活 rank 不自行接管，恢复不保留旧 KV 或权重。
3. 合部服务使用 `frontend.drain@1` 限制各 Unit 可申请的排空方式和时限。`node.drain@1` 通过 SSH helper 将排空请求写入目标代次的私有状态目录。控制器逐节点核对回执，缺失时保留部署、事务和所有权，禁止启动候选。共享目录须由部署用户独占。跨节点只支持等待后冷重启。
4. `inspect contracts` 展示离线契约。源文件变化可能同时影响多个 Unit。静态归属、动态执行、独立冷验和设备验证各有单独的结果。参见 [R5 验收](../testing.md#r5-acceptance)。

本地 `b2dae85` 上 491 项 CPU 测试通过，真实 Qwen 模型完成进程崩溃后接管与独立冷验。设备和多机验收仍开放。

### 4.17 CPU P0：可替换边界与执行步（2026-12-14）

**Scheduler 先验证整批决定，Host 和 Worker 只在同一代、同一步、同一批实例上执行一次已准备的变更。**

1. 调度器预演 prefill 的前缀命中、引用与空闲块顺序，以及 decode 的选择和抢占。后续任一决定非法，停止该策略，不移动请求或修改 KV 引用。新请求要扣除正在运行的请求数；下调并发上限不抢占已经接入的分块 prefill。两个阶段都遵守每步 token 上限。单个调度域的 `StepEpoch(generation, number)` 从 0 开始。Host 发送下一步，Worker 拒绝跳步、旧步或错代；Scheduler 检查整批输出数量、类型和词表范围，完成后处理才推进。执行中断或双方不同步时关闭入口。它不是跨集群时钟，也不是配置、注册表或 Apply 的 epoch。
2. `LLM.prepare_change` 接受 host、scheduler、worker 三种作用域。调用方持有一次性的准备结果，选择 `execute_change` 或 `abort_change`。准备不暂停接单；执行前再次检查空载、实例、计划、配置及步数。每个 Rank 在 Prepare 固定已注册的工厂、验证快照并同步设备，在 Execute 消费同一份准备结果。拒绝可在安全释放后恢复旧实现；提交可能已经落盘时不得擅自恢复旧实现。
3. 一次 CPU 接管要求旧进程均已退出。启动指纹、Host 和 Scheduler 身份、Worker 计划与内核锁、启动上限、有效并发数、实际 KV 容量必须与对应试验一致。沿用原启动配置及跟踪选项，重放有效并发数。新的 generation 从 step 0 重建；独立验证通过且再次核对 Rank 证明后才写 resumed。没有完整上下文的旧 CPU 日志不支持自动接管。
4. 每个 Unit 使用自己的配置读取记录、标志及资源租约。先停止消费者，再撤销注册和释放资源。租约关闭失败保留所有权，允许重试尚未完成的步骤。ServiceRef 在执行边界校验双方实例；张量和算子仍在绑定时直接传入，不提供全局 Python 对象代理。动态 Unit 分片在后台检查源码和声明，所有者检查合并后的依赖与能力，成批启动；清理失败只允许继续关闭。
5. `inspect contracts` 区分 `source_impact` 与 `registered_replacement`。前者描述共享源码影响，后者只针对已注册、接口不变的单个实现。状态只允许在所有者和实现均不变时显式授权空载重建。CPU 改 GQA 可保留权重与 KV 存储，必须清除旧前缀；直接改 Warmup 必须重启才会执行。每次重启均重新分配资源。内置 GQA、FFN、Dense、Pointwise、Sampler、Collective 的锁包含声明源码、实现、设备及 dtype，不替代厂商二进制验收。
6. 合部部署在停止前和恢复时均检查每份排空证明、实际角色参数、归属与代次。新组启动记录关联原事务。缺失、重复、超时或不匹配不允许停旧组。详见 [P0 复验](../testing.md#cpu-p0)。本节不开放公共 HTTP Apply、设备间在线更新或自动推广。

## 5. 备选方案与取舍

| 方案 | 收益 | 代价与决定 |
| --- | --- | --- |
| 直接在 Core 增加架构/硬件分支 | 首次开发可能较快 | 组合增长导致复杂度扩散，不作为长期方式 |
| 完整复制 RSInfer Microkernel | 支持统一热更新与事务 | 机制体积、故障边界与验证成本较高，暂缓 |
| 明确 Protocol/Registry + 隔离候选 | 局部开发、独立验证、易于回退 | 仍有冷启动成本，当前采用 |
| 外部 Vendor Library | 复用性能和设备经验 | 需要固定版本、许可证和能力验证，采用 |

## 6. 实施拆分与依赖

| 任务 | 交付 | 依赖 | 完成条件 | 当前进度 |
| --- | --- | --- | --- | --- |
| T3-01 | 实际 LoC 基线、清单及 CI Gate | 无 | 固定统计口径、超限失败；当前超限则列重构计划 | 已落地。计数和超限校验进入 static CI。 |
| T3-02 | AGENTS 入口、模块契约与 JSON inspect/doctor | T3-01 | 无设备可查架构，缺设备明确失败 | `inspect atoms / inventory / manifest` 已在无设备环境验收，`doctor --device cpu/cuda` 探测设备、库和每个 rank 的张量运算，失败以非零状态退出。 |
| T3-03 | Policy 与状态边界、Reference 回放 | T3-01 | 原调度回归通过；非法决策不改变状态 | CPU 调度、抢占、非法策略、状态保持与 KV 回收已验收。 |
| T3-04 | Platform/Vendor 最小接口与版本锁 | T3-01 | 原 CUDA 路径保持行为；独立插件可测 | CPU Provider 与 Router 原生版本锁已验收。CUDA 设备回归和其它 Vendor 版本矩阵开放。 |
| T3-05 | 完成现有 Qwen/PD 设备 Gate | RFC-0001/0002 | 原有验收通过 | [Qwen3-0.6B CPU 合部已验证](https://github.com/yangjingo/nano-xpu/actions/runs/49126456529)。CUDA Qwen、真实 TP 和 NIXL P/D 设备 Gate 开放。 |
| T3-06 | EPD 合部基线、Feature 契约及 E/P/D | T3-04/05 | CPU 协议 + 真实多模态设备对照 | EPD 及真实多模态对照未执行。 |
| T3-07 | Dense AFD 与独立权重加载 | T3-03/04；CUDA 合部通过 | 逐层及端到端数值对照 | 本地 FFN 已原子化。远端 Dense FFN、独立权重与逐层对照未执行。 |
| T3-08 | 实验 Identity、独立评测与优化记录 | T3-01/02 | 固定基线、候选、结果和失败记录 | 候选构建、独立 CPU 回归、产物指纹已验收。固定参考下四组 CPU 调度参数实测及独立冷验已接入 CI。外部编码 Agent 的多轮代码生成实验开放。 |
| T3-09 | 受限热更新 spike | T3-08；实测重启瓶颈 | 资源与 Graph 失效验证；不满足则继续冷启动 | 空载 CPU Apply、回滚、权重与 KV 保留已验收。设备 Graph 在线重录和多机切换开放。 |

T3-02/03/04/08 可并行推进；不应阻塞现有设备验收。AFD 异步/MoE 和跨厂商快速路径另行 RFC。

## 7. 验证设计与实际结果

| 用例 | 前置 / 操作 | 判定 | 状态 |
| --- | --- | --- | --- |
| TC-01 LoC | 固定工具、统计基线与候选；注入超限输入 | 计数可复现、超限拒绝 | 基线 7,994 行。static CI 校验统计口径和超限退出。 |
| TC-02 Policy | CPU 调度、非法策略、抢占 | 合法行为一致；非法决定无状态副作用 | CPU 回归通过，覆盖请求抢占恢复、分块、前缀和引用回收。 |
| TC-03 EPD | 固定多模态模型、媒体和 tokenizer；合部对比分离 | embedding/logits/output 按预设容差；取消不泄漏 | 未执行 |
| TC-04 AFD | 固定 Qwen3 Dense；本地 FFN 对比远端 | 层输出和 residual 正确；错代/错层拒绝 | 未执行 |
| TC-05 Vendor | 固定设备及依赖；对照 Reference | 能力预检、数值正确和真实设备运行 | CPU Qwen3-0.6B 的 FP32 greedy token 对照通过。CUDA/NPU Vendor 设备对照开放。 |
| TC-06 Evolution | 固定 Agent、预算、任务、验收；多轮候选 | 记录 tokens、文件数、LoC、时间、GPU hours、独立通过率 | 仓库候选与独立回归已验收。[CPU 反馈实验](../testing.md#cpu-feedback) 使用确定性脚本，外部编码 Agent 对照实验未执行。 |
| TC-07 Failure | 注入传输超时、迟到完成、重启 | 不提前释放；候选失败不污染基线 | CPU 故障夹具和真实 GQA 候选回滚通过。真实设备传输故障验证开放。 |
| TC-08 真实 CPU 合部 | 固定 Qwen3-0.6B 权重与 Router。分别通过本机 `serve MODEL --device cpu` 和 SSH `serve -f` 启动后用 `curl` 发送普通和流式请求 | ready 后请求与 HF 对照一致，`serve down` 返回 STOPPED，Worker 与 Router 端口关闭 | 见当前 CI 的 `real-cpu-serve.xml` 和各入口的 `real-serve-report.json`。 |

性能实验固定模型、设备、输入、并发、预热、重复次数和统计口径；独立验收同时观察 TTFT、TPOT、goodput 与正确性。先分别测首次开发和重复优化，再判断热更新是否值得；无数据不宣称优于 vLLM/DeepInfer/RSInfer。

## 8. 反串讲与未决问题

一个 Agent 新增 EPD 时，先用合部多模态输出建立 Golden，再修改 Encoder/Feature/Planner，不需要重写 P→D KV 协议。下一轮 Agent 只优化 Encoder batching，使用独立候选验证收益。如果改动触及 embedding 格式或模型身份，就不能假设旧缓存可复用。AFD 的通信在每层发生，不能直接套用 EPD 一次性交接的调度方式。

为什么有效：有限契约降低修改范围，独立评测约束结果。什么时候无效：新能力需要改变已有协议、设备能力不足或核心接口假设不成立。代价：抽象与测试本身需要维护；过度抽象会违反 12K 目标。证伪：同口径任务中 Agent 成本未下降、核心膨胀或设备正确性无法维持。

待决：实际 LoC 与预算余量、最小插件接口粒度、跨设备容差、真正的 NIXL/Mooncake 支持、何时值得引入在线变更。暂不解决通用微内核、任意模型支持和完整生产多机 AFD。

## 9. 评审结论与交付回填

方案待评审。组件改造与验收边界见 §4.7–4.16，任务和实测记录见 §6–7。完整 A0、真实 GPU/NPU/TP/P/D、真实多机变更、EPD、远端 AFD 和多轮 Agent 对照实验仍开放。

## 10. 参考资料

- [Synapse 调研与图稿 PR](https://github.com/yangjingo/Synapse/pull/26)
- [vLLM Hardware Plugin RFC](https://github.com/vllm-project/vllm/issues/11162) 与 [AFD Plugin](https://github.com/vllm-project/afd-plugin)
- [DeepInfer Platform](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/platform.py) 与 [Vendor build](https://github.com/deepseek-ai/DeepInfer/blob/main/scripts/build_vendor.sh)
- [RSInfer](https://github.com/open-agent-infra/RSInfer) 与 [HiCache 演进记录](https://github.com/open-agent-infra/RSInfer/blob/master/doc/rsi/2026-11-27-hicache-on-a-live-engine.md)

外部资料用于设计参考，链接未全部固定到 commit；本文不以它们声称 Nano-XPU 已有对应功能。
