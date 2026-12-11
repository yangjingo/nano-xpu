# RFC-0004：基于 Atom Core 组装可演进的 KV Data Plane

- 方案状态：草案，待评审。
- 实施状态：新增后端未实现。RFC-0003 已实现现有注入式 StageModel/Transfer/Lease、PhysicalKV、Device 与逻辑 BlockManager 的原子边界；A0 仍未通过，NIXL/Mooncake/MFlashKV 尚未接入真实设备。
- 验证状态：源码证据已阅读；未执行实现、CI、真实设备与 Agent 对照实验。
- 作者 / 维护人：根据项目讨论整理；维护人待确认。
- 创建 / 更新日期：2026-12-08。
- 当前核查版本：Nano-XPU `69b7f92b3e5bc37042add731ee172883c5c8e204`；未读取本地未提交工作区。设计依赖本 PR 中 RFC-0003 的修订。
- 关联：[RFC-0003](0003-agent-native-evolution.md)（共同 Atom Gate A0）、[RFC-0002](0002-router-oneclick-pd.md)（现有 PD 协议与设备门槛）、[RFC-0005](0005-composable-execution-plane.md)（计算侧 KV 契约）。
- 反馈对象：维护者；确认 Pull/Push 的路由协议、缓存键语义、I/O 所有权与实施顺序。

## 1. 摘要

RFC-0003 完成后，Nano-XPU 通过组合 Transfer、Store、BlockIO、Layout、Policy 等原子吸收 Mooncake 与 MFlashKV，而无需复制 Scheduler、ModelRunner 或 StageEngine。Core 保留 KV 语义、所有权和验证规则；外部库提供物理数据移动与存储能力。首个同型号 CUDA PD 仍遵循 RFC-0002 的 NIXL Pull 合同；Mooncake 是后续可独立验证的候选，MFlashKV 是 SSD I/O 后端，不是 PD Connector。

## 2. 背景与源码证据

| 性质 | 证据与作用 |
| --- | --- |
| 已实现接口 | [KVConnector / Transfer](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/kv/connector.py) 已定义 publish/pull/ack/cancel/fence 与计算可见性；真实 NIXL 未交付。 |
| 已实现状态 | [KVDescriptor](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/kv/descriptor.py) 固定 TP=1、L-1 token、同 layout；[LeaseTable](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/kv/leases.py) 在引擎线程持有引用，ACK 与 read_finished 共同约束正常释放。 |
| 已实现 CPU 控制 | [StageEngine](https://github.com/yangjingo/nano-xpu/blob/69b7f92b3e5bc37042add731ee172883c5c8e204/nanoxpu/engine/stage_engine.py) 预留 D 块、pull、等待可见、校验摘要、ACK、重算最后 token；失败隔离未完成传输。 |
| 外部传输 | [Mooncake TE Python API](https://github.com/kvcache-ai/Mooncake/blob/f78aa45f3ffb6ebd77154754bd8d80f0b40900f8/docs/source/api-reference/python/transfer-engine.md) 提供内存及同步/异步传输能力；具体后端、设备可见性、取消和 fence 需 spike。 |
| 外部存储 | [Mooncake Store API](https://github.com/kvcache-ai/Mooncake/blob/f78aa45f3ffb6ebd77154754bd8d80f0b40900f8/docs/source/api-reference/python/mooncake-store.md) 支持 put_from/get_into、注册 buffer 和对象存储；不能代替 Nano-XPU 的缓存键与恢复边界。 |
| 异构限制 | [Heterogeneous Ascend Transport](https://github.com/kvcache-ai/Mooncake/blob/f78aa45f3ffb6ebd77154754bd8d80f0b40900f8/docs/source/design/transfer-engine/transport/heterogeneous_ascend.md) 描述 910B→H20 WRITE，当前不支持 READ；不能直接用于 RFC-0002 的 Pull 路由。 |
| SSD I/O | [MFlashKV DESIGN](https://github.com/MiniMax-AI/MFlashKV/blob/d9abc9d4d152347b2ddcc4bfca6352596f69c326/DESIGN.md) 与 [API_IOLINK](https://github.com/MiniMax-AI/MFlashKV/blob/d9abc9d4d152347b2ddcc4bfca6352596f69c326/API_IOLINK.md) 描述每请求 4 KiB、IoLink/IoBatch、submit/finish、CUDA RoCEv2 与 Ascend AIV/UDMA；应用持有 buffer，CPU 目标负责 SSD 队列与初始化。它未提供 Nano-XPU 的 KV 对象映射。 |

## 3. 目标、非目标与前置

- **目标**：在共同 Gate A0 后，新增后端通过 Atom 声明与类型化契约进入组合；相同 PD 场景可替换 NIXL/Mooncake，独立验证 Store 与 SSD I/O，分别量化 Agent 首次接入与多轮优化成本。
- **非目标**：不替代 Mooncake Store，不实现自研 RDMA/NVMe 栈，不直接开发完整分层缓存平台，不承诺跨厂商任意直传、不宣称通用热更新。
- **约束**：第一方生产代码总量 ≤12K（含适配器、binding、控制面）；新增前实测预算，无余量先减复杂度。现有 RFC-0002 的真实设备 Gate 不变。首版 BF16/TP1/同布局，跨设备 layout/Push 单独验收。

## 4. 原子组合与接口

![Data plane atom composition](images/kv-data-plane-atoms.svg)

**Figure 1: KV data plane composition.** Core 复用 RFC-0003 的组合、身份和生命周期规则。Transfer、Store、BlockIO 是不同语义，不构成固定串行调用链。

| Atom | kind | provides（拟议） | requires（拟议） | 实现候选 |
| --- | --- | --- | --- | --- |
| kv_pool | state | kv.pool@1 | platform@1 | 现有 BlockManager + 物理 KV |
| lease | state | kv.lease@1 | kv.pool@1 | 现有 LeaseTable |
| transfer | logic | kv.transfer@1 | kv.pool@1, kv.lease@1, transport.resource@1 | NIXL / Mooncake TE / TCP reference |
| transport_resource | state | transport.resource@1 | platform@1 | 注册区、连接、在途 handle |
| store | logic | kv.store@1 | store.resource@1, kv.pool@1 | Mooncake Store |
| store_resource | state | store.resource@1 | platform@1 | client、buffer 注册 |
| block_io | logic | block.io@1 | io.resource@1 | MFlashKV |
| io_resource | state | io.resource@1 | platform@1 | IoLink、注册页、extent ledger |
| layout | logic | kv.layout@1 | platform@1 | Identity / Canonical pack-unpack |
| placement | logic | kv.policy@1 | typed cache/lease snapshot | 固定策略 → 自适应策略 |

首版不必同时实现所有 Atom；先将已有 KVConnector/LeaseTable 对齐最小契约。Store 对象寿命与当前请求 lease 不同；BlockIO 地址与缓存键不同；逻辑实现不独占 pool 生命周期。Feature/Activation 只可共享传输 handle/fence，不共享 KVDescriptor 的语义。

拟议组合示例（不是现有配置）：

```yaml
profile: pd-cuda-mooncake-candidate
atoms:
  kv_pool: builtin.paged_kv
  lease: builtin.lease_v1
  layout: builtin.identity
  transfer: vendor.mooncake.te_pull
  transport_resource: vendor.mooncake.registration
  placement: builtin.direct_handoff
```

Planner 同时验证 role、model/layout/dtype、transfer direction、设备及后端版本、注册可达性、资源预算和 Router 协议。Store 和 BlockIO 在独立组合中启用，未启用不导入其依赖。禁止把 Mooncake TE、Mooncake Store 与 MFlashKV 伪装成同一种可互换的 connector。

| 接口 | 调用与前后置条件 |
| --- | --- |
| KVConnector（已有） | P publish；D reserve/pull；成功只在计算可见且摘要一致后 ACK；源/目标无访问后才能释放。 |
| KVStore（拟议） | exists(keys)、put(keys,buffers)、get(keys,buffers)；每项报告结果，命中不等于目标可读，完整对象成功后才发布/复用。 |
| BlockIO（拟议） | submit_read/write(extents,buffers) → owned handle；检查 LBA 范围、4KiB 对齐、注册和队列预算；逐项状态、stream dependency 满足后才能消费。 |
| KVLayout（拟议） | plan/pack/unpack 源/目标逻辑区间；兼容时直传，否则显式转换；格式不同则拒绝未经验证的快路径。 |
| KVPolicy（拟议） | 读取不可变 snapshot，提出 prefetch/placement/eviction 计划；Owner 验证并执行，不允许策略直接 free 或 bypass fence。 |

### 4.1 PD Pull / Push 的完整执行

Pull 沿用 RFC-0002：P 完成写入、同步并 pin，发布 descriptor；Router 将 P 元数据交给 D；D 预留本地块并获得读权限；D 发起 READ，P→D 数据移动；D 等待可见性与摘要校验，ACK 后恢复最后一个 prompt token。P 只有在 ACK + read_finished（或取消且正向 fence）后释放。

Push 需要独立协调合同：D 先 reserve 并发布限定目标范围、generation 与写权限；P 发起 WRITE；D 等待完成、设备可见及完整性校验后执行。目标资源不能在写入可能继续时复用；源资源也须确认无读访问。Mooncake 异构 910B→H20 文档中的 WRITE-only 路径因此不是 Pull Atom 的透明替换。Push 首版另行修订 RFC-0002/Router，未经授权不得写入任意远端地址。

![Pull and push semantics](images/kv-pull-push-atoms.svg)

**Figure 2: PD transfer direction.** Pull 的控制发起方是 D，Push 的控制发起方是 P，payload 都是 P→D；Push 必须先建立目标 reservation。正常数据路径示意，ACK 与 fence 不在图中展开。

### 4.2 Store 和 SSD 的可复用状态

Store Key 至少绑定 model/weight revision、adapter、token prefix、position/RoPE、layout/dtype/quantization、namespace；多模态绑定 media/processor，混合模型绑定共同可恢复 checkpoint。只允许完整有效前缀命中；不能把传输 lease ID 当作长期 Cache Key。读回失败可在明确策略下重算，而不能消费半完成内容。对象写回发布必须与全部成员完整性绑定，eviction 不得回收仍被引用的本地 buffer。

MFlashKV 对应 4 KiB 存储块，不等于 Paged KV 的 token block。以 BF16 GQA 为例，逻辑块字节数为 `2 * layers * tokens * kv_heads * head_dim * element_bytes`，32 层、16 token、8 KV heads、128 head_dim 时为 2 MiB，即 512 个 4 KiB 块（不含填充、TP 和量化）。实际物理布局需要 pack/gather，不能假设连续地址。应用维护 extent 映射、空间分配及完整性；MFlashKV 负责 I/O。Graph Replay 必须保证 IoLink、描述符、counts、buffer 注册、status array 与队列的生命周期；不允许相同 link 并发执行，读取逐项 Success 且对应 stream dependency 完成才能使用。关闭失败时隔离，必要时停止实例。

## 5. 与传统 vLLM 接入方式的区别

vLLM 已具备 KVConnector 扩展和多种传输/缓存后端；vLLM-Ascend 的 [注册入口](https://github.com/vllm-project/vllm-ascend/blob/3126cdba2e755f95344143a91912b54cda505548/vllm_ascend/__init__.py) 还分别注册 KV、EC、Weight Transfer。其 [AGENTS.md](https://github.com/vllm-project/vllm-ascend/blob/3126cdba2e755f95344143a91912b54cda505548/AGENTS.md) 要求优先使用上游扩展点、必要时继承/patch，并记录上游化计划。不能将 vLLM 描述为没有模块化能力。

| 同一开发任务 | vLLM / vLLM-Ascend 典型适配 | Nano-XPU 目标 |
| --- | --- | --- |
| 新增 TE | 实现现有 KVConnector 契约并适配 scheduler/worker、配置和 router 协议 | 实现 transfer Atom + resource Atom，绑定现有 Lease/Stage；声明能力、测试与失效规则 |
| 新增 Store | 通过缓存 connector 或扩展集成分层缓存路径 | 独立 Store Atom，复用 CacheKey、pool 和恢复计划 |
| 新增设备 SSD I/O | 接入 offloading/缓存 backend，适配设备 stream、Graph | BlockIO + IO state，独立 extent/对齐契约，按需组装 |
| 持续优化 | PR/插件、候选实例与专项动态接口 | 同样独立测试，同时生成 Atom 影响范围、身份和可复用状态清单；必要时才热更 |

优势假设是缩小理解范围和变更面、复用验证，而不是保证无需修改任何 Core 或无需重新启动。相同任务的首次通过率、Agent tokens、文件变更、反馈时间、设备小时与 LoC 增量必须实测。

## 6. 实施拆分

| 任务 | 依赖 | 交付 / Gate |
| --- | --- | --- |
| K4-01 | RFC-0003 A0 | 将现有 KV 状态和 transfer 对齐 Atom；CPU contract replay |
| K4-02 | RFC-0002 T2-10 | 保留 NIXL 首个设备 Gate；并行做 Mooncake API spike |
| K4-03 | K4-01/02 | 同平台 Mooncake Pull，真实字节、可见性、故障 fence、Qwen 对照 |
| K4-04 | K4-03 + Router RFC | 异构 Push/布局，真实 910B→H20 等受支持组合；不可默认为双向 |
| K4-05 | K4-01 | Store put/get、完整对象、跨实例前缀恢复与重算对照 |
| K4-06 | K4-01 | MFlashKV 4KiB read/write、错误注入、对齐与 graph/stream 生命周期 spike |
| K4-07 | K4-05/06 | 可选层次缓存策略；只按收益引入 Prefetch/eviction |
| K4-08 | T3-08 + runnable baseline | 固定任务与独立评测，连续优化传输粒度、缓存策略、IO batch |

## 7. 验证设计

| Gate | 操作 / 判定 | 当前状态 |
| --- | --- | --- |
| A0 | Atom 解析、状态 Owner、身份、LoC、原 CUDA 回归 | 未实现 |
| K-CPU | mock transfer 乱序 ACK、TTL、重复回报、错误 generation、尾块、L=1 | 新组合未执行；历史 CPU 测试不代替设备 |
| K-TE | 真实同机/跨机 tensor copy，校验 payload 与计算可见；中断后不能提前复用 | 未执行 |
| K-PD | 固定 Qwen 权重，合部与分离输出/张量对照，证明 D 非完整重算 | 未执行 |
| K-Store | 两实例同前缀/不同权重/不同 namespace，命中、错误、淘汰、恢复 | 未执行 |
| K-IO | 4KiB 边界/未对齐、部分失败、重放、关闭、队列故障 | 未执行 |
| K-Evolution | 固定 Agent/任务/资源，分别记录首次集成和多轮候选成本 | 未执行 |

指标：effective GB/s、传输 p50/p99、TTFT/TPOT/goodput、pinned/isolated bytes、hit rate、IOPS、GPU/NPU hours；固定模型、版本、设备拓扑、负载与独立正确性阈值。失败、未验证能力与回退需单独记录。

## 8. 反串讲与待决

一个 100-token 请求在 P 侧生成 KV，D 侧只恢复 L-1（99）个 token，再计算最后一个。换 Mooncake TE 只应改变数据移动原子及注册资源，不改变请求语义；如果改为 Push 或布局转换，就必须显式改变相关契约、控制路由和验收。MFlashKV 仅在 SSD 缓存路径被选中时参与，不能把对象恢复误当作 PD 交接。

待决：设备/网络组合、Router 模式、TE fence 证明、MFlashKV Python binding 和 extent 管理是否值得引入、实际代码预算。若抽象迫使通用 Core 了解每个 Vendor 的协议细节，或 Agent 成本不下降，则修订设计。

## 9. 评审与证据

本 RFC 是原子组合的设计草案，不修改生产代码，不宣称实现。固定外部源码引用如第 2 节；图为拟议架构，浏览器视觉渲染待核对。与 RFC-0005 共用 A0 和数据/计算接口，保留原 RFC-0002 验收门槛。
