# CPU 验证指南与结果

本页记录 [CPU P0/R5 合入验收](#cpu-p0-results)、[真实 Qwen3 复现](#real-qwen3-cpu-acceptance)与历史结果。基础测试使用测试引擎；真实模型和公开部署入口单独验证。CI 安装与 Linux 集成命令见 [CI 指南](ci.md)，部署操作见 [部署说明](deployment.md)。CPU 结果不能代替设备或跨机验收。

## Windows 本地复现

本机新建虚拟环境和 console launcher 曾被 Application Control 拦截，使用可运行的 CPython 3.12 原解释器及独立依赖目录，不修改系统策略。在仓库根目录执行：

```powershell
$python312 = "$env:APPDATA\uv\python\cpython-3.12.13-windows-x86_64-none\python.exe"
uv pip install --python $python312 --target .cpu-deps -r tests/requirements-cpu.txt
uv pip install --python $python312 --target .cpu-deps --no-deps -e .
$env:PYTHONPATH = Join-Path (Get-Location) '.cpu-deps'
& $python312 -m pytest -q tests --ignore=tests/integration --strict-markers
& $python312 -m nanoxpu serve --help
```

`--no-deps` 只适用于这条 CPU 测试安装路径；生产模型需要完整推理依赖。`.cpu-deps` 不提交，Python 模块入口通过也不代表受限的 `.exe` launcher 通过。

先按文档将代码分别保存为仓库根目录的 `serve-cpu.ps1` 与 `request-cpu.ps1`（仅作本地临时文件，不提交），再在两个终端运行 [启动示例](../examples/server.md#cpu-服务启动) 和 [请求示例](../examples/server.md#cpu-请求与停止)：

```powershell
# 终端 1，沿用上述 Python 路径。
.\serve-cpu.ps1 -Python $python312
# 终端 2，完成请求后停止测试服务。
.\request-cpu.ps1 -Shutdown
```

Linux 请求检查也先按[请求示例](../examples/server.md#qwen-请求检查)保存 `request-qwen.sh`。服务可执行 `python -m tests.helpers.cpu_server _worker . --served-model-name qwen3-0.6b`，再运行 `bash ./request-qwen.sh`。这些请求只验证 HTTP 行为；真实 CPU 模型的启动和请求见 [Qwen3 CPU 验收](#real-qwen3-cpu-acceptance)。CUDA 设备验收使用 [CUDA 示例](../examples/server.md#qwen-配置启动)。

## 历史 S0 记录

2026-11-13，基线 `40a001f99181321d8b2ab30a0b8a1cfcdba0c9d5` 加当时工作区实现，在 Windows / CPython 3.12.13 运行 **43 passed in 6.39s**，零失败、零跳过。服务入口、配置传递、HTTP 路由、并发/断连、退出重启与 Scheduler 分块通过 CPU 验证；不证明 Qwen/TP 正确。对应实现随后记录于 `b734b0b797d58e9b5e470dec420c187709d4f4fd`。

原始 `cpu-test-results.xml` 与旧说明保存在工作区 `output/rfc-cleanup-20261115/`；旧文档也可从 Git 历史追溯。原始 XML、运行日志及发布记录不放入 RFC 目录。

## 2026-11-16 CPU 部署验证（历史）

2026-11-16 首轮修正已推送，服务实现 #4 已合入，文档分支的 18 项真实 Linux 集成已通过；后续发现的退出竞态已本地修正，尚未推送。最新状态见下方“第二轮托管 CI 与退出竞态”，本节原有结果仅代表当时的 Windows 验证快照。

状态：本地阶段性验证，完整 CPU 集成尚未完成。2026-11-16，Windows + CPython 3.12.13；基线为 `2d61a9c8aa6eaf7eb6a928b1331f67418b5bd79b`，以下结果包含 `feat/rfc-cpu-deployment` 工作区未提交的实现。新改动没有远程 CI 结果。

最新基础套件 **268 passed in 90.51s**，零失败、错误或跳过。命令为 `python -m pytest -q tests --ignore=tests/integration --strict-markers --junitxml=../../output/examples-markdown-20261116/cpu.xml --basetemp=../../output/examples-markdown-20261116/pytest`；原始报告仅保存在工作区，CI 报告由 Actions artifact 保存。耗时是单次正确性运行记录，不作性能比较。

Ruff、compileall、6 项 CI 报告校验器测试及 actionlint 通过。最终 wheel 重新构建、独立目录安装，在源码目录外通过 8 项 CLI 检查：公开/内部 help、runtime-info、旧入口拒绝、两类配置 plan；未安装 torch、transformers、triton、flash_attn。Windows console launcher 限制仍在，Linux console 与 18 项真实 router/SSH 集成仍待 CI。

## 统一启动与测试目录整理

公开入口统一为 `serve -f`，查询使用 `serve plan/status/logs/down`；内部 `_worker` 只启动单 worker。CLI 测试验证参数错误、两种拓扑、前台/后台生命周期及管理分发；实际本地 helper→supervisor→HTTP worker 验证内部入口与独立 checkout 的来源检查。Controller 的 router 探测仍为注入，不作真实 router 通过声明。

测试从根目录的分散文件和 `integration/cpu_linux` 合并到按职责组织的 `tests/`。布局、vLLM 对照提交与运行命令见 [测试目录指南](../tests/README.md)。按迁移映射逐项比较，迁移前后均为 **285 个相同用例**：267 个基础用例与 18 个 Linux 集成互不重叠，合并覆盖全部用例。共享数据与进程夹具改从 `tests.helpers` 导入，不从另一个测试模块导入。证据：工作区 `output/serve-unification-20261115/collection-comparison.json`、`organized-cpu.xml`、`wheel-smoke.json`。

统一入口回归期间，Windows ledger 替换问题再次出现；修复前两轮完整测试均为 260 通过、1 失败（92.06s / 88.44s）。随后使用“保持旧 state.json 的读句柄，再原子替换”稳定复现 `WinError 5`。`deployment/state.py::atomic_json` 对 Windows 的 5/32/33 错误最多重试一秒，期间保留旧 ledger；持续拒绝或其他权限错误继续上抛，清理临时文件。6 项新增回归覆盖短暂占用、永久拒绝和实际读句柄；修复后状态/controller 16 项通过，迁移前完整 267 项通过（89.45s），当轮测试目录迁移后 267 项通过（75.50s）。未跳过失败断言，也不宣称解决所有访问拒绝原因。证据：同一工作区目录中的 `atomic-repro-before.json`、`atomic-repro-after.xml`、`cpu-tests.xml`、`cpu-recheck.xml`、`final-cpu.xml`。

## 目录清理复测

`docs/rfcs/` 仅保留两份 RFC 和索引；7 个示例迁至 `examples/serve/`、`examples/deployment/`，当轮同步了 PowerShell 启动脚本路径；现已改为 Markdown 内嵌示例，详见后文。全仓 85 个本地 Markdown 链接存在，18 项 Linux 集成仍仅完成收集。

首次全套为 **240 通过、1 失败 / 72.01s**：`test_controller_manages_real_cpu_worker_after_helpers_exit` 中 supervisor 原子替换 `state.json` 遇到 Windows `WinError 5`（访问拒绝），没有样例路径缺失。该用例单独复测通过（11.99s），随后完整复测得到 241 项通过（83.96s）。当时没有修改或跳过该用例的断言，也没有改动生产状态文件实现；当时未定位触发原因，复测通过不能视为修复；后续复现与修复见下节。失败与复测原始报告分别保存在工作区 `output/rfc-cleanup-20261115/cleanup-junit.xml`、`process-recheck.xml`、`cleanup-rerun-junit.xml`。

## RFC 一致性核查与兼容性修复

RFC-0001/0002 已分开记录历史基线、方案状态、实施状态与验证状态；修正 executor 归属、ACK/forward 顺序、同步阶段接口、namespace、ledger 状态和 STOPPED 记录保留策略。Roadmap 同步当前 CPU 范围；NIXL、显存与真实数据通路的未实现要求仍保留，没有通过缩小原设备 Gate 消除差异。

发现的实际兼容性缺陷是：项目声明 Python `>=3.10,<3.13`，模型指纹与 router 收据却调用了 [Python 3.11 新增的 `hashlib.file_digest`](https://docs.python.org/3.11/library/hashlib.html#hashlib.file_digest)。在 3.12 测试中移除此 API，两个路径均先复现 AttributeError，再改用 `utils/hashing.py::sha256_file` 的 1 MiB 分块 SHA256；原始内容摘要语义保持不变。

针对性回归 2 项通过，并纳入当时 241 项全套结果：模型文件修改会改变指纹；router 收据匹配时通过、二进制被修改后拒绝。独立 wheel 还检查了空文件与 2,250,000 字节跨块文件的摘要。工作区证据为 `output/rfc-cpu-20261115/hash-compat-before.xml`、`hash-compat-after.xml`、`wheel-rfc-review-smoke.json`（不随仓库发布）。这证明具体缺陷已修复，不代表完整 Python 3.10 环境已验收。

此前 `deploy plan` 非法配置退出码从 2 变为 1 的回归已修复，相关用例仍在全套测试中。

## 已验证的行为

| 范围 | 实际执行和证据边界 |
|---|---|
| T2-01 配置规划 | 两类 YAML、严格字段与类型、角色、IP/GPU/端口冲突、确定性参数数组及 CLI 拒绝；`tests/deployment/test_planner.py` |
| T2-02 实例隔离 | instance/generation 参数传递、真实 CPU SharedMemory 不冲突；未证明 CUDA/NCCL 资源隔离 |
| T2-03/04 进程管理 | 固定 helper 请求、实际 detached supervisor/worker、重复启动停止、错误 owner/PID 身份拒绝、子进程清理、脱敏日志、预留冲突、延迟 start 的取消 nonce；`tests/deployment/test_helper.py` |
| controller | 全节点 preflight 先于启动、router 最后启动、generation/模型不匹配拒绝、启动回复丢失后回滚、不可达资源保留后重试、router→D→P 停止顺序；`tests/deployment/test_controller.py` 使用注入的 RPC/HTTP，不是真实网络/router 证据 |
| 实际 CPU 服务链路 | controller→独立 helper→supervisor→实际 HTTP worker；helper 退出后仍能请求，重复 up 不增进程，logs/down 可用；`tests/deployment/test_processes.py` 的 router 探测明确为模拟，未验证 router 转发 |
| T2-06 角色 HTTP | P/D 独立严格 schema、内部凭据、request ID、P generation、有效期、元数据大小；未初始化 connector 不能 ready，最终响应不能带内部 KV 字段；`tests/server/test_stage_http.py` |
| 模型身份 | 对实际文件字节计算权重/config、tokenizer、模板和 RoPE 摘要；测试使用小型字节夹具，不是实际模型；部署 preflight 与启动元数据一致性有校验 |
| 运行包来源 | `runtime-info` 报告实际导入包的路径、Git revision 和代码修改状态；helper 对自身与实际 worker 入口分别检查，拒绝异地包、错误提交和未提交代码。`tests/test_runtime_identity.py` 在临时、已提交 checkout 中验证；模型/进程集成也使用这个检查 |
| T2-09/11 资源协议 | 描述符布局/身份/摘要、D 自有块映射、尾块与 L=1、lease 预算、ACK/读取完成顺序、到期 fence/隔离；`tests/kv/test_kv_protocol.py` |
| 服务周期维护 | 无 HTTP 流量时仍在引擎所有者线程处理过期/ACK；读取未结束不释放，不能 fence 时保留 allocation 并使服务不可用；`tests/server/test_lease_service.py`。已接入下述阶段控制，但没有真实 NIXL 证据 |
| T2-12/13 的 CPU 阶段控制 | `StageEngine` 使用实际 Scheduler/BlockManager；P 源块由 lease 保留，D 预留自己的私有块且不发布到 prefix cache。CPU 数组实际复制与计算事件用于验证导入完成前不 forward、L−1 恢复、原始预算、EOS/length/usage、与完整 Prefill 基线输出一致；`tests/engine/test_stage_engine.py` |
| 阶段异常与回收 | 复制/摘要/ACK/计算失败、客户端断连、已消费 lease 重放、prompt 内容不匹配、预算耗尽均有测试。无法 fence 时保留目标或计算占用块，确认 fence 后才释放；服务保持不可用直到重启。CPU fence 事件不能代替设备 fence |
| RFC-0001 回归 | 既有服务/CLI 用例、实际 CPU worker 退出、Scheduler/BlockManager 边界、抢占、prefix 复用与引用回收 |

`nano-xpu serve plan/up/status/logs/down` 已有入口。`up` 在版本占位未替换时拒绝启动；所有角色完成 preflight 后才启动 worker，再核对其身份与能力并启动 router。生产 P/D 后端尚未实现，`NanoEngine.start()` 明确拒绝 P/D，不会以测试引擎或完整 Prefill 伪装成功。

当前运行来源验收要求 worker 和 helper 从 profile 指定的干净 Git checkout 导入，可通过该 checkout 的 editable 安装配置；没有构建来源信息的独立 wheel 不能通过这一部署检查。文档修改不影响代码清洁状态；`nanoxpu/` 或 `pyproject.toml` 的未提交变更会被拒绝。CLI 帮助与一般 wheel 安装测试不受影响。

## 上游合同核查

本次 router 证据固定为 `vllm-project/router@07c20da66c255ba65a97ab531f9fb5f60413a7d4`，没有使用上游工作区修改。以上 Nano-XPU 结果来自前述基线加本地未提交实现，不是两个已发布版本的兼容性结论。

[`src/routers/http/vllm_pd_router.rs::prepare_prefill_request`](https://github.com/vllm-project/router/blob/07c20da66c255ba65a97ab531f9fb5f60413a7d4/src/routers/http/vllm_pd_router.rs) 同时写入 `max_tokens=1`、`min_tokens=1` 和 `stream=false`，本地 Prefill schema 已纳入这个输入。真实 router 的字段透传、token 预算和不重放行为仍需二进制集成测试。

[`src/protocols/spec.rs::ChatCompletionRequest`](https://github.com/vllm-project/router/blob/07c20da66c255ba65a97ab531f9fb5f60413a7d4/src/protocols/spec.rs) 序列化时还会带上九个默认布尔字段，包括 `logprobs=false`、`ignore_eos=false`、`skip_special_tokens=true`。服务只接受与既有行为一致的固定值；相反值及整数冒充布尔值被拒绝，没有因此开启 reasoning、hidden-state 或 logprob 功能。

`.github/ci/build_router.py` 已编写，固定源码、Cargo.lock 和 Rust 1.95.0，构建后生成二进制 SHA256 与源码提交收据。Rust 版本来自同提交的 [`.buildkite/test-ready.yml`](https://github.com/vllm-project/router/blob/07c20da66c255ba65a97ab531f9fb5f60413a7d4/.buildkite/test-ready.yml)。`tests/integration/` 共 **18 项** Linux 集成用例，**尚未构建或运行，不能标为通过**：

- 8 项真实 router 用例：单/双 worker、P/D metadata/token 预算、P/D 失败或 429 不重放、客户端断连后继续服务。
- 7 项 SSH/controller 用例：严格 host key 正反验证、真实 SSH→helper→supervisor→worker/router、重复 up、独立 CLI 恢复 status/logs/down、preflight/worker/router 启动失败清理、P/D 能力拒绝和有序停止。
- 3 项 router→HTTP StageEngine→CPU 数组用例：L=1/5/17、原始预算、完整 Prefill 基线输出相同、结束后资源归零。P/D 分别运行在同一测试进程中的独立引擎线程，KV 是独立 NumPy 数组，router 为外部真实二进制；没有跨进程 KV 传输结论。

新增 StageEngine HTTP fixture 已在 Windows 实际监听 localhost，直接请求 P、取得 metadata 后请求 D，三组输入全部通过；证据为工作区 `output/rfc-cpu-20261115/stage-http-network.json`（不随仓库发布）。该检查没有运行 router，不能计入上述 Linux 集成通过数。

P/D controller 正向用例在测试内部注入 `cpu-test` 期望能力，与 worker 实际报告一致；同时断言生产 YAML schema 拒绝该值。它验证编排控制，不通过伪报 NIXL 能力或新增生产模拟开关获得成功。合部恢复 CLI 使用正常 profile，P/D 测试 profile 不用于生产 CLI。

工作流已加入必跑 `cpu-integration` job，并纳入 `ci-gate` 的三个必需依赖。SSH 测试密钥和 private state 位于独立临时目录，不在上传路径内；上传限于构建来源、help、日志、安装清单和 JUnit。当前只有静态语法检查，尚无本批托管 CI 结果。

[`src/server.rs::build_app` 的路由注册及 `list_workers_rest`](https://github.com/vllm-project/router/blob/07c20da66c255ba65a97ab531f9fb5f60413a7d4/src/server.rs) 提供 `/health` 和 `/workers`，没有自身 `/ready`。controller 核对完整 worker URL/角色和健康标记；`--health-check-endpoint /ready` 是 router 检查后端 worker 的地址。这项实现当前只经探测夹具验证。

## 2026-11-16 待验收项（历史）

1. 在 Linux 构建固定源码 router，实际执行上述 18 项集成，记录通过或修复真实失败。当前 Windows 无可用 Linux 环境，collect-only 不是运行证据。
2. 发布前提供最终 diff/PR 预览；用户确认后运行新 CI，核对 job、gate 和制品，再回填托管结果。不得用 skip 处理缺少的 router 或 SSH。
3. 远程 CI 若暴露实现、协议或 Linux 生命周期问题，应修复并复测；不能沿用原 main 的绿色结果覆盖本批修改。
4. CUDA/Qwen、NIXL GPU 传输、TP 和跨机真实 P/D 保持设备 Gate，不能由本报告宣布完成。

## 2026-11-16 包名与测试模块对应整改

源码迁移到 `nanoxpu/`，发行包与 CLI 为 `nano-xpu`；更新所有导入、子进程入口、来源检查和安装元数据。测试使用 server/engine/deployment/kv 对应源码，根级 CLI 与 runtime_identity 测试回到 tests 根目录，共享夹具改为 helpers。迁移前基线为上一节 267 项通过；新命名的完整 CPU 复测 **267 passed / 67.72s**，零失败、错误或跳过；迁移前后 **285 个相同用例**，其中 18 个 Linux 集成仍仅收集。47 个生产 Python 文件逐个与迁移前版本对照，只发生包命名及安装提示替换。新 wheel 独立安装后确认包名、入口、包文件清单和旧包缺失，SamplingParams 导入及 8 项 CLI/plan 检查通过，无加速器依赖。上游来源名称仍保留，实际运行入口不保留旧包别名。

本轮首次完整测试为 **266 通过、1 失败 / 103.64s**：`tests/server/test_app.py::test_real_http_subprocess_and_same_port_restart` 在第二次启动后的退出等待超时（10 秒），服务日志出现 Windows Proactor 的 `WinError 10054` 连接重置。单项诊断复测 1 passed / 3.98s，随后完整复测得到上面的 267 项通过；未修改断言、延长超时或跳过测试。尚未稳定复现或定位该间歇退出问题，复测通过不代表修复，也不能证明包改名是原因。失败报告、日志与复测均保留在工作区 `output/nanoxpu-rename-20261116/`：`cpu.xml`、`pytest/test_real_http_subprocess_and_0/cpu-server.log`、`http-recheck.xml`、`cpu-recheck.xml`；另有 `collection-comparison.json`、`source-equivalence.json`、`wheel-smoke.json`。这些原始产物不放进 RFC 或源码包。

## 2026-11-16 示例全部改为 Markdown

`examples/` 仅保留 `server.md` 和 `deploy.md` 两份文档，分别汇总服务代码与部署配置；YAML、Shell 和 PowerShell 嵌入带 filename 标注的代码块。`tests/helpers/examples.py` 把文档代码提取到临时目录，生产 planner 仍只接收 YAML。CI 源码外的安装包 plan、配置测试、HTTP 请求和 PowerShell 启动均使用提取结果，不维护第二份脚本。

新增目录约束测试后，**286 项可收集：268 项基础 CPU 全部通过（90.51s），18 项 Linux 集成仍未运行**。原有 285 项全部保留；新增一项验证目录仅 Markdown 且 7 份代码均可生成。两份 Bash 代码块通过语法检查，配置启动 wrapper 的参数传递通过；真实模型仍未验证。静态检查、实际 gate 64 种组合及 117 个本地 Markdown 链接通过。证据保存在工作区 `output/examples-markdown-20261116/` 的 `cpu.xml`、`collection-comparison.json`、`shell-checks.json`。前述 Windows 间歇退出超时未在本轮出现，根因仍未定位。

## 示例收敛为两份文档

按最新目录约定，examples 只保留 `server.md`（四段服务启动/请求代码）与 `deploy.md`（三段 YAML）；原 README 和两个子目录已删除。提取器支持一份文档中的多个命名代码块，生成路径保持不变，CI 无需保存独立脚本。7 段代码与合并前逐字一致，19 个章节链接通过。此次运行目录约束、CLI、planner 与 HTTP 相关测试：**98 passed / 14.70s**；没有再次运行完整套件，最近一次完整结果仍为上文的 268 项通过。当前 112 个本地 Markdown 链接与 gate 64 种组合通过。证据：工作区 `output/examples-two-docs-20261116/targeted.xml`、`checks.json`。

## 首次托管 CI 与修正

2026-11-16，包名迁移 [PR #2](https://github.com/yangjingo/nano-xpu/pull/2) 与测试布局 [PR #3](https://github.com/yangjingo/nano-xpu/pull/3) 的 static、43 项 CPU 测试及 ci-gate 全部通过并已合入。服务实现、Linux CI 和文档 PR #4–#6 尚未合入。

[服务实现首轮 CI](https://github.com/yangjingo/nano-xpu/actions/runs/43783212580) 在 Ubuntu 24.04 / CPython 3.12.16 得到 **266 通过、2 失败**。进程清理路径对已杀死、等待父进程回收的 zombie 孙进程调用 wait，超时后提前中止，无法继续清理父进程；恢复路径读取 zombie 环境还可能遭遇 AccessDenied。现在发现子进程时排除 zombie，强制停止等待超时后重新核验是否仍存活；活进程、身份变化和权限错误仍按原规则拒绝。新增回归在修复前为 2 失败、2 通过，修复后验证已退出子进程不阻断父进程清理，存活或无权限的进程仍报错。

另一失败来自测试把“允许 fence”当成“复制线程已经完成”。测试改为等待 finished 事件再允许 fence，然后执行非阻塞 tick；生产 StageEngine 的完成判定、隔离与释放条件保持不变。修正提交 `2feaa0d98fe9d709cb971dfcd072e2e9a2d44770` 在 Windows / CPython 3.12.13 的针对性 **49 项通过（17.55s）**，完整基础套件 **272 项通过（72.44s）**，零失败、错误或跳过。证据为工作区 `output/pr-split-20261116/fix-before.xml`、`fix-targeted.xml`、`fix-cpu.xml`；Linux 修正结果待重新执行，不能由 Windows 结果代替。

[Linux 集成首轮 CI](https://github.com/yangjingo/nano-xpu/actions/runs/43783218206) 已成功构建固定源码 router，18 项实际执行得到 **8 通过、10 失败**；[文档分支同轮 CI](https://github.com/yangjingo/nano-xpu/actions/runs/43783224508) 为 **11 通过、7 失败**。两轮均未通过 ci-gate，差异不能解释为协议问题已经解决。

- router 转发的 `expires_at` 从 `1794791073.3999841` 变为 `1794791073.399984`，导致元数据精确比较失败；StageEngine 同轮有两项 descriptor 不兼容失败。固定 [router 提交的 Cargo.toml](https://github.com/vllm-project/router/blob/07c20da66c255ba65a97ab531f9fb5f60413a7d4/Cargo.toml) 只为 serde_json 显式开启 preserve_order。本地构建脚本补充 `serde_json/float_roundtrip` 并写入收据，保留原始源码、Cargo.lock、精确比较和期限校验。[serde_json 的说明](https://github.com/serde-rs/json/blob/v1.0.145/Cargo.toml) 明确该选项保证 f64 经 JSON 往返后不改变，并增加浮点解析成本；本项目尚未测量吞吐影响。它是否消除本轮真实 router 失败须由重跑确认。
- 七项 SSH 用例均被 sshd 以 `bad ownership or modes for directory /tmp` 拒绝。夹具私有临时目录迁到当前用户 home 下，继续使用 0700 目录、0600 authorized_keys、`StrictModes yes` 和严格 host key 校验；目录仍不在 artifact 上传范围。未关闭 SSH 检查来绕过失败。

修正后的 Ruff、compileall、6 项 JUnit 校验器测试通过；18 项集成可收集，但修正后的真实 Linux 构建、SSH 和 router 测试仍待推送后执行。只有三项 job 及 ci-gate 全部成功才能继续合并。CUDA、真实模型与生产 NIXL/P/D 仍不属于这些 CPU 结果。

## 第二轮托管 CI 与退出竞态

上述首轮修正推送后，[服务实现 #4 的 CI](https://github.com/yangjingo/nano-xpu/actions/runs/43785860890) 在 Linux 得到 **272 项基础测试通过（22.86s）**，static、cpu 和 ci-gate 全部成功，已合入 main，merge commit 为 `06200d463a3ed70a8fcc4efaec002345251a03b0`。

[文档分支第二轮 CI](https://github.com/yangjingo/nano-xpu/actions/runs/43785859861) 的 static、cpu、cpu-integration 和 ci-gate 全部通过；真实 Linux router/SSH **18 项通过（42.63s）**，零失败、错误或跳过。构建收据确认启用了 `serde_json/float_roundtrip`。这证明该提交的真实转发、SSH 编排和 CPU 阶段集成通过，仍不是 CUDA、跨机 GPU 或生产 NIXL 的验收。

[CI 分支第二轮运行](https://github.com/yangjingo/nano-xpu/actions/runs/43785860377) 的真实 router/SSH 集成也已通过，但基础套件为 **271 通过、1 失败（27.50s）**，ci-gate 因此失败：`test_stop_wrong_owner_does_not_kill_worker` 已成功拒绝错误 owner，失败发生在 finally 中正确 owner 的停止清理，helper 返回 AccessDenied。相同基础实现另一轮通过，不能把它当成问题消失。

原身份读取先检查存活，再读环境与命令，进程可能在这两个步骤之间退出，Linux 的 `/proc` 字段随之变得不可读。本地独立修复 `43c70d4` 在遇到 AccessDenied 后重新读取进程状态：只有确认 zombie/dead 或进程已消失才按退出处理；仍存活时保留权限错误，不发送信号、不放宽 owner/PID 校验。四项确定性回归模拟状态检查与环境读取之间的退出，修复前 3 失败、1 通过；修复后相关 **34 项通过（24.59s）**，完整 Windows / CPython 3.12.13 基础套件 **276 项通过（91.51s）**。Ruff、compileall、actionlint 及 6 项 JUnit 校验器测试通过。

新修复尚未推送，Linux 退出竞态修正结果仍待 CI。为保持 PR 范围清楚，进程修复单独准备 PR，再由 CI 与文档分支继承；不以第二轮某一分支的绿色结果覆盖另一分支已经暴露的失败。工作区证据位于 `output/pr-split-20261116/exit-race-before.xml`、`exit-race-targeted.xml`、`exit-race-cpu.xml`、`fix-pr5-cpu.log` 和 `fix-pr6-integration.log`。


## Atom Core 第一阶段 CI（2026-12-09）

实现提交：`5bfffdaddf03022ed63e3f89415d3e350ae3ed7d`。GitHub PR CI 使用合并测试提交，具体 SHA 见 Actions 日志。以下结果仅适用于该提交，不外推到后续修改。

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| static / 10K Gate | 通过，4,196 非空生产/构建配置行 | [Job](https://github.com/yangjingo/nano-xpu/actions/runs/48214732213/job/147999546981) |
| CPU + 安装后 inspect atoms | 283 passed，无失败/错误/跳过 | [Job](https://github.com/yangjingo/nano-xpu/actions/runs/48214732213/job/147999546664) |
| CUDA/Qwen、真实 PD/NIXL、完整 A0 | 未执行 / 未通过完整 Gate | [RFC-0003](rfcs/0003-agent-native-evolution.md) |

后续源码修订须重新运行 CI；CPU fake lifecycle 不证明真实设备释放或 CUDA Graph 安全性。


## Atom Core component refactor (2026-12-09)

The previous implementation `401147b7632d0b42d54e979b9fd82e79c8002007` passed [static](https://github.com/yangjingo/nano-xpu/actions/runs/48215462572/job/148002194037) (4,244 nonblank lines) and [CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48215462572/job/148002194717) (287 passed). Subsequent component changes invalidate that evidence for the new head. Follow [PR #8 checks](https://github.com/yangjingo/nano-xpu/pull/8/checks) for fresh results. Component tests cover injected startup/close, operator wiring, physical KV views, graph invalidation and step control. No real GPU/NPU or production PD acceptance has been performed. Full A0 remains open.


## Atom Core second-stage verification (2026-12-09)

- [8f7b5e9](https://github.com/yangjingo/nano-xpu/commit/8f7b5e96769148849912f57902b43349ea60626e): [static](https://github.com/yangjingo/nano-xpu/actions/runs/48245878637/job/148104268823) passed, **4,962** nonblank production/build/config lines; [CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48245878637/job/148104268571) **325 passed**, no failures/errors/skips. Full integration is separate; newer commits require fresh CI.
- Local CPU: PyTorch 2.10.0+cpu, FP32/BF16 x SiLU/Mul, RMSNorm, Add-RMSNorm/residual, RoPE: 8 checks passed on synchronized copies of the vendor code after the FP32 residual alias fix. The script is tests/manual/pointwise_cpu.py. Local container cannot clone GitHub due to DNS; no claim of complete local checkout regression.
- Host composition f85e9ec adds actual host binding and CPU fake runner regression. Latest CI must be checked independently; production CUDA/NPU, TP/Graph, PD/NIXL and full A0 remain open.

## 2026-12-09 第三阶段 Atom Core

固定提交 `a80a138`：342 CPU passed，0 failure/error/skip；static 通过，5,463 行。`8fc91dc`：342 passed，1 failed（进程退出竞争）；`6cbc604` 新增退出竞争保护与回归测试。完整最新提交的 CI 尚需通过；旧 integration 被后续提交取消不能算通过。源码归属审计见 `nano-xpu inspect inventory`。不代表真实 CUDA/TP/Graph/PD 或全局 RSI 事务验收。

## 2026-12-09 第四阶段 RSI Apply

固定提交 `8c930ab`：363 CPU passed（0 failure/error/skip），Static passed，6,196 行；[CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48305565491/job/148309184668)、[Static](https://github.com/yangjingo/nano-xpu/actions/runs/48305565491/job/148309184162)。真实 CPU spawn 验证 Rank 协议，CPU provider 验证实际 Worker 入口、Host、HTTP Codec 与 Scheduler 变更。`e73497b` 的一次 Supervisor 退出竞争导致 1 failure；`b92571d` 新增对短暂 AccessDenied 的有界重试与故障测试。最新 CI 单独验收。TP collective-bearing changes、真实 CUDA Graph、PD 及完整 A0 尚未验收。

## 2026-12-09 第五阶段 RSI Source / Recovery

固定提交 `9788856`：**377 CPU passed**（0 failure/error/skip），Static passed，**6,607** 非空第一方生产/构建/配置行。[CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48314766356/job/148341279143)、[Static](https://github.com/yangjingo/nano-xpu/actions/runs/48314766356/job/148341278726)。测试包括可信源码版本、候选拒绝与旧版本恢复、持久化 Commit/Abort、真实 CPU 子进程存活拒绝、CPU 假设备 Host 重启验收。集成任务状态独立核查。旧提交因新推送被取消不算通过。TP 在线 collective Graph/KV 重建及真实 CUDA/PD 未验收；restart_group 是保守恢复策略，不替代设备验收。

## 2026-12-09 第六阶段 Repository Evolution

上一轮 [f301588 完整 CI](https://github.com/yangjingo/nano-xpu/actions/runs/48315450354) 通过。第六阶段 [28bf324 static](https://github.com/yangjingo/nano-xpu/actions/runs/48342006263/job/148439023192) 通过、7,235 行；CPU 389 passed/4 failed，旧 Process 桩缺少 create_time，00f256b 修正桩后重新验收。新增整仓 evolution stage/verify CI 步骤、真实子进程基线测试以及 Controller 故障注入测试。尚未核实最新完整 CI；未执行真实生产多节点 rollout 或 GPU/TP/PD。详见 RFC-0003 §4.12。

## 2026-12-10 第七阶段 Unit Runtime / NodeAgent

[9949d6f complete CI](https://github.com/yangjingo/nano-xpu/actions/runs/48342677216) passed: 393 CPU cases and repository verification gate. [51263ed CPU](https://github.com/yangjingo/nano-xpu/actions/runs/48495705546/job/148977490611) succeeded with 398 cases and repository gate. [3130afd logs](https://github.com/yangjingo/nano-xpu/actions/runs/48496241509/job/148979301843) recorded 401 passing cases but job was canceled by superseding pushes. [5caeac1 static](https://github.com/yangjingo/nano-xpu/actions/runs/48496572773/job/148980417874) passed at 7,611 lines. Latest NodeAgent distribution and localhost SSH test require fresh CI. No actual production rollout or native device validation claimed.

## NVIDIA Qwen3 验收

在 Linux NVIDIA 主机的干净 checkout 运行脚本。先准备与驱动匹配的 CUDA
PyTorch、NCCL、Triton、FlashAttention，以及本地
[Qwen3-0.6B safetensors](https://huggingface.co/Qwen/Qwen3-0.6B) 快照。
安装仓库的 `server` 和 `deploy` extra，确保 `curl` 和 `nvidia-smi` 可用。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tests.manual.nvidia_acceptance /models/Qwen3-0.6B \
  --output artifacts/nvidia-tp1-eager
```

这是单卡 eager 验收。脚本先计算 Hugging Face CUDA greedy 参考，再用
Nano-XPU 的实际 `LLM` 对比短、长输入的生成 token。随后通过真实 CUDA
worker 和 `curl` 检查模型注册、HTTP 输出与 token 计数、单 rank SSE、
进程停止及同端口重启。结果和失败原因都写入 `report.json`，同时保存 worker 日志。

单卡 CUDA Graph 用 `--graph --output artifacts/nvidia-tp1-graph` 重跑。
双卡 NCCL 用 `CUDA_VISIBLE_DEVICES=0,1` 和 `--tp 2 --output artifacts/nvidia-tp2-eager`。
要把公开 `nano-xpu serve -f` 和 Router 也纳入验收，再传入
`--cluster-config ./cluster-colocated.yaml`，并按 [部署配置](../examples/deploy.md)
准备同一台主机上的 localhost SSH、同一权重与提交、匹配的 TP/Graph 设置
及带来源记录的 Router。每次使用新的输出目录。

合部脚本用于采集 CUDA S1 的部分证据。忙碌及故障注入、真实设备 P/D、
跨机和其它 A0 项按各自的 RFC 条目验收。脚本在没有 NVIDIA 的开发机只做
语法和接口检查，设备结果待 NVIDIA 主机回填。

## Real Qwen3 CPU acceptance

Use `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca`.
The weight SHA-256 must match `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
Both the HF reference and the service use the same chat template with
`enable_thinking=False`. The HTTP model alias remains `qwen-cpu`.

The Linux integration job tests both `nano-xpu serve MODEL --device cpu --detach`
with the local helper and `nano-xpu serve -f … --detach` with the example CPU
profile and localhost SSH. Both verify checkout and model provenance.
After `serve status` reports readiness, both JSON and SSE curl requests go through the returned
Router URL. The test checks the text and generated token count against the
HF-verified reference. It checks the streamed text, finish reason and final
`[DONE]` marker. After inference it drains the recorded generation twice
under the same transaction, requiring an identical receipt, HTTP 200 on
`/health` and HTTP 503 on both `/ready` and new worker requests. It then
calls `serve down` and verifies both roles stopped and both HTTP ports closed.
The run publishes `real-cpu-serve.xml` and a `real-serve-report.json` for each entry point.
See the [serve and curl example](../examples/server.md#qwen3-cpu-启动与请求).

[Linux CPU run 49128780375](https://github.com/yangjingo/nano-xpu/actions/runs/49128780375)
tested checkout `8a2302337545f1f54872eb03cc9c01640edf5b0f` with both CLI and
YAML entry points (2 passed, 0 skipped). In each deployment the Router and
Worker reported ready. JSON and SSE returned `The capital of France is **Paris**`
at the 8-token limit, matching the reference. Both streams ended with
`[DONE]` after 8 content chunks. Each shutdown reported STOPPED and closed
both HTTP ports.

[Earlier YAML-only run 49126456529](https://github.com/yangjingo/nano-xpu/actions/runs/49126456529)
tested checkout `5c59c4fe3cf73b941e0fa46934a252f50f42d1c4` with PyTorch 2.7.1+cpu
and Transformers 4.57.6. The Router and Worker both reported ready. With
`temperature=0` and `max_tokens=8`, the Router returned
`The capital of France is **Paris**` for both requests. The 8 SSE content
chunks were followed by `[DONE]`. Both responses ended with `length` at the
token limit. After shutdown both roles reported STOPPED and both HTTP ports
refused connections. This was a single-host test using localhost SSH.

Run Python 3.12 on a CPU host and install the versions in
`tests/requirements-real-cpu.txt`, including the CPU PyTorch wheel shown in
the README. Download the fixed checkpoint from the same quick start, then run:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m tests.manual.real_cpu ./qwen-cpu --report real-cpu.json
```

The test uses three prompts: a short completion, a multi-page completion, and
a chat message. Hugging Face and Nano-XPU use FP32 argmax, repetition penalty
1.0 and the same EOS. The comparison checks every emitted token, then validates
batched and repeated-prefix execution, an independent candidate forward before
Apply, rejection of a candidate that throws during forward, durable decisions,
and reference counts after requests finish. The same script launches the CLI
and a real HTTP worker. Pass `--router PATH` to test the pinned vLLM Router
against that worker. CI builds the Router from its reviewed Cargo.lock and
runs the extended check on Linux.

### Historical Qwen2.5-0.5B-Instruct baseline

Local result on 2026-12-10, Windows x64, i7-1260P, Python 3.12.13,
PyTorch 2.7.1+cpu, Transformers 4.57.6 and four Torch threads:

| Long prompt | Prefill tokens per step | TTFT | TPOT | Output tokens/s |
| --- | --- | --- | --- | --- |
| Cold | 128, 128, 76 | 2,086 ms | 117 ms | 2.75 |
| Same prefix | 76 | 540 ms | 112 ms | 6.04 |

Single-request timings, one measured run per row after model warmup.
Sampled peak RSS was 2,626 MiB. GQA Apply took 142 ms and failed-candidate
rollback took 26 ms on those inputs. Both preserved the model and KV buffer
objects. CLI and HTTP produced the expected text, including the chat response
“The capital of France is Paris.” Router and native build run in the Linux
CI job, and device acceptance remains separate.


### CUDA RSI 验收顺序

在同一个干净提交上使用本地 Qwen3-0.6B 完整权重，安装环境见上面的 NVIDIA 验收说明。
四次运行各写独立目录。每次先核对 HF greedy token，再检查真实 Worker 的 curl 和同端口重启。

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

部署 profile 可用 `runtime.expected_packages` 指定需要核对的版本，例如 `{torch: "2.7.1+cu128", transformers: "4.57.6"}`。

每次归档 `report.json`、Worker 日志、GPU 型号、驱动、依赖版本和提交。TP collective 内故障、设备挂死恢复、P/D 传输和多机恢复需要专门的设备故障测试；以上四项分别判定。


### 复现 CPU RSI 冷验和配置实验

```bash
export MODEL=/models/Qwen3-0.6B
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m tests.manual.real_cpu "$MODEL" --report real-cpu.json --reference-output hf-reference.json
nano-xpu evolve campaign "$MODEL" --reference hf-reference.json --output trials
```

也可固定调度参数，实测 Agent 提交的逻辑代码。以下命令比较内置 GQA、单页直接读取和连续页直接读取。

```bash
nano-xpu evolve campaign "$MODEL" --reference hf-reference.json --output gqa-trials \
  --provider tests/manual/cpu_gqa_page_view.py --provider tests/manual/cpu_gqa_full_pages.py
```

`trials/trials.json` 保存每轮耗时与正确性；`selection.json` 引用首个冷验通过的候选。
用 `LLM(..., track_trial=True).export_trial(path)` 归档运行中的候选后，也可单独运行
`nano-xpu evolve verify-trial path/trial.json --model "$MODEL" --reference hf-reference.json --receipt cold.json`。
收据要求新路径，运行环境和模型须与归档匹配。公开部署可在 profile 的 `engine` 下配置
`track_trial: true`，在带凭据的 `GET /internal/atoms` 中读取 `runtime.trial`。


<a id="cpu-feedback"></a>

### CPU GQA 两轮反馈实验

使用上方的 `MODEL`、线程设置和独立 HF 参考，在仓库根目录执行：

```bash
nano-xpu evolve campaign "$MODEL" --reference hf-reference.json --output feedback-trials \
  --proposer tests/manual/cpu_feedback.py --rounds 2
```

只运行已经审查的本地脚本和源码，子进程不是安全沙箱。输出目录必须不存在。
每轮从相同的内置基线启动引擎，先核对参考 token。脚本通过 stdin 接收
`N/request.json`：版本 1、组件、基线、提案脚本和参考摘要、用例数、轮数预算、
当前轮次和上一轮结果（首轮 `previous=null`）。脚本须在 60 秒内退出，
stdout 只输出一个不超过 1 MiB 的 Python Provider 文件（入口 `build(deps)`）。
仅支持 `cpu_gqa`，1 至 16 轮，不与 `--provider` 混用。该模式不按速度排名。

每轮保存 `N/candidate.py`，在 `trials.json` 记录源码摘要、行数、耗时和结果。
示例首轮注入 prefill 错误，必须看到 `rejected` 和 `baseline_verified=true`；
第二轮脚本检查错误原因及恢复证明，才返回单页读取实现。检查
`2/<identity>/cold.json` 中的候选身份、参考摘要和两条用例。首个通过独立冷验的
候选写入 `selection.json` 后停止。已知拒绝或冷验不通过可继续；预算耗尽、
脚本失败、基线漂移或无法证明恢复时非零退出，不生成选择记录。
这只验证反馈和验收机制，不代表外部模型完成了自主代码生成，也不触发部署。

### UnitRuntime registry revision

`UnitRuntime.snapshot()` and `UnitRuntime.plan_snapshot()` expose `registry_epoch`, a process-local monotonic revision for Unit registration and lifecycle changes. Mutators accept optional `expected_epoch` and reject stale writes. Separately, a Worker `Bindings.epoch` is the generation-scoped execution epoch: TP Prepare/Commit/Abort/Resume messages carry `base_epoch` and `target_epoch=base_epoch+1`; every rank checks the same base before apply and the target before acknowledging commit/resume. `ChangeJournal` persists both epochs and `query_decision(txid)` returns the durable decision/phase/identity/epoch tuple. This is coordinated within one engine generation, not a permanent counter across process restarts. Regression coverage lives in `tests/test_unit_runtime.py`, `tests/test_rank_change.py` and `tests/test_change_journal.py`.


### R5：TP epoch、KeepAlive 与 QueryDecision

- `Bindings.epoch` 是 generation-scoped 执行 Epoch。TP Prepare / Commit / Abort / Resume 消息携带 `base_epoch` 与 `target_epoch=base_epoch+1`；参与者在准备前校验 base，提交后校验 target。任一 rank Epoch 不一致时拒绝候选，无法确认回到共同 base 则整组 fail-stop。
- `coordinate()` 在慢速本地候选执行期间向参与者发送 KeepAlive；参与者在等待 Commit / Abort / Resume 时续租。确认阶段使用独立超时，避免候选准备耗时耗尽后续确认窗口。
- `ChangeJournal.query_decision(txid)` 返回 `unknown / pending / commit / abort` 及阶段、身份和 Epoch 元数据。参与者可通过跨进程 QueryDecision RPC 查询；协调者退出时由独立进程显式冷恢复。
- Frontend 和 Engine Apply 共用 colocated drain，支持拒绝、等待和受限协作强制中止；结果见下方 Drain 小节。排空上限、持久化回执与部署协议见下文。
- 回归覆盖：`tests/test_rank_change.py`（提交 / 撤回、慢执行心跳、Epoch 分歧 fail-closed、Commit ACK 丢失）与 `tests/test_change_journal.py`（QueryDecision 状态及 Epoch 校验）。


### R5 QueryDecision RPC

参与者在 KeepAlive lease 超时后通过 TP pipe 发送 `query_decision(txid)`；Coordinator reader thread 从持久化 ChangeJournal 返回 `unknown/pending/commit/abort`、identity 与 base/target Epoch。`pending` 续租，`commit/abort` 遵循持久化决策，`unknown` 或查询不可达时 fail-stop。查询不能替代 Resume。协调者失联时禁止旧 rank 自行恢复。覆盖测试位于 `tests/test_rank_change.py`。


### R5 Drain（colocated）

受信 Engine/Frontend Apply 在关闭 admission 后共用 drain：默认拒绝忙请求，wait_seconds 等待自然完成，force 对支持 complete_abortable 的非流式请求在 owner-thread step 边界协作取消，经 abort_request 同步设备并释放 Scheduler/KV 状态后才返回。被变更中止的 HTTP 请求返回 503 / Retry-After / ended_by_change。成功 Apply 返回 drain_outcomes，service.last_drain 保留最近一次 drain 的内存结果。force 超时或调用中断 fail-stop；不直接取消 native executor future。不支持协作取消的非流式 engine 拒绝 force，仍可 wait/refuse。流式请求的支持范围见下文。部署排空只等待自然完成，GPU 故障恢复仍有独立门槛。


R5 流式 Force Drain 补充：单 rank colocated SSE producer 使用 event-loop 停止信号，在途 next() 不被取消；等待 owner-thread iterator.close 完成后才允许 Apply。慢客户端的未发送帧可以丢弃，已开始 SSE 返回 ended_by_change 终止错误帧（HTTP headers 已发送，不能改写为 503；未开始的普通 HTTP 错误使用 503）。不发送虚假的 [DONE]。Wait 超时不取消旧请求；Force 超时 fail-stop。测试包含阻塞 native step、无消费者 backpressure 与 timeout。

<a id="r5-acceptance"></a>

### R5 事务与 Agent RSI 验收

2026-12-13 本地复验提交 `b2dae8592568a2215270d380faccb292b3ef25d8`，仅作历史对照。当前基线见 [Qwen3 合入验收](#cpu-p0-results)。

- CPU 测试 491 项全部通过，JUnit 校验无跳过。另有 8 项 CI 脚本测试通过。
  Ruff、compileall、atoms、inventory 检查通过，生产代码 10,240 / 12,000 行。
- Windows x64、Python 3.12.13、PyTorch 2.7.1+cpu、4 线程。
  Qwen2.5-0.5B-Instruct 固定 revision `7ae557604adf67be50417f59c2c2f167def9a775`。
  冷请求 prefill 分块为 128、128、76，前缀命中后只处理 76 个 token。
  写入 Commit 后进程退出，新进程重建目标并验证，在 epoch 1 记录 resumed。
  独立冷验两例均通过。HTTP 和 SSE 文本一致，SSE 收到 7 个分块并正常结束。
- Windows 应用控制阻止了锁定版 regex 原生模块及 CLI 启动器。
  本机使用 `regex==2026.5.9` 和 `python -m nanoxpu`，未修改仓库锁定的
  `regex==2026.12.8`。以上结果不覆盖完整锁定环境、真实多机和加速器。

`python -m nanoxpu inspect contracts --scope worker/cpu/tp1 --unit cpu_gqa`
列出声明、依赖、直接消费者、源文件影响与测试入口。省略过滤参数可获取 16 个
作用域中的 127 个位置，覆盖 65 份字面量声明。变更共享源文件时应取所有受影响作用域
的测试并集。稳定框架和原生依赖变更仍需重启。离线结果不提供运行实例或状态复用证明。

| 边界 | 复验入口 | 通过条件 |
| --- | --- | --- |
| TP 准备与决定 | `tests/test_rank_change.py` | 子进程或本地拒绝准备时均未执行候选。执行后拒绝恢复基线。丢 Commit ACK 时不得回滚已决定的版本 |
| 新组接管 | `tests/test_change_journal.py`、`tests/test_host_atoms.py`、`tests/manual/real_cpu.py` | 存活旧进程、错误代次、错误 epoch、缺 rank、错误计划均拒绝。真实 CPU 在写入 Commit 后退出，重建候选并校验独立参考，再确认 resumed |
| 本地排空 | `tests/server/test_drain.py`、`test_app.py`、`test_stream.py` | 关闭 admission，执行前写回执。阻塞中的 Worker 按所有相关策略限制执行，超时不释放仍在执行的请求 |
| 部署排空 | `tests/deployment/test_processes.py`、`test_evolution.py` | 真实本地 helper、supervisor 和合成 HTTP Worker 执行排空。多节点 RPC 夹具注入超时、错代及回执丢失，任一失败都不得调用 stop |
| 注入式 P/D | `tests/engine/test_stage_engine.py`、`tests/kv` | 租约和隔离区先完成安全清理，再关闭内层 Scheduler。设备传输另验 |

受信启动方可用 `create_app(..., drain_limits={"scheduler:prefill": DrainPolicy("wait", 2)})`
限制指定 Unit 的模式与时限，类型位于 `nanoxpu.server.drain`。策略按 refuse、wait、force 递增，
超过任一受影响 Unit 的上限都拒绝。回执位于
`$NANO_XPU_STATE_DIR/drains/<instance>/<generation>/<drain_id>.json`。
pending 代表未确认，empty、finished 或 aborted 仅描述排空结果，提交结果单独查变更日志。

冷部署要求基线 Worker 和 SSH helper 都支持新协议，且使用同一个节点私有状态目录。
缺少声明的旧 Worker 须先按正常停机流程更新。控制器在停止任何角色前核对所有合部
Worker 的事务、实例和代次，超时保留原组与账本。原请求自然结束后可通过
`evolve recover` 追认该事务并恢复基线。缺少安全证明时继续冻结。P/D 不走此流程。

2026-12-13 在 Windows x64、Python 3.12.13、PyTorch 2.7.1+cpu、4 线程上，
`1637869` 的 Qwen2.5-0.5B-Instruct 实验使用相同的长短输入和 HF 参考，每组热身一次、
计时三次。4 组调度配置和 3 个 GQA 实现均逐 token 一致。调度组选择 greedy、并发上限 2，
源码组选择内置 GQA。两组选中项均通过独立进程冷验。没有修改默认配置或部署候选。
本次未执行外部 Agent 自主生成多轮代码、Linux Router/SSH 集成、真实多机恢复及设备 Gate。

<a id="cpu-p0"></a>

## CPU P0：调度、变更与接管

**可替换的对象是已注册并保持原接口的实现。改动它所在的文件时，要另外检查所有使用该文件的组件。**
例如 `nano-xpu inspect contracts --scope worker/cpu/tp1 --unit cpu_gqa` 中，
`source_impact` 描述源码改动；`registered_replacement` 描述单个实现的替换。
这两个字段都不证明线上有可用的状态。实际执行前要在所属线程上调用
`LLM.prepare_change`，随后只调用一次 `execute_change` 或 `abort_change`。
期间执行过新的一步、配置变更、实例或工厂变化都会使准备失效。此 API 不接收任意远程代码。

| 验收对象 | 测试及判定 |
| --- | --- |
| Scheduler | `tests/engine/test_atom_scheduler.py`、`test_scheduler_regressions.py`：整批验证 prefill、decode 与抢占。检查等待队列、运行队列、前缀索引、空闲顺序、共享块引用，以及小批量下的调度上限。 |
| R1–R4 契约 | `tests/test_component_matrix.py`：16 个作用域、65 份声明、127 个位置。用模拟资源检查初始化失败、清理与重新构造。31 个空载替换和 4 个策略重绑还验证拒绝、恢复和成功提交；44 个执行组重启和 48 个冷重启要求重新分配资源。没有在 CUDA 或 P/D 硬件上执行这张表。 |
| CPU 组件 | `tests/manual/cpu_slots.py`：逐个替换 FFN、Batch、GQA、Dense、Pointwise、Sampler、ModelExecution、Step。记录实际调用，验证拒绝后、提交后和恢复基线后的 token，核对权重和 KV 地址。Warmup 从新进程启动时执行；另测 HostStep 和 Decode。探针转调用原实现，不是外部 Agent 生成的独立算子。 |
| R5 接管 | `tests/manual/real_cpu.py`：生成 8 步后，在决定落盘前、Abort 或 Commit 落盘后分别让进程退出。KV 容量或线程数不符时必须拒绝接管，且不得改写事务记录；新一代从 step 0 启动，前两种恢复基线，后一种恢复候选。用 HF 参考检查输出，并核对启动容量 2、有效并发数 1。 |
| 排空 | `tests/manual/cpu_drain.py`：真实 CPU 引擎在第一个 step 后等待测试信号，忙时默认拒绝；wait 保留旧请求，force 在步边界中止。检查持久回执、排空时的新请求、完成后 KV 归还和再次推理。部署侧 `tests/deployment/test_evolution.py` 注入回执与账本错误，缺证据不得停止原组。 |

复验命令见[真实模型 CPU](#real-qwen3-cpu-acceptance)和 [CI 指南](ci.md)。
本地报告中，`component_probes`、`active_drain`、`coordinator_takeover`、
`abort_recovery` 和 `cold_verification` 分别记录以上结果。Linux CI 在
`tests/integration/real_cpu_serve.py` 中另跑两种公开启动方式，产物见
`real-cpu-serve.xml` 和两个 `real-serve-report.json`。
单机 localhost SSH 不能证明跨机恢复。真实多轮 Agent 对照与任务扩展按
[R6.4、R6.5](roadmap.md#r6cpu-上的多轮代码实验)另行验收。

<a id="cpu-p0-results"></a>

### 2026-12-14 CPU P0/R5 合入验收

[PR #14](https://github.com/yangjingo/nano-xpu/pull/14) 合入后的
[main 提交 `d6bf643`](https://github.com/yangjingo/nano-xpu/commit/d6bf64319f4a46e0e189f673a80516352ba47863)
通过 [CI #205 的 ci-gate](https://github.com/yangjingo/nano-xpu/actions/runs/49203366735/job/151369986213)。
以下是该提交的 Linux 结果，三份 JUnit 均无失败、错误或跳过。真实模型使用
[固定的 Qwen3-0.6B 权重](#real-qwen3-cpu-acceptance)、4 线程、FP32 greedy。

| 证据 | 实测结果 |
| --- | --- |
| [静态检查](https://github.com/yangjingo/nano-xpu/actions/runs/49203366735/job/151365846812) | 第一方生产代码 11,056 / 12,000 非空行。 |
| [基础回归](https://github.com/yangjingo/nano-xpu/actions/runs/49203366735/job/151365847240) | 738 项通过，已包含 127 个契约位置的模拟资源测试。 |
| [真实模型](https://github.com/yangjingo/nano-xpu/actions/runs/49203366735/job/151365847264) | 8 个 Worker 组件探针和短、长两例独立冷验通过。三个崩溃点均拒绝错误 KV 容量和线程数；正确接管后 epoch 分别为 0、0、1。排空时 wait 让旧请求完成（8 步，HTTP 200），force 在第 1 步后中止旧请求（HTTP 503），两者均能再次推理。 |
| [Router、SSH 与公开服务](https://github.com/yangjingo/nano-xpu/actions/runs/49203366735/job/151365847309) | 19 项 Linux 集成和 2 项真实模型启动通过。纯 CLI 和 YAML 两种入口的 JSON、SSE 都返回 `The capital of France is **Paris**`（8 个生成 token），流以 `[DONE]` 结束。重复排空的回执一致；下线后两角色均为 STOPPED，端口关闭。 |

同一提交在 Windows x64 / Python 3.12.13 上复跑 738 项基础测试和真实模型专项。
两端 HF 参考文件 SHA-256 均为 `dd31a23fd9ff44adfb605e96889a5040b51a6afb56e8367bc12b5cc873d79a35`。
本地使用 `python -m nanoxpu`，依赖与 Linux 锁定环境有差异；公开 CLI、Router 与 SSH 的结论仅来自 Linux。
这次验收只判断单机 CPU 正确性，不包含性能、跨机恢复、GPU/NPU、真实 P/D 或外部 Agent 对照。

**合入后新增的回归**（不计入 #205）：运行上面的 `tests.manual.real_cpu` 时，先核对独立进程的成功收据与 HF 参考摘要，再复制参考并只改错长输入的最后一个期望 token。
第二次冷验必须明确报 token 不一致，退出码为 1，不生成拒绝用例的收据，原成功收据内容不变。全部满足后报告才记录 `wrong_token_rejected: true`。

### 早期分阶段结果

2026-12-14 本地分阶段记录：`cd4d31282982255ce821e69a9d42f35c0ac50347`
在 Windows x64 / Python 3.12.13 / PyTorch 2.7.1+cpu / Transformers 4.57.6、
4 线程、FP32 greedy 上通过 706 项 CPU 回归及上述固定 Qwen3-0.6B 的
8 个 Worker 组件探针、3 个崩溃点和独立冷验。长输入的 prefill 分块为
128、128、76；复用前缀后只处理 76。HTTP 和 8 段 SSE 文本一致。
该提交尚不含在途请求探针与后续小预算修复。本机使用 regex 2026.5.9 和
MarkupSafe 3.0.4，非 Linux 锁定环境。
