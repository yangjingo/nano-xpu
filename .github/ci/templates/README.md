# Hardware CI draft

本模板暂存于 `.github/ci/templates/hardware-ci.yml`，不在 `.github/workflows/` 下，不会被 GitHub Actions 注册或自动执行；现有 CPU CI / `ci-gate` 保持不变。

## 环境

| Backend | Runner | Image |
|---|---|---|
| NVIDIA RTX 5090 | Linux X64 + `nvidia` | `vllm/vllm-openai:v0.34.0` |
| Ascend 910B | Linux ARM64 + `ascend` | `quay.io/ascend/vllm-ascend:v0.30.0rc2` |

当前 Ascend 服务器提供的镜像为 `quay.io/ascend/vllm-ascend:v0.30.0rc2`，本轮模板按该实际镜像标签配置；它属于 rc 版本，需在 910B 真机上验证与宿主机 CANN、驱动及运行时的兼容性。NVIDIA 使用 [v0.34.0 官方镜像](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)。后续固定镜像 digest；每次记录实际镜像 ID/digest 和框架版本。

## 验收

- 默认 `backend=npu-probe` 只调度 Linux ARM64、`ascend` 的自托管 Runner。用 Runner 服务账号运行 `npu-smi info`，30 秒超时。命令成功且表格存在 910B 设备行才通过，不打印进程表，不访问 Docker，不调度 NVIDIA。成功只说明主机可以识别设备，不代表设备健康或能执行计算。
- 显式选择 `npu`、`gpu` 或 `both` 时执行完整 smoke：设备发现、镜像加载、torch/vLLM 导入和单卡张量计算；不安装 nano-xpu、不加载模型，不宣称推理通过。
- GPU 使用 NVIDIA Container Toolkit，NPU 假设安装了 Ascend Docker Runtime（`--runtime=ascend`）。各使用一张卡，容器无外部网络、不挂载宿主机工作区、无 privileged；设备映射与 runtime 仍需在真机确认。
- `hardware-gate` 要求所有选中的任务成功，未选中的任务可 skipped。并发组限制同一后端的并行运行；任务超时，容器退出清理。日志只记录必要测试信息。

## 激活与 Agent

本仓是公开仓库。不得直接激活使用带内网访问、Docker 权限或代理凭据的常驻 Runner。确认设备和网络授权后，将 Runner 注册到专用私有 CI 仓库，再将模板复制为该仓库 `.github/workflows/hardware-ci.yml`。保护 main、限制写权限及工作流修改权。模板仅手动触发，preflight 额外检查私有仓库和 main ref；该检查不能替代上述权限与隔离。

完成激活后，Agent 可从有授权的 CLI 环境触发并读取日志：

```bash
gh workflow run hardware-ci.yml -R OWNER/PRIVATE-CI --ref main -f backend=npu-probe
# 获取对应运行 ID，避免误选其他并发运行
gh run list -R OWNER/PRIVATE-CI -w hardware-ci.yml --limit 10
gh run watch RUN_ID -R OWNER/PRIVATE-CI --exit-status
gh run view RUN_ID -R OWNER/PRIVATE-CI --log-failed
# 主机探测成功后，按需单独验证 Ascend 容器和单卡计算
gh workflow run hardware-ci.yml -R OWNER/PRIVATE-CI --ref main -f backend=npu
```

若触发返回 404，先在目标仓库默认分支核对工作流路径和访问权限。若 `preflight` 通过后
`npu` 一直排队，核对同一仓库的 Runner 在线状态、标签和占用。若命令失败，在服务账号
下核对 PATH、驱动和设备访问权限。若提示未找到设备行，在机器本地核对型号和表格格式。

目前 smoke 不接收任意代码、命令、模型或镜像参数，也不验证 nano-xpu commit。后续项目测试接入时才增加已授权 commit SHA 的验证与检出、固定测试套件以及 JUnit/日志证据；Agent 根据日志修复代码并有限重试，不改变验收标准。

## 下一阶段：Qwen 0.6B

暂按 `Qwen/Qwen3-0.6B`（[模型页](https://huggingface.co/Qwen/Qwen3-0.6B)）作为默认模型，模板预留 `MODEL_ID`。下一阶段固定模型 revision、预置权重缓存，并按 GPU/NPU 分别验证：

1. 单卡官方镜像 vLLM serve + HTTP `/v1/chat/completions`，验证环境基线。
2. 安装待测 nano-xpu 的固定提交，使用相同模型验证项目推理/部署路径，输出 JUnit 和必要日志。
3. 通过后再接入 PD 分离功能验证、精度对照和性能回归。

本次仅提交模板，未运行任何硬件任务。
