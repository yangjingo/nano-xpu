# Hardware CI draft

本模板暂存于 `.github/ci/templates/hardware-ci.yml`，不在 `.github/workflows/` 下，不会被 GitHub Actions 注册或自动执行；现有 CPU CI / `ci-gate` 保持不变。

## 环境

| Backend | Runner | Image |
|---|---|---|
| NVIDIA RTX 5090 | Linux X64 + `nvidia` | `vllm/vllm-openai:v0.34.0` |
| Ascend 910B | Linux ARM64 + `ascend` | `quay.io/ascend/vllm-ascend:v0.30.0.post2` |

Ascend 使用 0.30 系列官方 A2 Ubuntu 镜像的 post2 版本（[安装指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)）；NVIDIA 使用 [v0.34.0 官方镜像](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)。尚未核对宿主机驱动、预装镜像及 digest，首次启动前确认兼容性。后续正式固定镜像 digest。已缓存镜像直接复用，缺失时拉取；每次记录实际镜像 ID/digest 和框架版本。

## 验收

- 首阶段只执行 smoke：设备发现、镜像加载、torch/vLLM 导入和单卡张量计算；不安装 nano-xpu、不加载模型，不宣称推理通过。
- GPU 使用 NVIDIA Container Toolkit，NPU 假设安装了 Ascend Docker Runtime（`--runtime=ascend`）。各使用一张卡，容器无外部网络、不挂载宿主机工作区、无 privileged；设备映射与 runtime 仍需在真机确认。
- `hardware-gate` 要求所有选中的任务成功，未选中的任务可 skipped。并发组限制同一后端的并行运行；任务超时，容器退出清理。日志只记录必要测试信息。

## 激活与 Agent

本仓是公开仓库。不得直接激活使用带内网访问、Docker 权限或代理凭据的常驻 Runner。确认设备和网络授权后，将 Runner 注册到专用私有 CI 仓库，再将模板复制为该仓库 `.github/workflows/hardware-ci.yml`。保护 main、限制写权限及工作流修改权。模板仅手动触发，preflight 额外检查私有仓库和 main ref；该检查不能替代上述权限与隔离。

完成激活后，Agent 可从有授权的 CLI 环境触发并读取日志：

```bash
gh workflow run hardware-ci.yml -R OWNER/PRIVATE-CI --ref main -f backend=both
# 获取对应运行 ID，避免误选其他并发运行
gh run list -R OWNER/PRIVATE-CI -w hardware-ci.yml --limit 10
gh run watch RUN_ID -R OWNER/PRIVATE-CI --exit-status
gh run view RUN_ID -R OWNER/PRIVATE-CI --log-failed
```

目前 smoke 不接收任意代码、命令、模型或镜像参数，也不验证 nano-xpu commit。后续项目测试接入时才增加已授权 commit SHA 的验证与检出、固定测试套件以及 JUnit/日志证据；Agent 根据日志修复代码并有限重试，不改变验收标准。

## 下一阶段：Qwen 0.6B

暂按 `Qwen/Qwen3-0.6B`（[模型页](https://huggingface.co/Qwen/Qwen3-0.6B)）作为默认模型，模板预留 `MODEL_ID`。下一阶段固定模型 revision、预置权重缓存，并按 GPU/NPU 分别验证：

1. 单卡官方镜像 vLLM serve + HTTP `/v1/chat/completions`，验证环境基线。
2. 安装待测 nano-xpu 的固定提交，使用相同模型验证项目推理/部署路径，输出 JUnit 和必要日志。
3. 通过后再接入 PD 分离功能验证、精度对照和性能回归。

本次仅提交模板，未运行任何硬件任务。
