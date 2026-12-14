# CI 与自托管 Runner

[本地复现](#本地复现) · [硬件 Runner](#gpu--npu-自托管-runner-部署) · [验收结果](guide.md#cpu-p0-results)

[CI 工作流](../.github/workflows/ci.yml) 在 PR、推送到 `main` 或手动触发时运行。
环境为 Ubuntu 24.04 和 Python 3.12。四个任务全部成功，`ci-gate` 才通过。

| 任务 | 覆盖范围 |
| --- | --- |
| `static` | 代码预算、Ruff、编译、CI 脚本、有限状态协议与反例、actionlint |
| `cpu` | 安装 wheel，在源码外检查 CLI 和部署计划，运行基础测试并验证整仓快照 |
| `cpu-model` | 固定 Qwen3-0.6B 权重，独立冷验、配置与 GQA 候选对照、两轮反馈实验 |
| `cpu-integration` | 固定版本 Router、localhost SSH、真实进程和两种服务入口的 JSON、SSE、排空与关停 |

三个 JUnit 报告都须非空且零失败、错误和跳过。模型任务还核对退出码、JSON 报告与独立收据。
报告和选定日志保留 7 天。新增任务时同步更新 `ci-gate.needs` 和汇总判定。
[测试目录](../tests/README.md) · [早期 CI 记录](https://github.com/yangjingo/nano-xpu/blob/7921c46eea26c20c85a010a2da469c93c0e53a5f/docs/ci.md)

## 本地复现

### 静态检查和基础回归

以下命令在 Linux 仓库根目录运行。[Windows 复现](guide.md#windows-本地复现)

```bash
python3.12 -m venv .venv-server
source .venv-server/bin/activate
python -m pip install -r .github/ci/requirements.txt -r tests/requirements-cpu.txt
python .github/ci/code_budget.py
python -m ruff check .
python -m compileall -q nanoxpu tests .github/ci
python -m unittest discover -s .github/ci -p 'test_*.py' -v
python -m build --wheel --no-isolation
python -m pip install --no-deps dist/*.whl
(cd /tmp && nano-xpu serve --help && python -m nanoxpu serve --help)
nano-xpu inspect atoms
nano-xpu inspect inventory
python tests/helpers/examples.py artifacts/documented-examples
nano-xpu serve plan -f artifacts/documented-examples/deployment/cluster-colocated.yaml
nano-xpu serve plan -f artifacts/documented-examples/deployment/cluster-pd.yaml
mkdir -p artifacts
python -m pytest -q tests --ignore=tests/integration --strict-markers --junitxml=artifacts/cpu-tests.xml --basetemp=artifacts/pytest
python .github/ci/check_junit.py artifacts/cpu-tests.xml
```

正式工作流还会运行有限状态协议检查和 actionlint，版本与校验值见[工作流](../.github/workflows/ci.yml)。

### Router 与 SSH 集成

沿用基础回归环境，安装 `rustup`、工作流列出的原生构建依赖和 `openssh-server`。
测试通过 `sudo -n` 启动独立的本机 sshd，使用临时密钥和专用 known_hosts。
[Router 构建脚本](../.github/ci/build_router.py) 固定源码和 Cargo.lock，启用
`serde_json/float_roundtrip` 保留 KV 期限精度，并生成二进制来源收据。

```bash
python -m pip install --no-deps --no-build-isolation -e .
build_root=$(mktemp -d)
export NANO_XPU_ROUTER_BIN="$build_root/bin/vllm-router"
python .github/ci/build_router.py --source "$build_root/source" --output "$NANO_XPU_ROUTER_BIN"
mkdir -p artifacts
python -m pytest -q tests/integration --strict-markers --junitxml=artifacts/cpu-integration.xml --basetemp=artifacts/integration-pytest
python .github/ci/check_junit.py artifacts/cpu-integration.xml
```

### 真实模型

在独立的 Python 3.12 环境中运行。脚本安装模型依赖、下载权重并将结果写入 `artifacts/`。

```bash
mkdir -p artifacts
python -m pip install -r .github/ci/requirements.txt
bash .github/ci/real_cpu.sh
```

验证公开服务时，在已准备好 Router 和 SSH 的工作目录执行
`bash .github/ci/real_cpu.sh --serve --router "$NANO_XPU_ROUTER_BIN"`。两类任务分别保存报告。

## GPU / NPU 自托管 Runner 部署

Runner 安装在宿主机。以下为硬件工作流模板的两种配置示例，设备验收独立执行。

| 环境 | NVIDIA GPU | Ascend NPU |
|---|---|---|
| 宿主机 | Ubuntu x86_64 | Ubuntu ARM64 |
| 硬件 | RTX 5090 | Ascend 910B |
| Runner | linux-x64 | linux-arm64 |
| 官方镜像 | `vllm/vllm-openai` | `quay.io/ascend/vllm-ascend` |
| 标签 | `nvidia,rtx5090` | `ascend,910b` |

前置条件：宿主机安装匹配的设备驱动、Docker Engine 及对应的容器运行时。镜像使用与硬件和驱动兼容的固定版本。

> 带 Docker 权限或内网访问权限的常驻 Runner 注册到专用私有 CI 仓库，只执行审核过的代码。

### 1. 创建用户（root）

```bash
getent group docker >/dev/null || groupadd docker
id yj >/dev/null 2>&1 || useradd -m -U -s /bin/bash yj
usermod -aG docker yj
install -d -o yj -g "$(id -gn yj)" -m 0750 /home/yj/actions-runner
su - yj
cd ~/actions-runner
docker ps
```

### 2. 下载与注册（yj）

在目标仓库 `Settings → Actions → Runners → New self-hosted runner` 获取安装版本和注册 Token（约 1 小时有效）。以下版本为部署示例，按页面调整；如需代理下载，先设置当前 shell 的代理。

```bash
VERSION=2.338.2
case $(uname -m) in
  x86_64)  ARCH=x64; NAME=yj-nvidia-5090; LABELS=nvidia,rtx5090 ;;
  aarch64) ARCH=arm64; NAME=yj-ascend-910b; LABELS=ascend,910b ;;
  *) echo 'Unsupported architecture'; exit 1 ;;
esac

curl -fL -o runner.tar.gz \
  "https://github.com/actions/runner/releases/download/v${VERSION}/actions-runner-linux-${ARCH}-${VERSION}.tar.gz"
tar -xzf runner.tar.gz
```

若服务器通过代理访问 GitHub，在 Runner 目录创建 `.env`，保证后台服务也能读取代理配置：

```bash
umask 077
touch .env
chmod 600 .env
${EDITOR:-vi} .env
```

```dotenv
https_proxy=http://USER:URL_ENCODED_PASSWORD@PROXY_HOST:PORT
http_proxy=http://USER:URL_ENCODED_PASSWORD@PROXY_HOST:PORT
no_proxy=localhost,127.0.0.1
```

仅在需要代理时配置，使用实际授权的代理；密码特殊字符需 URL 编码，Docker daemon 代理另行配置。

```bash
REPO_URL=https://github.com/OWNER/PRIVATE-CI
read -rsp 'Runner registration token: ' TOKEN; echo
./config.sh --url "$REPO_URL" --token "$TOKEN" \
  --name "$NAME" --labels "$LABELS"
unset TOKEN
./run.sh
```

看到 `Listening for Jobs` 后按 Ctrl+C，再执行 `exit` 返回管理员账号。注册与前台运行均不使用 sudo。

### 3. 后台服务与观测（root）

```bash
cd /home/yj/actions-runner
./svc.sh install yj   # 只需安装一次
./svc.sh start
./svc.sh status

SERVICE=$(cat .service)
systemctl status "$SERVICE" --no-pager -l
journalctl -u "$SERVICE" -f
# 另一个终端检查 Runner 自身日志
tail -n 100 "$(ls -t _diag/Runner_*.log | head -1)"
```

root 仅管理 systemd，Runner 始终由 yj 运行。最终在 GitHub Runner 页面确认 `Online / Idle`，并执行一次实际 Job。

### 4. 手动硬件 CI

在专用私有仓库的 `main` 分支安装[硬件工作流模板](../.github/ci/templates/hardware-ci.yml)
到 `.github/workflows/hardware-ci.yml`，并将目标 Runner 注册到同一仓库。
详见[使用说明](../.github/ci/templates/README.md)。本仓的模板不会自行注册或触发。

```bash
gh workflow run hardware-ci.yml -R OWNER/PRIVATE-CI --ref main -f backend=npu-probe
```

先确认 `npu` 任务在目标机器上执行、发现 910B 且 `hardware-gate` 通过。
此模式不启动容器。另选 `backend=npu` 验证单卡张量计算。两者都不运行 PR 代码。

### 5. 常见问题

| 问题 | 处理方式 |
|---|---|
| `Must not run with sudo` | 用 yj 执行 `config.sh` / `run.sh` |
| `yj is not in sudoers` | 退出 yj，用原管理员账号管理服务，无需授予 yj sudo |
| `Must run from runner root` | 先 `cd /home/yj/actions-runner` 再执行 `svc.sh` |
| `tar: Cannot open` | 检查当前目录、安装包文件名及下载结果 |
| Docker permission denied | 将 yj 加入 docker 组，重新登录并重启 Runner |
| GitHub Offline，但 systemd Active | 查看 `_diag/Runner_*.log`，确认是否出现 `Listening for Jobs` |
| Actions 域名请求超时 | 检查日志中的实际目标域名、出站 HTTPS 443 和 `.env` 代理 |
| Job 一直 Queued | 检查在线状态、绑定仓库、Runner 标签和并发占用 |

服务运行但 Runner 离线时，从日志获取调度域名，检查 HTTPS 连接及后台服务的代理配置。

```bash
HOST=ACTUAL_ACTIONS_HOST_FROM_LOG
getent hosts "$HOST"
nc -vz -w 10 "$HOST" 443
curl -sS -I --connect-timeout 10 --max-time 20 "https://$HOST/"
# 修改 .env 后，在 Runner 根目录由管理员执行
./svc.sh stop
./svc.sh start
```

HTTP 404 可以证明该次 HTTPS 请求收到响应，但不代表 Runner 的认证与任务会话已成功。Docker 组具备近似 root 的权限；不得提交 `.env`、注册 Token 或代理凭据，不共享含认证头的诊断日志。

官方参考：[Runner 安装](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners) · [代理配置](https://docs.github.com/en/actions/how-tos/manage-runners/use-proxy-servers) · [服务管理](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/configure-the-application)。
