# OptiLab

OptiLab 是光学平台 CAD 与可微数字孪生工作台。可在 2D 原理图中布置和约束元件，在 3D 中查看光路，并用高斯传播、公差分析和衍射仿真预测相机成像。SLM 图样编辑、虚拟实机和设备桥接共用同一个工程会话；只体验仿真不需要连接设备。

## 用 Agent 一条 Prompt 启动与协作（推荐）

OptiLab 设计为 **Harness 无关** 的人机协同光学设施（本体 0 LLM）：人类在浏览器中实时查看与微调 2D/3D 光路，任意外部 Coding Agent（如 `omp`、Antigravity、Claude Code、Codex、Gemini CLI 等）可通过 `optilab` CLI 或 HTTP API 直接完成部署、光路构建、公差/衍射仿真及 Windows 实机联调。

将仓库的 [AGENT.md](AGENT.md)（服务启动后亦托管于 `GET /JOIN.md`）交给任意 Agent 即可：

```text
阅读 AGENT.md，在本机部署并启动 OptiLab（单端口 UI），运行 optilab doctor 汇报状态，然后把浏览器工作台链接发给我。
```

如果是实验室 Windows 实机联调，补充说明需接入的 SLM/相机型号即可，Agent 会按需加载 `optilab doc hardware` 并通过 `optilab hw selftest` 完成物理契约核验后再进入闭环。

## 手动本地启动

从源码运行即可，不需要构建前端产物。需要 Python 3.12+、`uv`、Node.js（建议 22 LTS 或更新版本）和 `npm`。一键脚本支持 Bash 4.3+（Linux/macOS）或 PowerShell 5.1+（Windows）。

**首次安装**（在仓库根目录执行，Bash 和 PowerShell 命令相同；已有 `.venv` 时跳过 `uv venv`）：

```text
uv venv
uv pip install --torch-backend=cpu -e '.[dev]'
npm --prefix frontend ci
```

如果 Windows PowerShell 阻止了 `npm.ps1`，改用 `npm.cmd --prefix frontend ci`。

纯 CPU 可运行仿真。需要匹配 NVIDIA 驱动时，安装命令的 `--torch-backend=cpu` 可换成 `--torch-backend=auto`。NixOS 驱动路径及环境细节见[交接手册](docs/HANDOFF.md#1-运行环境与常用命令)。

**日常启动（Linux/macOS）**：

```bash
./scripts/dev.sh
```

**日常启动（Windows PowerShell）**：

```powershell
.\scripts\dev.ps1
```

如果系统执行策略阻止本地脚本，可用 `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\dev.ps1` 启动；该设置仅作用于此次进程。

打开 [工作台](http://127.0.0.1:5173)。[API 文档](http://127.0.0.1:8000/docs) 在后端端口；浏览器通过 Vite 代理访问 REST 和 WebSocket。按 `Ctrl+C` 停止两端。前端修改会热更新；修改 Python 后需重启脚本。

如遇端口占用，可停止旧服务，或指定其他端口（下例工作台地址为 `http://127.0.0.1:5174`）：

```bash
OPTILAB_API_PORT=8001 OPTILAB_UI_PORT=5174 ./scripts/dev.sh
```

Windows PowerShell：

```powershell
$env:OPTILAB_API_PORT = '8001'
$env:OPTILAB_UI_PORT = '5174'
.\scripts\dev.ps1
```

要恢复默认端口，打开新的 PowerShell 窗口，或运行 `Remove-Item Env:OPTILAB_API_PORT, Env:OPTILAB_UI_PORT`。

**分开启动**（两个终端都从仓库根目录执行；无需运行一键脚本）：

```bash
# 终端 1：后端
.venv/bin/uvicorn optilab.api.server:app --host 127.0.0.1 --port 8000

# 终端 2：前端
npm --prefix frontend run dev -- --strictPort
```

Windows 手动启动后端时，用 `.\.venv\Scripts\python.exe -m uvicorn optilab.api.server:app --host 127.0.0.1 --port 8000` 替换第一条命令；前端也可用 `npm.cmd --prefix frontend run dev -- --strictPort` 启动。

## 第一次使用

1. 打开默认的激光－透镜－相机示例。建议先复制工程，再在 `design` 阶段修改元件或约束。
2. 在分析抽屉查看束腰曲线或相机成像；想查看偏振结果时，选用衍射（Tier-3）引擎。
3. `align` 阶段用于记录搭建偏差；`live` 阶段可使用 `virtual_rig` 体验探针标定，有实机时再配置设备桥接。

工程改动会保存到仓库的 `.optilab_projects/`，多个后端实例会使用同一目录，请勿同时编辑。重启后先从工程列表重新打开已保存的工程，再开始编辑；重要工程请导出或备份。API 没有应用级鉴权，默认仅监听本机，不要直接暴露到公网。

## 开发命令

```bash
# CLI 仿真演示
.venv/bin/optilab-demo

# 前端类型检查
(cd frontend && npx tsc --noEmit)

# 后端测试：从临时目录运行，避免写入本地工程目录
repo_root="$PWD"
(cd "$(mktemp -d)" && "$repo_root/.venv/bin/python" -m pytest "$repo_root/tests")
```

- [Agent 自引导部署与协作契约](AGENT.md)
- [工程交接与 API 清单](docs/HANDOFF.md)
- [架构与技术说明](docs/ARCHITECTURE_AND_TECH_STACK.md)
- [Windows / Linux 实机接入指南](docs/HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md)
