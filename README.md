# OptiLab

**OptiLab** 是一套面向光学实验室与智能体协同的 **光学平台 CAD + 可微数字孪生工作台**。  
它打通了 **「机械约束光路设计 → 三级物理仿真（高斯 / 公差 / 可微衍射与偏振）→ SLM/Camera 虚实闭环」** 全流程，同时是一套 **Harness 无关（Zero-LLM）** 的开放设施：人类在浏览器 2D/3D 视图中实时交互与把关，任意外部 Coding Agent 可直接通过 `optilab` CLI 或 HTTP API 完成部署、建模、评估与实机联调。

---

## 核心能力一览

| 层次 | 能力摘要 |
| :--- | :--- |
| **2D / 3D CAD 与约束求解** | 2D Swiss ISO 俯视原理图 + 3D 光学平台预览；支持 12 类元件（激光器、`LENS`/`COLL`/`COLLECT`、平面镜、透/反射式 `SLM`、相机、圆形/矩形光阑、分光镜、偏振片、`HWP`/`QWP`）；`SE(3)` 李代数求解、SVD 欠约束自由度诊断与多支路 DAG 逸出光线（`escaped_rays`）追踪。 |
| **三级物理引擎** | ① 正交双截面高斯 `ABCD/q` 与功率链路追踪；② Phase A 增广公差（Tornado 灵敏度排行 + 蒙特卡洛靶面散点）；③ PyTorch 可微带限角谱 / `Scaled-FrFT` 衍射、相干 Jones 偏振与积分 Stokes、辐射度学相机 ADU 成像。 |
| **三阶段工作流（`design → align → live`）** | 类 Lightroom 非破坏性阶段隔离：`design` 编辑名义几何与约束；`align` 自动冻结名义位姿，在正交 `error_spec` 层做四级物理分诊（`human_must_adjust` vs `slm_absorbable`）；`live` 接入 `virtual_rig`、`local_driver` 或跨进程 `external_stream` 完成探针反演与目标光场合成。 |
| **人机与智能体共驾** | 服务端托管单权威会话 + WebSocket 实时同步浏览器；支持 `optilab` CLI（`digest` / `diff` / `show` / `apply --dry-run` / `eval` / `hw selftest` / `escalate`）与 `/api/v1/mcp`。 |

---

## 首次安装（只需执行一次）

前置依赖：**Python 3.12+**、[`uv`](https://docs.astral.sh/uv/)、**Node.js 22+** 与 `npm`。在仓库根目录执行：

```bash
# Linux / macOS
uv venv
uv pip install --torch-backend=cpu -e '.[dev]'   # 需要 GPU 加速时改用 --torch-backend=auto
npm --prefix frontend ci
```

Windows PowerShell（若策略阻止 `npm.ps1`，改用 `npm.cmd`）：

```powershell
uv venv
uv pip install --torch-backend=cpu -e '.[dev]'
npm.cmd --prefix frontend ci
```

> 纯 CPU 即可完整运行高斯、公差与常规衍射仿真；NixOS CUDA / OpenGL 环境说明见 [交接手册](docs/HANDOFF.md#1-运行环境与常用命令)。

---

## 三种快速上手方式（按你的需求选一条）

### 方式 A：让你的 Coding Agent 一条 Prompt 帮你启动并设计（推荐）

无论你使用的是 `omp`、Antigravity、Claude Code、Codex 还是 Gemini CLI，直接把 [docs/JOIN.md](docs/JOIN.md) 交给它：

```text
阅读 docs/JOIN.md，在本机部署并启动 OptiLab（单端口 UI），运行 optilab doctor 汇报状态，然后把浏览器工作台链接发给我。
```

- **只想先用文字搭光路并看结果**，可以接着说：
  > *“帮我新建一个工程，用 `optilab apply --dry-run` 验证一套 780nm 反射式 SLM + 4f 扩束聚焦光路，确认收敛且无欠约束后提交，再跑完公差和衍射相机成像给我看。”*
- **如果在实验室 Windows 实机台架上**，补充说明设备即可：
  > *“顺便探测这台 Windows 上的 Hamamatsu SLM 和相机，用 `optilab hw selftest` 校验驱动契约后再做自动曝光与 5 帧探针标定，有需要我物理调整的地方发告警通知我。”*

---

### 方式 B：自己直接在浏览器工作台体验（纯 GUI）

**1. 单端口一键启动（适合直接试用，无需开两个终端）**

```bash
# Linux / macOS
.venv/bin/optilab up --build-ui
```

```powershell
# Windows PowerShell
.\.venv\Scripts\optilab.exe up --build-ui
```

启动完成后打开浏览器访问 `http://127.0.0.1:8000`（停止服务执行 `optilab down`）。  
如果你正在改前端代码需要热更新，可用双端口开发脚本：`./scripts/dev.sh`（Linux/macOS）或 `.\scripts\dev.ps1`（Windows，UI 在 `http://127.0.0.1:5173`，API 在 `http://127.0.0.1:8000`）。

**2. 打开网页后的 3 分钟体验路径**

1. 默认会加载 **激光－透镜－相机** 示例工程；建议先在左上角复制一份工程，再在 `design` 阶段试着拖动元件或修改焦距。
2. 展开底部分析抽屉：
   - **束腰曲线 `w(z)`** 与端口光功率表；
   - **Phase A 公差**（Tornado 敏感项 + 蒙特卡洛散点）；
   - **相机成像**（可切换 `gaussian` / `diffraction` 查看偏振 Stokes 与 ADU 热力图）。
3. 切到 `align` 阶段体验“名义几何自动锁定 + 搭建误差分诊”，再切到 `live` 阶段开启 `virtual_rig` 体验盲探针标定与点阵波前合成。

**2D 原理图常用快捷键**：

| 键位 | 功能 | 键位 | 功能 |
| :--- | :--- | :--- | :--- |
| `V` / `Esc` | 回到选择工具 | `F` | 居中适配整条光路（含逸出光线） |
| `W` | 添加共轴约束（`design`） | `R` | 旋转选中元件 / 预旋转放置角度（`Shift` 反向或微调） |
| `D` | 添加轴向距离尺寸（`design`） | `P` / `L` | 钉住 XY 坐标（`position_pin`）/ 锁定全部位姿（`fixed`） |
| `M` | 添加反射定律约束（`design`） | `Space` + 拖拽 | 临时平移画布（空白处拖拽也可平移） |

---

### 方式 C：接实验室真实 SLM / 相机（Linux / Windows）

在接实机前，先用自带诊断和契约核验确认环境无坑：

```bash
.venv/bin/optilab doctor                                       # 探测 Torch/CUDA、SDK 包、Windows SLMdriver 盘符
.venv/bin/optilab hw selftest --slm mock --camera mock --live-smoke   # 先用耦合模拟器跑通自检闭环
```

详细驱动适配模板（`slmsuite_hamamatsu`、`CallableSLMAdapter` / `CallableCameraAdapter` ~25 行包装、跨进程 `HardwareStreamWorker` 与 `setup.npz` 标定导入）见 [Windows / Linux 实机接入指南](docs/HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md)。

---

## `optilab` CLI 核心速查

`optilab` 是零额外依赖的轻量控制端（完整主题可通过 `optilab doc <topic>` 离线查看）：

| 类别 | 常用命令 | 说明 |
| :--- | :--- | :--- |
| **服务与自检** | `optilab up [--build-ui] [--data-dir PATH] [--cpu]`<br>`optilab down [--port 8000]`<br>`optilab doctor` | 后台启停单端口服务；探测运行环境与设备 SDK |
| **观测与溯源** | `optilab digest`<br>`optilab diff --since <REV>`<br>`optilab show node <ID> \| beam \| solve` | 高信噪比摘要、人机协同语义 diff、无损底层钻取 |
| **事务式改图** | `optilab apply --file plan.json --dry-run`<br>`optilab apply --file plan.json --expected-revision <REV>` | 原子批量增删元件/约束，先校验收敛与 DoF 再提交 |
| **仿真与评估** | `optilab sim merit \| tolerance \| camera --out cam.png`<br>`optilab eval list \| run <NAME> --gate \| selftest` | 指标走 stdout，图像落盘；支持只读可插拔评估器 |
| **分诊与实机** | `optilab triage [compensate]`<br>`optilab escalate raise\|clear`<br>`optilab hw selftest \| auto-expose \| capture \| calibrate-probes` | 四级分诊、UI 人工介入横幅、实机同步契约校验 |

**语义退出码**：`0` 成功 · `1` 连接/通用错误 · `2` 参数/契约/阶段冻结拦截（含 `--gate` 未过）· `3` `SaturationError` 物理过曝安全红线（需加衰减片）· `4` 硬件未同步或自检未通过 · `5` `expected_revision` 并发冲突（先 `diff` 再重试）。

---

## 常见问题与开发命令

- **数据隔离**：工程默认保存在 `.optilab_projects/`；同时跑多个实例或自动化测试时，务必传 `--data-dir <PATH>`（或设 `OPTILAB_DATA_DIR`）。
- **端口冲突**：可通过 `optilab up --port 8001` 搭配 `OPTILAB_URL=http://127.0.0.1:8001` 避让；开发脚本支持 `OPTILAB_API_PORT=8001 OPTILAB_UI_PORT=5174 ./scripts/dev.sh`。
- **PowerShell 策略拦截**：Windows 下执行 `.\scripts\dev.ps1` 若被禁止，可用 `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\dev.ps1`。
- **安全边界**：本服务不带应用级鉴权，默认仅监听 `127.0.0.1`，请勿直接暴露至公网。

```bash
# 后端全量测试（从临时目录运行，避免污染仓库工程目录）
repo_root="$PWD"
(cd "$(mktemp -d)" && "$repo_root/.venv/bin/python" -m pytest "$repo_root/tests" -q)

# 前端类型检查与单端口静态构建
(cd frontend && npx tsc --noEmit && npm run build)

# 离线仿真端到端演示
.venv/bin/optilab-demo
```

---

## 文档导航（各司其职）

> 仓库内存在多份 Markdown 文档，按读者角色严格区分：

| 文档 | 面向谁 | 用途 |
| :--- | :--- | :--- |
| [docs/JOIN.md](docs/JOIN.md) | **使用 OptiLab 的外部 Agent** | 一条 Prompt 部署、操作与接实机的入口契约（服务启动后亦托管于 `GET /JOIN.md`） |
| [AGENTS.md](AGENTS.md) | **修改 OptiLab 源码的开发者 / Agent** | 仓库模块地图、物理/UI 架构不变量与开发自检规范 |
| [docs/HANDOFF.md](docs/HANDOFF.md) | **工程交接与联调人员** | 完整 REST / WebSocket / MCP 端点清单、相机辐射度标定说明与测试基线 |
| [docs/ARCHITECTURE_AND_TECH_STACK.md](docs/ARCHITECTURE_AND_TECH_STACK.md) | **架构与算法阅读者** | `SE(3)` 李代数求解、ABCD/`q`、可微 BL-ASM 与 SLM/Camera 孪生数学原理 |
| [docs/HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md](docs/HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md) | **实机驱动开发与实验台接入者** | Windows/Linux 实机防坑规范、`Callable*` 适配器模板与 `setup.npz` 对接 |
| [pages/](pages/index.html) | **静态项目门户页（GitLab / GitHub Pages）** | 一页概览、交互式命令向导与一键复制 Prompt 卡片 |
