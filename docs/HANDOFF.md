# OptiLab 工程交接文档（Handoff Runbook）

系统设计及模块边界见 [架构与技术说明](ARCHITECTURE_AND_TECH_STACK.md)。

## 1. 运行环境与常用命令

- **交接环境**：已核对 Python `3.14.2`、PyTorch `2.14.1+cu126`、Node `24.22.1`、npm `11.19.1`。这些是本机版本，不是项目最低要求。
- **重建环境**：`pyproject.toml` 已声明全部后端运行与 `[dev]` 测试依赖（含 `numpy`、`scipy`、`torch`、`pydantic` 等）。新建虚拟环境时按目标硬件自选 PyTorch 发行包：`uv pip install --torch-backend=auto -e '.[dev]'`（纯 CPU 用 `--torch-backend=cpu`，指定 CUDA 用 `--torch-backend=cu126` 等，或通过 `UV_TORCH_BACKEND` 环境变量指定；使用 `pip` 时可配合 `--extra-index-url`）。前端依赖通过 `npm ci` 安装。
- **NixOS GPU / OpenGL**：`.envrc` 加入 `/run/opengl-driver/lib`。CUDA 构建架构中包含 `sm_50`，不代表驱动可用；本机此前出现 CUDA 初始化警告。`default_torch_device("auto")` 依赖 `torch.cuda.is_available()`，需要复现 CPU 结果时，启动前设置 `CUDA_VISIBLE_DEVICES=""`。

```bash
# 从仓库根目录运行后端测试
LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH" .venv/bin/pytest -v

# 2. 启动后端服务（REST + WebSocket + MCP，默认端口 8000）
LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH" .venv/bin/uvicorn optilab.api.server:app --host 127.0.0.1 --port 8000

# 3. 运行 CLI 端到端闭环演示
LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH" .venv/bin/optilab-demo

# 4. 前端类型检查、生产构建与开发服务器（默认端口 5173，自动代理 /api -> 8000）
cd frontend
npm ci
npx tsc --noEmit && npm run build
npx vite --host 127.0.0.1 --port 5173
```

浏览器打开 `http://127.0.0.1:5173`；后端用 `GET /api/v1/health` 检查，接口参数见 `http://127.0.0.1:8000/docs`。两个前台进程各用 `Ctrl+C` 停止；未启用 `--reload` 时，修改 Python 后需重启后端。

默认接口无应用级认证。保留本地监听；部署生产构建时，要给 `/api` 配置 HTTP 和 WebSocket 反代，不要直接向公共网络暴露控制接口。

---

## 2. 核心架构与数据流

### 2.1 类 Lightroom 非破坏性三阶段工作流
从仓库根目录启动后端相对定位 `.optilab_projects/`。交接前备份该目录，或在 UI 导出 `.optilab.json`。重启后从工程列表重新打开工程，不要依赖自动恢复当前会话。60 步 Undo/Redo、外部帧缓存、虚拟实机配置和人工升级状态不写入工程文件。浏览器与 Agent 共用同一会话，联调请用工程副本；`WS /api/v1/session/ws` 广播 JSON 快照。

1. **`design`（光路设计）**：可自由增删元件、拖拽/编辑名义 `node.pose`、增删/修改几何配合约束（`table_plane` / `coaxial` / `axial_distance` / `mirror_reflection`），每次变更触发 `OpticalBenchAssembly.solve_constraints()`。
2. **`align`（搭建分诊）**：自动冻结名义 `pose` 与约束（修改 `pose`/`fixed`/约束/跨端口形态返回 HTTP 400），仅编辑 `node.error_spec`（`dx_mm`, `dy_mm`, `dz_mm`, `tilt_x_mrad`, `tilt_y_mrad`, `focal_rel`）与物理参数。左侧展示 `analyze_alignment_triage` 四级分诊结果：
   - `human_must_adjust`：通光口径截光 $>2\%$ 或超出 SLM 安全 Nyquist 闪耀预算，给出灵敏度最高的上游旋钮调整建议（`mrad`/`mm`）。
   - `slm_absorbable`：`POST /api/v1/session/triage/compensate` 更新专用光栅图层；需要时加数字透镜图层。
   - `twin_absorbable`：由数字孪生记录静态偏置；`benign`：未触发调整建议。
3. **`live`（实机联调与智能体闭环）**：名义几何继续冻结，支持四种数据/控制流模式（`HardwareBridgeManager`，详见 [设备抽象层与 Windows/Linux 实机接入指南](HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md)）：
   - `twin_sim`：基于当前会话 `error_spec` 仿真。
   - `virtual_rig`：内置隐藏真值 `rig_truth_offsets`，用于验证盲探针标定与靶面闭环优化。
   - `local_driver`：同进程挂载 `SLMHardwareAdapter` 与 `CameraHardwareAdapter`（支持 `slmsuite_hamamatsu`、`slmsuite_mindvision`、`Callable*` 回调包装或 `"module:factory"` 动态插件），原生支持同步 5 帧探针扫描、信号 ROI 安全自动曝光（`auto-expose`）与暗场扣除（`dark-frame`）。
   - `external_stream`：跨进程/跨环境通过 `HardwareStreamWorker` 或外部脚本向 `POST /api/v1/hardware/camera/{node_id}/push-frame` 推送 `uint16` base64 帧（含 `applied_slm_revision`），并轮询 `GET /api/v1/hardware/slm/{node_id}/active-pattern?native=true`（或 `export.png` / `export.bmp`）上屏。

`external_stream` 不提供同步触发；自动 5 帧探针扫描返回 HTTP 409。采集前确认已收到目标相机的帧；`slm_phase_revision` 是服务端记录的版本号，不代表设备已上屏或该帧已完成同步验证。

**未命中光线与目标对准（`design`）**：2D/3D 用琥珀色虚线指示未命中下一个元件的出射分支。快照中的 `escaped_rays` 只用于显示，不参与光束、容差或相机仿真。选择出射元件，在属性面板选择目标和出射分支（有多条时），可把目标放到选定光线上，或旋转激光器、反射镜、已设为反射式的 SLM 朝向目标。操作只修改一个元件的名义位姿、支持撤销，不改变约束或 SLM 相位图层；固定和约束冲突会被拒绝。

### 2.2 物理能量链路与相机辐射度标定
- **激光功率**：`laser.params.power_mw` 单位 mW，默认 `10.0`，范围 `0.001–100000`。旧工程缺字段时回退到默认；实验比对用功率计实测值。端口光束表的 `after.power_mw` 是按分光与孔径损耗递推的名义估计。
- **相机样例参数**：`exposure_ms=0.12`、`quantum_efficiency=0.55`（比例，不填百分数）、`nd_od=4`（透过率 `0.01%`）、`dark_current_e_per_s=2`、`exposure_gain=1`、`read_noise_e=3`、`full_well_ke=10`、`bit_depth=12`、`binning=1`。这些默认值不是特定型号的出厂标定；无衰减片设 `nd_od=0`。
- **输出如何解读**：`measured.peak_adu` 是模拟相机灰度；`measured.measured_power_mw` 与 `measured.measured_peak_irradiance_mw_per_mm2` 是由模拟 ADU 折算到衰减片前的估计。`truth.incident_power_mw` 是光源功率乘目标分支比例，不是计入所有上游损耗和芯片截光后的实测功率。`external_stream` 返回推送帧的 ADU 与图像统计，不执行绝对功率反演。

**与实机对照：**

1. 记录激光波长与功率计参考面；量出或查明该波长下的衰减比与 QE。若参考功率已在衰减片后测得，不要重复计入该衰减。
2. 关闭实机自动曝光和自动增益，同步曝光、增益、位深和像元合并；对照原始 ADU，不使用预览图或导出的 8-bit PNG。增益使用线性倍率，不直接填写设备的 dB 或厂商档位。
3. 用遮光帧检查黑电平和噪声；在线性、未饱和范围采集覆盖整个光斑的原生分辨率 WOI，与仿真比较峰值、积分和质心。至少改变一次曝光或已知衰减验证线性；输出出现饱和或光斑裁切时，不用反算功率判定模型精度。当前模型不包含特定相机的黑电平、增益曲线或逐像素校准。

### 2.3 准直、集光及偏振仿真

- `COLL`（准直镜，默认焦距 18 mm）和 `COLLECT`（集光镜，默认 50 mm）是等效薄透镜；按实际有效焦距、通光半径及安装距离建模。准直不意味着后续光束半径恒定；以 `w(z)` 检查。集光镜不计算光纤耦合效率。激光束腰半径可低至 `0.0001 mm`；微米光斑仍需核对衍射网格采样警告。
- 激光器的 Jones 振幅角 $\theta$ 和相位差 $\delta$（度）定义 $(\cos\theta,\ \sin\theta\,e^{i\delta})$。`POL` 的透光轴和 `HWP`/`QWP` 的快轴从各器件局部横轴开始计算；漏光比为强度比，波片可调相位延迟。镜面支持独立 s/p 强度反射率和电场反射相位；默认值是理想反射约定，不是镀膜数据。
- SLM 打开「偏振选择性调制」后，现有相位图层只调制所选线偏振轴上的分量，正交分量不调制。未开启时，两分量使用相同的标量调制。该开关不修改相位图层，也不向实机写入额外控制量。
- 选择「相机成像 → 衍射(Tier-3)」查看偏振结果。接口返回目标面光场的积分 `stokes`（使用单位源功率，计算在 ND、曝光、ADC 和噪声之前），其中 $S_3=2\operatorname{Im}\int E_1^* E_2$。探测面第一轴为局部 +Y，第二轴与第一轴、探测面前向组成右手系。无偏振配置的旧工程仍按原标量方式计算强度，只有能唯一确定偏振时才返回 Stokes；普通高斯、公差及实机采集不返回 Stokes。

---

## 3. 后端接口清单（`src/optilab/api/server.py`）

### 3.1 REST & WebSocket 端点

| 分组 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| **基础与无状态求解** | `GET /api/v1/health` | 健康检查、版本与 Torch/CUDA 状态 |
| | `GET /api/v1/registry` | 返回 `COMPONENT_REGISTRY` |
| | `POST /api/v1/project/export-bom` | 导出最近螺孔 BOM |
| | `POST /api/v1/cad/solve` | 无状态 SE(3) 约束求解与光路追踪 |
| | `POST /api/v1/sim/gaussian` | 无状态像散高斯传播模拟 |
| **工程生命周期** | `GET /api/v1/projects` | 列出 `.optilab_projects/` 工程 |
| | `POST /api/v1/projects/new` | 从 `empty` / `laser_lens_camera` / `4f_folded` 新建工程 |
| | `POST /api/v1/projects/{project_id}/open` | 打开已保存工程 |
| | `POST /api/v1/projects/duplicate` | 复制当前工程 |
| | `DELETE /api/v1/projects/{project_id}` | 删除非当前工程 |
| **权威会话编辑** | `GET /api/v1/session` | 获取完整 `session_snapshot` |
| | `PATCH /api/v1/session/project/rename` | 重命名当前工程 |
| | `PUT /api/v1/session/project` | 整包替换工程（支持 `record_history`） |
| | `PATCH /api/v1/session/stage` | 切换阶段 `design` / `align` / `live` |
| | `POST /api/v1/session/nodes` | 添加元件（仅 `design`） |
| | `PATCH /api/v1/session/nodes/{node_id}` | 更新 `params`/`error_spec`/SLM 配置（`pose`/`fixed` 仅 `design`） |
| | `DELETE /api/v1/session/nodes/{node_id}` | 删除元件（仅 `design`） |
| | `POST /api/v1/session/align` | 仅 `design`：传入 `node_id`、`target_node_id`、`mode`（`aim` / `place_target`）；有多个出射分支时传 `branch_id`，可加 `project_id` 与 `expected_revision` 防止应用过期操作 |
| | `POST /api/v1/session/constraints` | 添加约束（仅 `design`） |
| | `PATCH /api/v1/session/constraints/{constraint_id}` | 修改约束（仅 `design`） |
| | `DELETE /api/v1/session/constraints/{constraint_id}` | 删除约束（仅 `design`） |
| | `POST /api/v1/session/undo` & `POST /api/v1/session/redo` | 撤销 / 重做（60 步历史栈） |
| | `WS /api/v1/session/ws` | 实时广播 `session_snapshot` |
| **分析、分诊与成像** | `GET /api/v1/session/evaluate` | 目标节点指标与一阶灵敏度 |
| | `GET /api/v1/session/triage` | 四级误差物理分诊报告 |
| | `POST /api/v1/session/triage/compensate` | 一键下发 SLM 光栅/透镜吸收补偿 |
| | `GET /api/v1/session/tolerance` | Phase A Tornado 排行 + Monte Carlo 散点 |
| | `GET /api/v1/session/camera-sim` | 仿真相机帧（`auto_roi`/`full_sensor`/`pixel_1to1`/`custom_fov`/`woi`） |
| | `GET /api/v1/session/camera-sim/raw/{frame_id}` | 下载 gzip 压缩 `<u2` 原始灰度流 |
| | `GET /api/v1/session/camera-sim/frame/{frame_id}.png` | 下载 1:1 灰度 PNG |
| **SLM 调控** | `GET /api/v1/session/slm/{node_id}/preview` | 合成 SLM 相位/振幅预览与量化电平 |
| | `POST /api/v1/session/slm/{node_id}/set-phase` | 写入 2D 相位阵列 |
| | `PUT /api/v1/session/slm/{node_id}/layers` | 替换 `phase_layers` 栈 |
| | `GET /api/v1/session/slm/{node_id}/export.png` & `export.bmp` | 导出 1:1 8-bit 灰度 PNG 或 BMP（自动叠加基底校正） |
| **虚实桥接与闭环算子** | `GET /api/v1/hardware/status` | 查询硬件模式、本地驱动、基底校正、标定与外部帧同步状态 |
| | `POST /api/v1/hardware/config` | 切换 `twin_sim` / `virtual_rig` / `local_driver` / `external_stream` |
| | `POST /api/v1/hardware/slm/{node_id}/correction` | 加载或清除 SLM 背板基底校正（厂商 `.bmp`、二维弧度数组、`v_2pi`） |
| | `POST /api/v1/hardware/camera/configure` | 配置 `local_driver` 相机曝光、增益、关闭自动曝光、ROI 与多帧平均 |
| | `POST /api/v1/hardware/camera/auto-expose` | 离轴信号 ROI 安全自动曝光（忽略零级饱和，超限时抛 HTTP 409） |
| | `POST /api/v1/hardware/camera/dark-frame` | 采集或清除当前曝光/增益下的多帧平均暗场 |
| | `POST /api/v1/hardware/calibration/load-npz` | 加载 `setup.npz` 标定档案（`M`、`b`、`phase_correction`、波长与像元间距） |
| | `GET /api/v1/hardware/capture` | 从当前硬件源采集标准化相机帧 |
| | `GET /api/v1/hardware/slm/{node_id}/active-pattern` | 获取最新 SLM 量化图元与版本号（`?native=true` 返回原生分辨率 `quantized_u8_b64`） |
| | `POST /api/v1/hardware/camera/{node_id}/push-frame` | 推送外部相机 base64 `<u2` 原始帧及 `applied_slm_revision` 等统计 |
| | `POST /api/v1/session/calibrate-probes` | 5 帧 SLM-Cam 探针扫描并反演 `error_spec` |
| | `POST /api/v1/session/synthesize-target` | 基于在位位形优化 SLM 目标波前（`diffraction_limited_spot` / `spot_array` / `top_hat` / `vortex_ring`） |
| | `POST /api/v1/session/escalation` & `DELETE /api/v1/session/escalation` | 发布 / 解除 UI 人工介入告警横幅 |
| **Agent MCP** | `POST /api/v1/mcp` | JSON-RPC 2.0（`initialize`、`tools/list`、`tools/call`） |

相机参数由 `PATCH /api/v1/session/nodes/{node_id}` 的 `params` 更新。推帧请求包含 `width`、`height`、`bit_depth`、`adu_u16_b64`（行优先、无头、小端 `uint16`），可选 `exposure_ms`、`applied_slm_revision`、`frames_averaged`、`raw_peak_adu`、`temporal_noise_std`；解码长度必须等于 `width × height × 2`。以 `hardware/status` 的 `frame_seq` 与 `is_synced_to_slm` 确认服务端接收与版本对齐。相机二进制原帧可通过返回的 `raw_url` 下载；PNG 是 8-bit 灰度预览。

### 3.2 MCP 工具清单（共 35 个）
- **状态与工程**：`list_component_registry`、`get_bench_state`、`list_projects`、`create_new_project`、`rename_project`、`open_project`、`set_workflow_stage`、`undo`、`redo`
- **CAD 建模**：`add_component`、`patch_component`、`remove_component`、`align_to_target`、`add_constraint`、`patch_constraint`、`remove_constraint`
- **仿真与相机**：`evaluate_beam_merit`、`analyze_tolerance`、`simulate_camera_frame`
- **SLM 控制**：`slm_get_preview`、`slm_set_phase`、`slm_set_layers`
- **分诊与实机闭环**：`get_alignment_triage`、`apply_slm_alignment_compensation`、`configure_hardware_bridge`、`set_slm_hardware_correction`、`configure_hardware_camera`、`auto_expose_hardware_camera`、`capture_hardware_dark_frame`、`load_hardware_calibration_npz`、`capture_hardware_frame`、`calibrate_as_built_from_probes`、`synthesize_slm_for_target`、`request_human_intervention`、`clear_human_intervention`

只读检查（不修改当前工程）：

```bash
curl -fsS http://127.0.0.1:8000/api/v1/health
curl -fsS http://127.0.0.1:8000/api/v1/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

---

## 4. 关键测试集与当前验证基线

| 测试文件 | 覆盖范围 |
| :--- | :--- |
| `tests/test_cad_constraints.py` | SE(3) 李代数互逆、4f 折叠求解、冲突诊断、分光镜双臂与反射式 SLM 斜入射 |
| `tests/test_sim_optics.py` | 解析高斯聚焦对比、BL-ASM 能量守恒与自动微分梯度 |
| `tests/test_tolerance_phase_a.py` | 偏心/倾斜解析 kick、Phase A Tornado/MC API 与 MCP 集成 |
| `tests/test_camera_sim.py` | 饱和/Binning/噪声、多视场模式、16MP WOI 二进制流、激光 `power_mw` 缩放、曝光/OD/QE 辐射度与 `measured_power_mw` 反演 |
| `tests/test_slm_device.py` | 反射式 SLM 折叠、图层栈物理响应与 PNG 导出 |
| `tests/test_twin_slm_camera.py` | 自动微分雅可比、涡旋衍射奇点（`nd_od=5.0`）、SLM 像差补偿与误差反演、Scaled-FrFT、Michelson 相干干涉 |
| `tests/test_polarization.py` | Malus 定律、波片圆偏振、SLM 轴选择及梯度、双臂正交偏振不干涉、薄透镜等效和相机接口 |
| `tests/test_agent_session.py` | 会话 CRUD 校验、Undo/Redo、灵敏度、WebSocket 广播、MCP 工具链与工程生命周期 |
| `tests/test_api.py` | 健康检查、无状态求解、衍射相机端点、BOM 与非法零焦距 400 拦截 |
| `tests/test_lightroom_workflow.py` | 三阶段冻结与往返、分诊人工 vs SLM 补偿、`virtual_rig` 探针反演 + 点阵合成、`external_stream` 推帧 + MCP 人工升级 |

**历史验证基线（不代表真实硬件已验收）**：

- 相机辐射度改动后，后端全套 `36 passed`，前端类型检查和生产构建通过。后端用例可用 `.venv/bin/pytest --collect-only -q` 查看。
- UI 复查：用含 SLM 的工程从 `design` 切换 `align`，确认约束连线消失、位姿锁定、偏置仍可改；切换 `live` 并启用 `virtual_rig`，确认探针标定和目标合成有结果。在默认激光—透镜—相机工程打开相机抽屉，核对曝光、QE、OD 与 ADU/功率显示。历史 WebKit 对照中，默认 10 mW 光源的仿真反算曾为 `10.07 mW`，不是设备验收阈值。

---

## 5. 已知边界与后续扩展方向

1. **偏振模型边界**：Jones 模型适用于相干近轴光。普通分光镜的 `split_ratio` 不区分 s/p，但各支路的电场分别传输，在探测面按共同偏振轴相干叠加。尚无 PBS、部分相干/退偏振和实测镀膜色散模型。
2. **`scaled_frft` 适用范围**：编译器根据采样条件为无分光路径选择 `scaled_frft`；分光路径、显式 `perturbation_overrides` 走 `bl_asm`。若 SLM 对不同偏振分量施加不同图样，不能共用一套缩放光束参数，使用 `bl_asm` 并核对采样警告。静态 `error_specs` 不等同于运行时 overrides。
3. **实体硬件适配**：不包含厂商 SDK。接入时由外部程序负责触发、曝光/增益、SLM 上屏、超时处理和帧关联，服务端只提供 HTTP 桥接。
