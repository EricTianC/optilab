# OptiLab 设备抽象层与跨平台（Windows / Linux）实机接入指南

本文档面向在实验室实测机器（特别是驱动配置各异的 **Windows 实验台主机**）上执行硬件接入与闭环实验的 **AI Agent 与实验人员**。
设备层设计参考 Hamamatsu X15213 LCOS-SLM、MindVision 工业相机与 `slmsuite` 生态的典型实测工作流，同时完全解耦具体厂商 SDK，支持任意 Windows/Linux 相机与 SLM 驱动接入。

---

## 1. 架构总览与两种接入拓扑

OptiLab 的设备层位于 [`src/optilab/devices/`](../src/optilab/devices/__init__.py)，由四个核心模块组成：
- [`contracts.py`](../src/optilab/devices/contracts.py)：定义平台无关的抽象基类 `SLMHardwareAdapter`、`CameraHardwareAdapter`、数据契约 `SLMDeviceInfo`、`CameraDeviceInfo`、`CapturedFrameBatch`、标定档案 `CameraSLMCalibration`（兼容 `setup.npz`）、8-bit 灰度 `.bmp` 编解码器与 `SaturationError`。
- [`adapters.py`](../src/optilab/devices/adapters.py)：提供内置适配器：
  - `InMemoryMockSLMAdapter` / `InMemoryMockCameraAdapter`（带 DDR 槽位、回读、零级光斑与光栅偏转响应的内存耦合模拟器）；
  - `SlmsuiteSLMAdapter` / `SlmsuiteCameraAdapter`（直接包装任意 `slmsuite` SLM 与 Camera 子类）；
  - `CallableSLMAdapter` / `CallableCameraAdapter`（用几个 Python 回调函数包装任意 Windows `ctypes` DLL、`PySpin`、`harvesters`、`pylablib` 或副屏 DVI/HDMI 窗口）；
  - 动态工厂注册表 `create_slm_adapter("module:factory")` / `create_camera_adapter("module:factory")`。
- [`bridge.py`](../src/optilab/devices/bridge.py)：`HardwareBridgeManager` 统一管理 4 种工作模式：`twin_sim`、`virtual_rig`、`local_driver`（同进程驱动直连）与 `external_stream`（跨进程 HTTP 推流）。
- [`worker.py`](../src/optilab/devices/worker.py)：`HardwareStreamWorker` 跨进程同步器（轮询原生分辨率 SLM 图案 $\rightarrow$ 上屏并等待液晶稳定 `settle` $\rightarrow$ 冲洗相机缓存 `flush` $\rightarrow$ 多帧采集并计算时序噪声/单帧真实峰值 $\rightarrow$ 推送带 `applied_slm_revision` 标记的帧）。

### 拓扑选择建议（Windows AI Agent 请先判断拓扑）

| 拓扑模式 | 适用场景 | 优势 |
| :--- | :--- | :--- |
| **拓扑 A：同进程 `local_driver`** | Windows 相机/SLM 驱动可以直接在运行 OptiLab 后端的 Python (`.venv`) 中导入（例如 `slmsuite_hamamatsu`、`ctypes` DLL、`opencv`、`pylablib`）。 | 服务端可直接执行同步 `SLM 上屏 -> settle -> 相机 flush -> 采集` 闭环，原生支持一键 5 帧探针标定（`/api/v1/session/calibrate-probes`）、ROI 自动曝光与暗场扣除。 |
| **拓扑 B：跨进程 `external_stream` + `HardwareStreamWorker`** | 厂商 SDK 绑定了特定 Python 版本（如 Python 3.8/3.10）、32 位进程、独立管理员终端（如访问 Windows `\\.\E:` 原始卷），或 OptiLab 部署在另一台机器。 | 硬件进程只需实例化 `SLMHardwareAdapter` + `CameraHardwareAdapter` 并运行 `HardwareStreamWorker.run_forever()`，通过 HTTP 与 OptiLab 保持严格版本同步。 |

---

## 2. 核心物理约定与实测防坑准则（必读）

从前期实测（15×15 均匀焦点阵列、平顶圆斑阵列、DVI/USB 混合控制）总结出的硬性不变量，已固化在 `SLMHardwareAdapter` 与 `CameraHardwareAdapter` 基类中：

1. **分辨率 `(nx, ny)` vs. 数组形状 `(ny, nx)`**：
   - `resolution` / `sensor_resolution` 永远表示为 **`(width_px, height_px) = (nx, ny)`**（如 Hamamatsu SLM `(1272, 1024)`，MindVision 相机 `(4608, 3456)`）。
   - 所有 2D NumPy 图像与相位数组永远为行优先 **`shape == (height_px, width_px) == (ny, nx)`**（第 0 维是行 `y / j`，第 1 维是列 `x / i`）。
   - `roi_px` 永远表示为 **`(x0, y0, width, height)`**（像素整数坐标）。
2. **SLM 基底波前校正（`base_correction_rad`）与业务相位层分离**：
   - 真实 SLM 必须加载背板平整度校正图（如厂商 `Correction_patterns/CAL_SLM_780nm.bmp` 或 `setup.npz` 中的 `phase_correction`）。
   - 在 OptiLab 中，通过 `slm_adapter.load_vendor_correction_bmp(...)` 或 `POST /api/v1/hardware/slm/{node_id}/correction` 设置**基底校正层**。此后无论 UI 或优化算法如何修改/清空 `phase_layers`，合成最终硬件灰阶图时都会自动叠加基底校正，绝不会丢失背板补偿。
   - 若实验使用 SLM 分光衰减掩模（`attenuation_phase`），请勿将其混入 `phase_correction` 永久保存。
3. **波长 $2\pi$ 灰阶标定（`v_2pi`）与液晶稳定等待（`settle_time_ms`）**：
   - 8-bit 灰阶 `0..255` 在不同波长下对应的 $2\pi$ 电平 `v_2pi` 可能小于 255。`SLMDeviceInfo.v_2pi` 控制 $[0, 2\pi) \rightarrow [0, v_{2\pi}]$ 的线性量化。
   - 每次写入新相位图后必须等待液晶稳定（默认 `settle_time_ms = 80.0 ms`），随后相机**必须先 `flush()` 丢弃驱动环形缓冲区中的旧帧**再采集。
4. **相机曝光锁定、离轴信号 ROI 自动曝光与零级光隔离**：
   - **严禁开启相机自动曝光（`auto_exposure=False`）**，且在闭环反馈期间严禁改变曝光时间或增益。
   - 画面中未调制的零级光斑（0th order）往往极亮甚至饱和，而离轴一阶目标区域（Signal ROI）未饱和。`camera_adapter.auto_expose_roi(roi_px=...)` 只检测 `roi_px` 内的原始单帧峰值，将其调节至满量程的 `10%–65%`。
   - **单帧真实峰值判据**：多帧平均（如 `frames=5`）可能掩盖单帧偶发削顶；`CapturedFrameBatch.raw_peak_adu` 统计的是**平均前所有单帧在 ROI 内的最大原始 ADU**。若在最小曝光下仍饱和（$\ge 99\%$ 满量程），会抛出 `SaturationError`——此时必须通过 MCP `request_human_intervention` 提示实验员增加物理 ND 衰减片或降低激光功率，不可在饱和图像上继续闭环优化。
5. **时序噪声 vs. 空间背景光晕**：
   - 当 `frames >= 2` 时，`CapturedFrameBatch.temporal_std_adu` 计算的是连续多帧在每个像素上的**时序均值标准误**（对应 `top_hat_array.capture_with_noise`），不能把背景环中确定性的衍射光晕空间起伏当作检测器时序噪声。
   - 暗场（`capture_dark_frame`）必须在**完全相同的曝光时间与模拟/数字增益**下采集；一旦更改曝光或增益，`CameraHardwareAdapter.capture(subtract_dark=True)` 会自动拦截并要求重新采集暗场。

---

## 3. Windows 机器 AI Agent 快速接入模板

### 场景 1：Windows 机器使用 `slmsuite` 或 `slmsuite_hamamatsu`（无需写驱动代码）

如果 Windows 机器连接的是 Hamamatsu USB 控制器（在资源管理器中显示卷标为 `SLMdriver` 的盘符，如 `E:`，需以**管理员权限**运行终端以获取原始卷读写权限）和 `slmsuite` 支持的相机（如 MindVision / Thorlabs / Basler / FLIR）：

```python
# 直接通过 REST API 或 MCP configure_hardware_bridge 切换到 local_driver 模式：
import httpx

httpx.post("http://127.0.0.1:8000/api/v1/hardware/config", json={
    "mode": "local_driver",
    "slm_driver_spec": "slmsuite_hamamatsu",
    "slm_driver_kwargs": {
        "device": "E:",          # Windows 盘符（或省略以自动搜索 SLMdriver 卷标）
        "wavelength_nm": 780.0,
        "settle_time_ms": 80.0,
    },
    "camera_driver_spec": "slmsuite_mindvision",
    "camera_driver_kwargs": {
        "serial": "<CAMERA_SERIAL>",
    },
})
```

---

### 场景 2：Windows 机器使用自定义厂商 SDK / DLL / DVI 副屏窗口（推荐 ~25 行适配器模块）

如果 Windows 机器上的 SLM（如 Holoeye / Meadowlark / Santec / 厂商 DLL / HDMI 扩展屏窗口）或相机（如 Daheng / Hikrobot MVS / PySpin / Harvesters / OpenCV）使用独立 SDK，AI Agent 只需在项目根目录或 `PYTHONPATH` 下新建一个脚本（例如 `windows_rig_driver.py`）：

```python
"""Windows 实验台自定义硬件适配器示例 (windows_rig_driver.py)"""
import numpy as np
from optilab.devices import CallableSLMAdapter, CallableCameraAdapter

def create_windows_slm(**kwargs):
    # 在此初始化你的 Windows SLM SDK 或全屏无边框扩展屏窗口
    width, height = 1272, 1024

    def write_gray(levels_u8: np.ndarray, slot: int) -> None:
        # levels_u8.shape == (height, width) == (1024, 1272), dtype == uint8
        # 调用你的 Windows SDK 上传函数，例如 sdk.WriteFrame(levels_u8)
        pass

    return CallableSLMAdapter(
        write_gray_fn=write_gray,
        driver_name="windows_custom_slm",
        serial_number="WIN-SLM-01",
        resolution=(width, height),
        pixel_pitch_um=(12.5, 12.5),
        bit_depth=8,
        wavelength_nm=float(kwargs.get("wavelength_nm", 780.0)),
        v_2pi=kwargs.get("v_2pi"),
        settle_time_ms=float(kwargs.get("settle_time_ms", 80.0)),
    )

def create_windows_camera(**kwargs):
    # 在此初始化你的 Windows 相机 SDK，务必关闭自动曝光 (Auto Exposure = Off)!
    width, height = 4608, 3456
    state = {"exposure_ms": 0.03, "gain": 1.0}

    def set_exposure_ms(ms: float) -> float:
        # 调用相机 SDK 设置曝光时间（注意单位换算：1 ms = 1000 us = 0.001 s）
        state["exposure_ms"] = ms
        return ms

    def set_gain(gain: float) -> None:
        state["gain"] = gain

    def flush() -> None:
        # 丢弃相机缓存队列中的旧帧
        pass

    def grab_frame() -> np.ndarray:
        # 从相机 SDK 抓取单帧单色二维数组，shape == (height, width), dtype == uint8 或 uint16
        return np.zeros((height, width), dtype=np.uint8)

    return CallableCameraAdapter(
        grab_frame_fn=grab_frame,
        set_exposure_ms_fn=set_exposure_ms,
        set_gain_fn=set_gain,
        flush_fn=flush,
        driver_name="windows_custom_camera",
        serial_number="WIN-CAM-01",
        sensor_resolution=(width, height),
        pixel_pitch_um=(1.34, 1.34),
        bit_depth=8,
        exposure_ms=state["exposure_ms"],
    )
```

随后只需通过 REST 或 MCP 动态挂载该模块：

```bash
curl -fsS -X POST http://127.0.0.1:8000/api/v1/hardware/config \
  -H 'Content-Type: application/json' \
  -d '{
    "mode": "local_driver",
    "slm_driver_spec": "windows_rig_driver:create_windows_slm",
    "camera_driver_spec": "windows_rig_driver:create_windows_camera"
  }'
```

---

### 场景 3：跨进程 / 跨环境运行 `HardwareStreamWorker`（`external_stream` 模式）

如果硬件驱动只能在单独的 Windows Python 环境或管理员进程中运行，先把 OptiLab 设为 `external_stream` 模式，然后在硬件 Python 进程中运行：

```python
from optilab.devices import HardwareStreamWorker
from windows_rig_driver import create_windows_slm, create_windows_camera

slm = create_windows_slm()
cam = create_windows_camera()

with HardwareStreamWorker(
    slm=slm,
    camera=cam,
    server_url="http://127.0.0.1:8000",
    slm_node_id="slm1",
    camera_node_id="cam1",
    frames_to_average=3,
    subtract_dark=True,
) as worker:
    # 单步同步验证（拉取原生分辨率 SLM 图案 -> 上屏并等待 settle -> 冲洗相机并采集 3 帧 -> 推送）
    receipt = worker.step_once(force_slm=True)
    print("Sync receipt:", receipt)
    # 持续后台同步循环
    worker.run_forever(poll_interval_s=0.05)
```

---

## 4. 硬件层 REST API 与 MCP 工具清单

| 功能 | REST 端点 | 对应 MCP 工具 | 说明 |
| :--- | :--- | :--- | :--- |
| **切换硬件模式/挂载驱动** | `POST /api/v1/hardware/config` | `configure_hardware_bridge` | 支持 `twin_sim`、`virtual_rig`、`local_driver`（可传 `slm_driver_spec` / `camera_driver_spec`）、`external_stream` |
| **查询硬件与同步状态** | `GET /api/v1/hardware/status` | `get_bench_state` | 查看驱动信息、基底校正、标定摘要及 `is_synced_to_slm` |
| **加载 SLM 厂商校正 BMP / LUT** | `POST /api/v1/hardware/slm/{id}/correction` | `set_slm_hardware_correction` | 支持 `bmp_path`（如 `CAL_SLM_780nm.bmp`）、`bmp_b64`、`phase_rad`、`v_2pi`、`clear` |
| **获取原生 SLM 图案** | `GET /api/v1/hardware/slm/{id}/active-pattern?native=true` | `slm_get_preview` | 返回原生 `(res_x, res_y)` 尺寸的 `quantized_u8_b64`、`slm_phase_revision`、`png_url`、`bmp_url` |
| **导出 1:1 灰度 PNG / BMP** | `GET /api/v1/session/slm/{id}/export.png`<br>`GET /api/v1/session/slm/{id}/export.bmp` | — | 导出包含基底校正的 1:1 8-bit 灰度 `.png` 或 `.bmp`（可直接传给 `Write_FMemBMP`） |
| **配置实机相机参数** | `POST /api/v1/hardware/camera/configure` | `configure_hardware_camera` | 设置 `exposure_ms`、`analog_gain`、`digital_gain`、`auto_exposure=False`、`roi_px`、`frames_to_average` |
| **信号 ROI 安全自动曝光** | `POST /api/v1/hardware/camera/auto-expose` | `auto_expose_hardware_camera` | 仅针对 `roi_px` 调节曝光至 `10%–65%`；若最小曝光仍饱和返回 HTTP 409 (`SaturationError`) |
| **采集 / 清除暗场** | `POST /api/v1/hardware/camera/dark-frame` | `capture_hardware_dark_frame` | 在当前曝光与增益下采集多帧平均暗场并启用自动扣除 |
| **导入 `setup.npz` 标定档案** | `POST /api/v1/hardware/calibration/load-npz` | `load_hardware_calibration_npz` | 加载 `setup.npz`（`slmsuite` 标定档案）的 `M`、`b`、`phase_correction` 与波长/像元参数 |
| **采集当前硬件帧** | `GET /api/v1/hardware/capture` | `capture_hardware_frame` | 在 `local_driver` 下自动同步 SLM 后触发相机采集并返回图像矩与原始帧流 |
| **外部 Worker 推帧** | `POST /api/v1/hardware/camera/{id}/push-frame` | — | 推送 `<u2` base64 帧及 `applied_slm_revision`、`raw_peak_adu`、`temporal_noise_std` |
