# OptiLab CAD & Differentiable Optical Digital Twin — 方案设计与技术选型说明书

启动、实机标定及接口速查见 [工程交接文档](HANDOFF.md)。

## 1. 系统总体愿景与分层架构

**OptiLab** 是一套面向现代光学实验室的数字孪生与光路辅助设计（CAD + Differentiable Physics）平台，旨在打通“**机械约束排布 → 理想物理光场模拟 → 真实误差建模与 SLM/Camera 闭环数控优化**”三大核心闭环。

### 1.1 分层架构设计

```
+-----------------------------------------------------------------------+
|  展示与交互层 (Web 3D CAD Workbench)                                   |
|  React 19 + TypeScript + React-Three-Fiber (Three.js) + Zustand       |
|  - 光学平台 25mm/1" 螺孔网格视图与元件拖拽吸附                          |
|  - 约束树管理 (Coaxial / AxialDistance / Reflection / TablePlane)     |
|  - 实时高斯光束双曲面三维包络与 2D 复振幅/光强/相位热力图渲染             |
+-----------------------------------+-----------------------------------+
                                    | REST (JSON / binary) + WebSocket (JSON)
+-----------------------------------v-----------------------------------+
|  通信与状态同步层 (Backend API & Orchestration)                        |
|  FastAPI + Pydantic v2 + Uvicorn + WebSocket + MCP JSON-RPC 2.0         |
|  - /api/v1/cad/solve, /sim/gaussian : 无状态 SE(3) 求解与高斯模拟       |
|  - /api/v1/session/*, /session/ws   : Lightroom 三阶段权威会话与同步    |
|  - /api/v1/hardware/*, /calibrate-probes, /synthesize-target : 虚实闭环  |
|  - /api/v1/mcp                      : 协同 Agent MCP 工具端点           |
+-----------------------------------+-----------------------------------+
                                    | In-Process Tensor & Array Interop
+-----------------------------------v-----------------------------------+
|  核心计算内核层 (Physics, Devices & Twin Kernel)                       |
|  1. CAD 约束内核 (optilab.core.se3 + optilab.cad.constraints)         |
|     - SE(3) 李群/李代数刚体运动学 + SciPy TRF + 多支路 DAG 光轴追踪      |
|  2. 理想模拟内核 (optilab.sim.gaussian + diffraction + camera_sim)     |
|     - 像散三维高斯复参数 q + 可微 BL-ASM/Scaled-FrFT + 精确像素积分相机  |
|  3. 器件与孪生优化内核 (optilab.devices.* + optilab.twin.*)            |
|     - SLMDevice 图层栈、HardwareBridgeManager、compile_bench_wavefront、 |
|       analyze_alignment_triage 四级物理分诊、探针反演与目标波前优化      |
+-----------------------------------------------------------------------+
```

### 1.2 核心技术栈选型对比与决策依据

| 模块层次 | 选型方案 | 备选方案 | 选型依据 |
| :--- | :--- | :--- | :--- |
| **几何约束求解器** | 自研 $\text{SE}(3)$ 李代数切空间 + `scipy.optimize.least_squares` (TRF) | `python-solvespace` (C++ FFI)、`sympy` 符号求解 | 1) 无 C++ 跨平台/Python 3.14 ABI 编译障碍；<br>2) 天然支持三维有向光端口与矢量反射定律约束；<br>3) SVD 零空间可直接诊断欠约束自由度（DoF）与冲突约束。 |
| **宏观光束引擎** | 正交双主截面高斯复参数 $q$ + 广义 ABCD 传输矩阵 | 纯光线追迹（Geometrical Ray Tracing） | 几毫秒内完成全光路计算，精准给出束腰 $w_0$、光斑 $w(z)$、曲率半径 $R(z)$、瑞利长度 $z_R$、Gouy 相位与斜入射像散，比纯几何光线追迹更贴合激光光路。 |
| **精细波前传播引擎** | PyTorch 可微带限角谱法（BL-ASM）+ FFT2 | LightPipes (C++)、NumPy FFT | PyTorch 提供原生复数张量 `torch.complex64/128` 自动微分（Autograd），使光学传播与 SLM 相位图优化无缝统一在同一计算图，支持 GPU 加速。 |
| **Web 3D 前端** | React 19 + `@react-three/fiber` + Three.js + Zustand | Qt/VTK 桌面端、Babylon.js | 浏览器零安装跨平台；Three.js 声明式场景图与 Zustand 状态树完美契合装配体约束编辑与光束参数实时绑定。 |
| **服务端框架** | FastAPI + Pydantic v2 | Flask、gRPC | Schema 校验与异步接口；WebSocket 广播会话快照，大帧通过 HTTP 下载。 |

---

## 2. 第一部分：类 SolidWorks 光路几何约束建模方案

### 2.1 刚体位姿与光学端口（Port）拓扑抽象

每个光学仪器节点 $i$ 拥有世界坐标系下的刚体位姿 $\mathbf{T}_i = (\mathbf{R}_i, \mathbf{t}_i) \in \text{SE}(3)$，并在局部坐标系下声明若干有向光学端口 $p \in \mathcal{P}_i$：

$$
\mathbf{p}_w = \mathbf{R}_i \mathbf{p}_{\text{local}} + \mathbf{t}_i, \qquad \mathbf{d}_w = \mathbf{R}_i \mathbf{d}_{\text{local}}
$$

典型元件端口定义如下：
- **激光器（Laser）**：`out` 端口位于前端面中心，主方向 $\mathbf{d}_{\text{local}} = [1, 0, 0]^T$。
- **薄透镜和透射式 SLM**：`in` 方向为 $[-1,0,0]^T$，`out` 方向为 $[1,0,0]^T$。
- **反射镜、反射式 SLM**：`normal` 端口位于反射面中心，局部方向为 $[-1,0,0]^T$。
- **相机（Camera）**：`in` 端口位于靶面中心，接收方向 $\mathbf{d}_{\text{local}} = [-1, 0, 0]^T$。

### 2.2 核心几何约束原语数学定义

1. **台面网格吸附约束（`TablePlaneConstraint`）**：
   强制光学元件光轴高度锁定在标准接杆（Post）高度 $h_{\text{post}}$ 上，且光轴保持水平（Pitch/Roll 为零），可选对 XY 螺孔（25 mm 公制或 25.4 mm 英制）进行吸附：
   $$r_z = z_i - h_{\text{post}}, \qquad r_{\text{level}} = d_{w, z}$$
   若开启网格吸附，增加最近孔位偏差残差 $(x_i - \text{round}(x_i / g)g, y_i - \text{round}(y_i / g)g)$。

2. **共光轴约束（`CoaxialConstraint`）**：
   令端口 $A$ 的出射射线 $(\mathbf{p}_A, \mathbf{d}_A)$ 与端口 $B$ 的入射端口 $(\mathbf{p}_B, \mathbf{d}_B)$ 共线且相向对接（即 $\mathbf{d}_B = -\mathbf{d}_A$）：
   - **正交位置偏心（2 DoF 独立约束）**：将矢量 $\Delta \mathbf{p} = \mathbf{p}_B - \mathbf{p}_A$ 投影至垂直于 $\mathbf{d}_A$ 的正交基 $\{\mathbf{u}_1, \mathbf{u}_2\}$ 上：
     $$r_{\perp, 1} = \Delta \mathbf{p} \cdot \mathbf{u}_1, \qquad r_{\perp, 2} = \Delta \mathbf{p} \cdot \mathbf{u}_2$$
   - **反向共轴对准（2 DoF 独立约束）**：
     $$r_{\text{dir}, 1} = (\mathbf{d}_A + \mathbf{d}_B) \cdot \mathbf{u}_1, \qquad r_{\text{dir}, 2} = (\mathbf{d}_A + \mathbf{d}_B) \cdot \mathbf{u}_2, \qquad r_{\text{anti}} = \max(0, 1 + \mathbf{d}_A \cdot \mathbf{d}_B) \text{ (消歧义反平行保护)}$$

3. **轴向间距约束（`AxialDistanceConstraint`）**：
   精确控制元件沿主光轴的光学间距 $L_{\text{target}}$（如 $4f$ 系统中的 $f_1 + f_2$）：
   $$r_{\text{dist}} = (\mathbf{p}_B - \mathbf{p}_A) \cdot \mathbf{d}_A - L_{\text{target}}$$

4. **反射定律折转约束（`MirrorReflectionConstraint`）**：
   针对入射端口 $(\mathbf{p}_{\text{in}}, \mathbf{d}_{\text{in}})$、反射镜中心与法线 $(\mathbf{p}_M, \mathbf{n}_M)$ 及目标下游端口 $(\mathbf{p}_{\text{out}}, \mathbf{d}_{\text{out}})$：
   - 入射光轴穿过镜面中心：$(\mathbf{p}_M - \mathbf{p}_{\text{in}}) \perp \mathbf{d}_{\text{in}}$（2 维横向误差）；
   - 镜面反射向量 $\mathbf{d}_{\text{refl}} = \mathbf{d}_{\text{in}} - 2(\mathbf{d}_{\text{in}} \cdot \mathbf{n}_M)\mathbf{n}_M$ 与下游接收端口相向对齐 $\mathbf{d}_{\text{refl}} + \mathbf{d}_{\text{out}} = \mathbf{0}$，且下游端口中心位于反射射线上 $(\mathbf{p}_{\text{out}} - \mathbf{p}_M) \perp \mathbf{d}_{\text{refl}}$。

### 2.3 $\text{SE}(3)$ 切空间求解与自由度（DoF）诊断

为避免欧拉角万向锁（Gimbal Lock）与四元数单位长度约束退化，求解器以当前装配体位姿 $\{\mathbf{T}_i^{(0)}\}$ 为参考点，在每个自由元件的李代数切空间引入增量旋量 $\boldsymbol{\xi}_i = [\boldsymbol{\rho}_i, \boldsymbol{\omega}_i]^T \in \mathbb{R}^6$：

$$
\mathbf{T}_i(\boldsymbol{\xi}_i) = \mathbf{T}_i^{(0)} \exp([\boldsymbol{\xi}_i]_\wedge)
$$

使用信任域反射法（TRF）最小化 $\frac{1}{2}\|\mathbf{r}(\boldsymbol{\xi})\|_2^2$。求解收敛后，对最终雅可比矩阵 $\mathbf{J} \in \mathbb{R}^{M \times 6N_{\text{free}}}$ 进行奇异值分解 $\mathbf{J} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$：
- **有效秩**：$\text{rank}(\mathbf{J}) = \#\{\sigma_k > \tau \cdot \sigma_{\max}\}$；
- **剩余自由度**：$\text{DoF}_{\text{rem}} = 6 N_{\text{free}} - \text{rank}(\mathbf{J})$（当 $\text{DoF}_{\text{rem}} = 0$ 且残差 $< 10^{-7}$ 时提示“完全约束 / Fully Constrained”）；
- **过约束/冲突检测**：当迭代终止后最大残差 $\|\mathbf{r}\|_\infty > 10^{-4}$ 时，自动按约束条目归因最大残差分量并标红告警。

---

## 3. 第二部分：精细参数理想光学模拟方案

### 3.1 实时交互级：双截面三维高斯光束 ABCD / $q$ 参数追踪

高功率与连续激光实验关注光斑半径、发散角、像散及口径截断。光束由两个正交主截面（子午面 $t$ 与弧矢面 $s$）的复光束参数描述：

$$
\frac{1}{q_k(z)} = \frac{1}{R_k(z)} - i \frac{M_k^2 \lambda}{\pi n w_k^2(z)}, \qquad k \in \{t, s\}
$$

对于任意由 CAD 约束求解出的光路序列 $\{S_1, S_2, \dots, S_K\}$：
- **自由空间段（长度 $L$）**：$\mathbf{M}_{\text{free}}(L) = \begin{bmatrix} 1 & L \\ 0 & 1 \end{bmatrix}$，$q_{\text{out}} = q_{\text{in}} + L$；Gouy 相位累积 $\Delta \psi_k = \arctan\left(\frac{\text{Re}(q_{\text{out}})}{\text{Im}(q_{\text{out}})}\right) - \arctan\left(\frac{\text{Re}(q_{\text{in}})}{\text{Im}(q_{\text{in}})}\right)$。
- **薄透镜 / 曲率反射镜（焦距 $f$，斜入射角 $\theta$）**：考虑斜入射像散修正
  $$f_t = f \cos\theta, \qquad f_s = \frac{f}{\cos\theta}, \qquad \mathbf{M}_{\text{lens}, k} = \begin{bmatrix} 1 & 0 \\ -1/f_k & 1 \end{bmatrix}$$
- **圆形孔径与光功率**：孔径透过率近似为 $T = 1 - \exp[-2R_{\mathrm{ap}}^2/(w_t w_s)]$。`propagate_gaussian_workbench` 从激光器 `power_mw` 出发，按分光比和孔径透过率递推；`before.power_mw` 和 `after.power_mw` 是名义光路的功率估计，不是功率计读数。

### 3.2 精细场分布级：PyTorch 可微带限角谱法（BL-ASM）

当光路包含 SLM 相位调制、硬边光阑衍射或高阶波前像差时，采用基于傅里叶光学的标量复振幅传播引擎：

1. **带限角谱传递函数**：
   $$U(x, y; z) = \mathcal{F}^{-1}\left\{ \mathcal{F}\{U(x, y; 0)\} \cdot H_{\text{BL}}(f_x, f_y; z) \right\}$$
   $$H(f_x, f_y; z) = \exp\left(i 2\pi z \sqrt{\frac{1}{\lambda^2} - f_x^2 - f_y^2}\right) \cdot \mathbf{1}_{\text{evanescent}} \cdot \mathbf{1}_{|f_x| \le f_{x,\lim}, |f_y| \le f_{y,\lim}}$$
   其中频率截止带宽 $f_{x,\lim} = \frac{1}{\lambda \sqrt{(2\Delta f_x z)^2 + 1}}$（Matsushima & Shimobaba 准则），有效抑制长距离传播中传递函数相位混叠（Aliasing）。
2. **元件透射算子（全可微）**：
   - 薄透镜二次相位因子：$\exp\left(-i \frac{\pi}{\lambda f} \left[(x - \Delta x)^2 + (y - \Delta y)^2\right]\right) \cdot \exp\left(i \frac{2\pi}{\lambda}(\theta_x x + \theta_y y)\right)$。
   - Zernike 波前像差注入：$\exp\left(i \sum_{j=1}^{15} c_j Z_j(\rho, \theta)\right)$，覆盖离焦（Defocus）、$0^\circ/45^\circ$ 像散（Astigmatism）、彗差（Coma）、三叶草（Trefoil）与球差（Spherical）。

---

## 4. 第三部分：误差建模与 SLM + Camera 数控闭环优化方案

### 4.1 物理位置误差与公差建模

在数字孪生体中，每个元件的真实状态由理想 CAD 位姿叠加 6-DoF 安装微扰旋量与加工公差构成：

$$
\mathbf{T}_i^{\text{actual}} = \mathbf{T}_i^{\text{ideal}} \exp([\boldsymbol{\epsilon}_i]_\wedge), \qquad \boldsymbol{\epsilon}_i = [\Delta x, \Delta y, \Delta z, \Delta \theta_x, \Delta \theta_y, \Delta \theta_z]^T \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_i)
$$

引擎提供两种误差定量评估模式：
1. **自动微分雅可比灵敏度矩阵（Jacobian Sensitivity）**：
   通过 `torch.autograd.functional.jacobian` 单次反向/前向自动微分直接求解输出评价指标（质心漂移 $\bar{x}, \bar{y}$、峰值光强 / Strehl 比、耦合效率）对所有元件 $(\Delta x, \Delta y, \Delta z, \Delta \theta_x, \Delta \theta_y, \Delta f)$ 的一阶偏导，精准识别“最敏感元件”（Tolerance Bottleneck）。
2. **蒙特卡洛公差分布仿真（Monte Carlo Tolerance Analysis）**：
   对随机误差分布进行批量采样传播，输出关键指标的 $P_{10}/P_{50}/P_{90}$ 分位数与良率估计。

### 4.2 SLM 与 Camera 精细硬件数字孪生模型

为避免“仿真完美但上机失效（Sim-to-Real Gap）”，在计算图中精确嵌入硬件非理想特性：

1. **液晶空间光调制器（SLM）退化链**：
   - **相位包裹与 $2^b$-bit LUT 量化**：采用直通估计器（Straight-Through Estimator, STE）保持梯度流：
     $$\hat{\phi} = \phi_{\text{wrap}} + \text{sg}\left(Q_b(\phi_{\text{wrap}}) - \phi_{\text{wrap}}\right), \qquad Q_b(\phi) = \frac{2\pi}{2^b}\text{round}\left(\frac{\phi \cdot 2^b}{2\pi}\right)$$
   - **像素间边缘电场串扰（Fringing Field Crosstalk）**：对量化相位施加高斯空间卷积核 $\phi_{\text{eff}} = G_{\sigma_{\text{px}}} * \hat{\phi}$，模拟邻近电极电场耦合导致的相位阶跃平滑。
   - **有限填充因子（Fill Factor $\eta_{\text{fill}}$）**：在 SLM 平面乘以 $\sqrt{\eta_{\text{fill}}}$ 有效反射振幅因子。
2. **相机辐射度学**：`twin.bench_twin.CameraSensorModel` 用于可微强度优化；`sim.camera_sim.simulate_camera_capture` 将光强变成带噪 ADU 帧。以曝光秒数 $t$、量子效率 $\eta$、光学密度 OD 和衰减前像元功率 $P_{\mathrm{pixel}}$（W）计算期望光电子数：

   $$N_e = \frac{P_{\mathrm{pixel}}\,10^{-\mathrm{OD}}\,t}{hc/\lambda}\,\eta.$$

   高斯模式用 `erf` 积分像元面积；衍射模式用采样辐照度乘有效像元面积。再加入暗电流、散粒噪声和读出噪声，施加满阱与 ADC 限幅。`measured.measured_power_mw` 和 `measured.measured_peak_irradiance_mw_per_mm2` 来自仿真 ADU 的反算，按配置的 OD 折算回衰减前；饱和、裁剪、欠采样或标定参数不准时不能当作真实读数。

### 4.3 闭环数控应用：像差补偿与相位多样性误差反演

依托全链路可微前向模型 $\mathcal{F}(\boldsymbol{\Theta}_{\text{SLM}}, \boldsymbol{\epsilon})$，系统支持两大核心智能闭环任务：
1. **波前预补偿与全息整形（Wavefront Compensation & Beam Shaping）**：
   在上游中继/准直透镜存在未知或已知偏心、倾斜与 Zernike 像差导致焦斑 Strehl 比严重退化（如 $< 0.35$）时，以相机采集目标光强分布 $I_{\text{target}}$ 为监督，联合使用归一化负相关性/MSE 损失与总变分（Total Variation）相位平滑正则项：
   $$\mathcal{L}(\boldsymbol{\Theta}_{\text{SLM}}) = \| \tilde{I}_{\text{cam}}(\boldsymbol{\Theta}_{\text{SLM}}) - \tilde{I}_{\text{target}} \|_2^2 + \lambda_{\text{peak}}\left(1 - \frac{\max I_{\text{cam}}}{\max I_{\text{ideal}}}\right) + \lambda_{\text{TV}}\|\nabla \boldsymbol{\Theta}_{\text{SLM}}\|_1$$
   通过 Adam 优化器迭代更新 SLM 灰阶控制图，恢复近衍射极限焦点（Strehl 比 $> 0.85$）或任意定制光场（多焦点阵列、涡旋光束等）。
2. **相位多样性安装误差反演（Phase Diversity System Identification）**：
   固定一组已知的多样性探针相位图 $\{\boldsymbol{\Theta}^{(m)}_{\text{SLM}}\}_{m=1}^M$，采集对应的相机强度图像 $\{I_{\text{meas}}^{(m)}\}_{m=1}^M$，将上游元件安装误差参数 $\hat{\boldsymbol{\epsilon}}$ 设为待优化叶节点（Leaf Tensor），通过梯度下降联合拟合全部测量图像，高精度反演实验台架上肉眼难以直接测量的微米级偏心 $(\Delta x, \Delta y)$ 与毫弧度级倾斜 $(\Delta \theta_x, \Delta \theta_y)$。

---

## 5. 当前原型实现状态与交互协作架构补充

在完成核心三闭环原型后，系统面向工业化桌面交互与人机/Agent 协同进一步演进为以下落地形态：

1. **浅灰工程风双视图工作台（2D 原理图为主 + 3D 装配体为辅）**：
   - **2D 俯视原理图（`Schematic2DCanvas`）**：Canvas2D 渲染 25 mm / 25.4 mm 螺孔阵列 + SVG 矢量光学符号；支持空白处左键/右键拖拽平移、`F` 键居中适配视野（含未命中下游的琥珀色虚线逸出分支 `escaped_rays`）、`W` 共轴连线（端口句柄沿方向外引 22 px 防重叠）、`D` 智能尺寸及双击原地改距、`M` 反射配合，以及 `design` 阶段属性面板的分支感知目标对准（`DesignAlignmentPanel` / `POST /api/v1/session/align` / MCP `align_to_target`）。
   - **3D 装配体视口（`OpticalBenchCanvas`）**：浅灰工作室光照与双曲面 Gaussian 包络，与 2D 共用同一构型。
   - **底部分析抽屉（`AnalysisDrawer`）**：集成 `w(z)` 剖面（极值标注 + 悬浮十字准线读数）、元件端口指标表（含各节点光功率 `power_mw` 与透过率）、台面最近 M6 螺孔 BOM 表、**Phase A 公差灵敏度**（Tornado 排行 + 蒙特卡洛靶面散点 + 2D $3\sigma$ 包络）与**相机成像模拟**（支持 `gaussian` / `diffraction` 引擎、`exposure_ms` / `nd_od` / `QE` 标定辐射度学、`measured_power_mw` 实测功率反演、`auto_roi`/`full_sensor`/`pixel_1to1`/`custom_fov`/`woi` 视场、2D ADU 热力图、1x/2x/4x 放大镜模态框及大帧二进制流拉取）。
2. **Lightroom 式非破坏性三阶段实验工作流（`design` → `align` → `live`）**：
   - `design`（设计态）编辑名义位姿 `node.pose` 与几何配合约束；进入 `align`（装调态）或 `live`（联机态）后自动冻结名义 CAD 几何，仅允许调整 `node.error_spec` 与 SLM/相机调控参数；
   - **四级物理分诊引擎（`optilab.twin.triage.analyze_alignment_triage`）**：自动识别孔径截光（$>2\%$）或超闪耀预算的 `human_must_adjust`（给出最灵敏上游旋钮建议）与 `slm_absorbable`（支持一键加载光栅+数字透镜补偿）。
3. **CAD 到可微波前图统一编译与完整 SLM 器件抽象**：
   - `optilab.cad.constraints` 支持分光镜 `beamsplitter` 多支路 DAG 追踪与圆形/矩形光阑 `aperture`；
   - `optilab.devices.slm` 与 `SLMPhaseModal` 支持 `transmissive`/`reflective` 几何模式、`phase`/`amplitude` 调制模式、非破坏性基底平坦化修正（`base_correction_rad` + `v_2pi`）、`grating`/`lens`/`vortex`/`zernike`/`custom` 可叠加图层栈、Python `slm.set_phase()` / MCP `slm_set_phase` 以及 1:1 8-bit PNG/BMP 导出；
   - `optilab.twin.bench_twin.compile_bench_wavefront` 直接将当前 CAD 装配体编译为 PyTorch 可微计算图（支持 `bl_asm` 与无混叠 `scaled_frft`）。
   - `COLL` / `COLLECT` 复用等效薄透镜模型。衍射路径可使用双分量 Jones 场，模拟线偏振片、波片、镜面 s/p 响应和按偏振轴调制的 SLM；DAG 各支路在探测面统一偏振基底后相干叠加，再计算强度和积分 Stokes。高斯与公差分析仍走标量模型。
4. **虚实桥接、跨平台设备抽象层、在位探针标定与多 Agent 协同**：
   - `optilab.devices.bridge.HardwareBridgeManager` 支持 `twin_sim`、`virtual_rig`（隐藏真实装调偏差）、`local_driver`（同进程插件式 `SLMHardwareAdapter` / `CameraHardwareAdapter`，兼容 `slmsuite`、`Callable*` 钩子或动态 `"module:factory"`）与 `external_stream`（配合 `HardwareStreamWorker` 实现跨进程/跨主机帧版本同步）；
   - 原生支持 `setup.npz`（傅里叶频域仿射矩阵 $M, b$ 与基底相位修正）双向读写、离轴一级信号 ROI 自动曝光、未平均单帧防饱和与暗场扣除；
   - 支持 5 帧 SLM-Camera 相位多样性探针在位反演（`/api/v1/session/calibrate-probes`）与基于实测位形的目标波前优化（`/api/v1/session/synthesize-target`：单焦点、$3\times 3$ 点阵、平顶光斑 Top-Hat、涡旋光环）；
   - 提供服务端托管 60 步撤销栈、`.optilab_projects/*.optilab.json` 持久化、WebSocket 广播（`/api/v1/session/ws`）及标准 MCP JSON-RPC 2.0（`/api/v1/mcp`，共 35 个工具，含人工介入升级通知 `request_human_intervention`）。
5. **后续演进边界**：
   - 偏振分束器 `PBS`、部分相干和真实镀膜色散待扩展；普通分光器在两种偏振上使用同一个分光系数。
6. **工程交接与实机接入**：见 [运行手册](HANDOFF.md) 与 [设备抽象层与 Windows 实测接入指南](HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md)。
