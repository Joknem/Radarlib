# RadarForge 目录与模块职责

本页对应当前实现；长期目标见 [vision.md](vision.md)，运行与插件用法见 [user-guide.md](user-guide.md)。

## 顶层和各级目录

| 目录 | 职责 | 是否提交 |
|---|---|---|
| `.github/workflows/` | 核心 Python、Rust、跨平台原生构建、独立 UI/浏览器验收 | 是 |
| `python/` | setuptools 使用的 Python 包根 | 是 |
| `python/radarforge/` | 仿真模型、数据协议、DSP、运行和产品入口 | 是 |
| `python/radarforge/web/` | 本地工作台 HTML/CSS/JS；只交互与展示 | 是，随核心包分发 |
| `crates/` | Rust workspace 的 crate 集合 | 是 |
| `crates/radarforge-core/src/` | 纯 Rust 数值核、Rayon 并行与 Rust 单元测试 | 是 |
| `crates/radarforge-py/src/` | PyO3 薄绑定，只负责 NumPy 数组转换与 GIL 边界 | 是 |
| `docs/` | 操作、协议、算法、后端、架构、实施记录 | 是 |
| `docs/adr/` | 长期架构决策和原因 | 是 |
| `docs/learning/` | 项目拥有者个人学习材料；不属于产品发布门槛 | 保留已有材料 |
| `examples/` | 长期可运行科学实验及诊断图生成器 | 是 |
| `examples/configs/` | 可通过 CLI/浏览器复现的 TOML 场景 | 是 |
| `tests/theory/` | 公式、统计分布、相位、坐标、采样、模型退化 | 是 |
| `tests/integration/` | 来源、回放、插件、状态、配置与 HTTP API 的组合行为 | 是 |
| `tests/browser/` | 独立 CI 的完整浏览器工作流 | 是 |
| `artifacts/` | 生成图、动画、运行记录、报告和安装包 | 输出忽略，只跟踪占位文件 |
| `.venv/` | uv 创建的环境 | 否 |
| `target/` | Cargo 构建、测试、原生扩展产物 | 否 |
| `build/`、`dist/`、`python/*.egg-info/` | 构建工具生成的中间文件与包信息 | 否 |
| `__pycache__/`、`.pytest_cache/`、`.ruff_cache/` | Python/检查工具缓存 | 否 |
| `.git/` | Git 对象、索引和本地历史 | Git 自行管理 |

Python 版本与依赖由 `.python-version`、`pyproject.toml`、`uv.lock` 固定；Rust 由 `Cargo.toml`、`Cargo.lock` 固定。原生 Python 包是 uv workspace 成员，仅选择 `native` extra 时安装。Plotly.js 通过已安装 Plotly 包在本地提供，页面无需 CDN。

## Python 文件的实际边界

| 文件 | 职责 |
|---|---|
| `__init__.py` | 汇总公共导入，保持旧 API |
| `models.py` | 原有径向 PointTarget/Scene，轻量物理对象 |
| `waveforms.py` | 解析 LFM/FMCW、波形协议、离散插值与脉冲串 |
| `arrays.py` | 远场 ULA、阵元坐标和导向矢量 |
| `geometry.py` | 三维轨迹、刚体、阵列、逐路径几何与迟滞时间 |
| `power.py` | RCS 单位、雷达方程与功率预算 |
| `noise.py` | 热噪声、指定 SNR、同级真值 SNR、具名索引噪声 |
| `correlated_noise.py` | 平稳慢时间 FIR/空间相关高斯背景，绝对创新与采集种子状态 |
| `joint_covariance.py` | 三轴联合噪声变换树、选定单元/波束统计与短历史压缩，仅用于独立评估 |
| `receiver.py` | FIR/抽取、通道失配、ADC、空间/时间相关噪声 |
| `continuous_receiver.py` | 全 PRI 连续 FIR、捕获窗、有效性及实际/评估状态的独立恢复 |
| `propagation.py` | 原有径向传播、完整 PD/FMCW 接收窗口 |
| `radar.py` | 径向完整前端 acquire，以及旧 simulate 兼容组合 |
| `frontend_data.py` | 距离处理前的只读 IQ、采样/延迟/单位协议与发射计划 |
| `frontend_stages.py` | 波形、传播、噪声、混频、接收、距离处理内置节点与独立评估钩子 |
| `frontend.py` | 前端配置、契约检查、独占会话、生命周期和兼容结果装配 |
| `geometric_radar.py` | 三维/TDM 完整前端，输出同一距离像边界 |
| `mimo.py` | 发射事件门控、物理→虚拟通道、Tx 时间差补偿 |
| `backends.py` | 前端后端选择、路径分块准备、Rust/Rayon 调用、WGSL/CuPy 叠加与计时 |
| `cuda_backend.py` | CuPy/CUDA 设备选择、复数矩阵/FFT、精度对照和 CPU 回退报告 |
| `data.py` | RangeProfileBlock、通道描述、只读/冻结和物理元数据校验 |
| `results.py` | 原有仿真结果、线性分量、SNR 报告和基础 DSP 结果类型 |
| `processing.py` | 匹配滤波、距离 FFT、共用 Doppler FFT、基础 CA-CFAR |
| `doa.py` | Bartlett、波束成形和独立分量评估 |
| `directions.py` | 三维阵元坐标、二维 Bartlett/MVDR/MUSIC、半空间先验及配对方向分解 |
| `advanced.py` | 校准/MTI/走动补偿、CA/OS 统计检测、协方差与子空间测角 |
| `adaptive_detection.py` | 由实际多通道 RDM 及参考距离格估计背景，执行自适应能量检测与有限样本参考门限 |
| `candidates.py` | 原始检测掩码到父记录的聚合、排序、预算及可替换只读协议，不做测角或真值匹配 |
| `spatial.py` | 快拍/二阶矩协议、选区、独立协方差与测角节点、孔径与关联语义 |
| `spatial_history.py` | 有界跨 CPI 实际观测、每帧收集、只读历史选区、连续性与状态恢复 |
| `history_motion.py` | 显式运动轨迹对齐、复数距离插值、空间相位补偿及一致性自适应历史窗口 |
| `motion_prior.py` | 从点迹或 PlanarTracker 航迹拟合匀速 `LinearTrajectory`，维护多目标 `MotionPriorBank`，按检测距离/速度选择先验并保留残差、条件数和来源诊断 |
| `RadarProcessor.after_result` | 在 CPI 结果和跟踪器更新后通知因果插件；在线先验只能影响下一 CPI，不能回写当前结果 |
| `association.py` | 候选角与复数 Doppler 单元的联合空间拟合、门控和可替换关联节点 |
| `source_count.py` | 从观测二阶矩估计信号维数、MDL/AIC 评分和模型适用性诊断 |
| `spatial_noise.py` | 观测训练区、背景参考、广义子空间和局部参考不可用状态 |
| `stages.py` | 无状态节点的公共生命周期与可序列化实现身份 |
| `pipeline.py` | 处理配置、Stage/纯函数包装、独占状态、ProcessingResult |
| `io.py` | Source 协议、内存/有限仿真/分块仿真/标准回放、JSON+NPY 容器 |
| `runtime.py` | CPI、范围重演、暂停/单步/停止、状态恢复、产品保存和运行摘要 |
| `record_index.py` / `replay.py` | 标准记录的脉冲→文件偏移索引、按观测和处理身份隔离的状态缓存 |
| `association.py` / `spatial_components.py` | 候选与 Doppler 单元的空间拟合；单主导方向关联或显式多方向点迹输出 |
| `component_background.py` | 为一维/二维分量拟合提取当前 RDM 级的观测背景，校验训练范围与有效数量，独立于测角快拍参考 |
| `covariance_structure.py` | 按真实阵元几何寻找中心反射配对；在显式背景假设下做共轭中心对称投影 |
| `calibration.py` | 独立完整 CPI 的有限样本门限、分场景联合界、验证上界与处理身份绑定 |
| `checkpoint.py` / `recovery.py` | 显式状态编码、配置身份与崩溃恢复分支；校验复制已确认前缀，保留原记录 |
| `resources.py` | 来源与处理链工作集估算、传输容量选择及插件尺寸契约 |
| `result_index.py` | 固定大小的连续 CPI 路径索引，避免累计全量路径列表 |
| `tracking.py` | 可选平面 CV Kalman、全局最近邻关联、在线有限多假设关联、代价间隔歧义诊断、航迹生命周期，以及只用于整段回放的有限多假设身份解析 |
| `experiments.py` | 参数网格、独立随机试验、统计汇总与失败记录 |
| `evaluation.py` | 同观测成对试验、一对一门控、置信区间、经验门限及失败分母 |
| `validation.py` | 完整前端统计场景矩阵、相关噪声实验、盲选峰评分和同噪声去弱目标对照 |
| `config.py` | TOML/JSON 装配与输入检查，CLI/浏览器共用 |
| `cli.py` | validate/run/inspect/serve 命令 |
| `webapp.py` | 本地 HTTP、WebSocket、工作线程、产品查询和显示切片 |
| `workbench.py` | 磁盘实验发现、外部目录登记、历史状态与完整 CPI 索引 |
| `plotting.py` | 可选 Matplotlib 科学绘图，负责正确单位/标签 |
| `reference.py` | 原有导入路径兼容 |

当前 WGSL 与 Python 调度共同位于 `backends.py`，没有创建空的 GPU crate。性能测量脚本位于 `examples/11_backend_benchmark.py`；规模增加后再按实际职责拆分目录。

## 数据依赖方向

```mermaid
flowchart TB
  Config[配置 / 用户 Python] --> Sim[径向或三维完整前端]
  Sim --> Physics[波形 / 几何 / 功率 / 噪声 / 接收机]
  Sim --> Echo[backends.py]
  Echo --> Bind[PyO3 薄绑定]
  Bind --> Rust[Rust core / Rayon]
  Echo --> GPU[wgpu / WGSL]
  Processor --> Cuda[CuPy / CUDA 矩阵与 FFT]
  Physics --> Range[距离处理]
  Range --> Block[RangeProfileBlock]
  Disk[标准回放] --> Block
  Device[未来设备 Source] --> Block
  Block --> Run[CPI 与独占状态]
  Run --> Processor[RadarProcessor]
  Processor --> DSP[Doppler / 检测 / 测角]
  DSP --> Result[ProcessingResult]
  Result --> Tracker[可选跟踪]
  Result --> UI[CLI / 浏览器 / 绘图]
  Physics -. 独立真值附件 .-> Eval[评估 / experiments]
  Result --> Eval
```

处理器不生成场景、不读取文件、不绘图。正常检测与测角不接触真值。前端负责完整物理接收和距离处理，后端从相同复数距离像开始。显示刷新可合并，CPI 处理与保存按完整序列进行。

各节点不能把运行状态放进共享处理配置；状态由 `ProcessorSession` 和每次 `RadarRun` 持有。传输分块与 CPI 分开，原始输入检查点与处理后的诊断数据分开，保持后续替换算法的可复现性。

前端观测持久化由 `frontend_io.py` 负责；`frontend_data.FrontendCapture` 固定实际观测、参考及块前状态，`noise_covariance.py` 只负责快时间噪声统计变换。它们不实现检测或绘图。接口与范围见 [前端记录](frontend-recording.md)。
## 当前整体拓扑（2026-10-30）

下面的拓扑按数据流和职责画出当前实现。仿真与未来实测的共同边界是
`RangeProfileBlock`；设备适配器只需把已经完成脉压的复数 IQ 转换为该协议，后端算法不再区分数据来自仿真还是设备。

```mermaid
flowchart TB
    U[用户配置\nTOML / Python API / CLI / 本地工作台] --> V[validate\n能力、shape、单位、阶段检查]
    V --> SRC{Source 来源}

    subgraph PHY[物理与采集层]
        SC[Scene\n目标、运动、RCS、平台、阵列、TDM] --> WP[Waveform\nPD LFM / FMCW / 离散波形]
        WP --> PR[Propagation\n时延、传播相位、空间相位、距离衰减]
        PR --> NZ[Noise\n白噪声、SNR、相关/有色噪声]
        NZ --> MX[Mixing\nPD 直通 / FMCW Dechirp]
        MX --> RX[Receiver\nFIR、抽取、ADC、连续状态]
        RX --> RG[Range\n匹配滤波 / Range FFT]
        RG --> RP0[RangeProfileBlock\nM×P×R]
        PHYB[reference / Rust Rayon / wgpu hybrid] -.替换传播执行.-> PR
    end

    SRC -->|simulation| PHY
    SRC -->|recorded| RP
    SRC -->|measured adapter / NPY| RP
    RP[标准观测\n只读复数、距离轴、脉冲时间、通道和有效掩码] --> RP0

    RP0 --> RUN[RadarRun\nCPI 组装、暂停、恢复、状态、资源预算]
    RUN --> PROC[RadarProcessor\n命名步骤链与插件契约]

    subgraph DSP[统一后端处理层]
        CAL[校准 / 去均值 / MTI / 运动补偿] --> DOP[Doppler FFT\n或非均匀慢时间投影]
        DOP --> DET[CA / OS / Trimmed CFAR\n阈值、背景、有效区]
        DET --> CAN[候选聚合与点迹\nconnected / local maxima]
        CAN --> SEL[快拍选择\n单元、ROI、跨 CPI 历史]
        SEL --> COV[协方差 / 噪声参考\nM×M]
        COV --> K[源数估计\nMDL / AIC，可选]
        K --> ANG[Bartlett / MVDR / MUSIC\nRoot-MUSIC / ESPRIT / 二维谱]
        ANG --> ASSOC[角度-Doppler 关联\n残差与候选状态]
        ASSOC --> TRK[可选跟踪\nKalman / GNN / MHT]
        DOP --> CAL
        Cuda[矩阵后端选择\nauto: CUDA → NumPy\n显式: CUDA / reference / cpu] -.协方差、空间谱、FFT.-> DOP
        Cuda -.矩阵计算.-> COV
        Cuda -.矩阵计算.-> ANG
    end
    PROC --> CAL
    DET --> OUT[ProcessingResult\nRDM、阈值、检测、角度、轨迹、质量标记]
    TRK --> OUT

    subgraph EVAL[独立评估附件]
        SIG[signal / noise / received 分量]
        COVN[FastTimeCovariance / JointNoiseCovariance]
        TRUTH[仿真真值与理论误差]
    end
    NZ -.仅评估.-> SIG
    RX -.协方差传播.-> COVN
    SC -.真值附件.-> TRUTH
    EVAL -.不进入正常检测和测角.-> OUT

    OUT --> S[标准保存\nJSON 清单 + NPY 分块 + 结果索引]
    S --> REP[RecordedSource / 前端回放 / 随机定位]
    OUT --> UI[CLI inspect / 本地浏览器\nRDM、距离剖面、相位、角谱、检测列表]
    UI --> CMP[同一观测更换算法\n配置快照与差异比较]
```

## 关键数据形状

| 边界 | 形状 | 说明 |
|---|---:|---|
| 前端采样 IQ | `(M, P, N)` | 接收通道、脉冲/Chirp、快时间采样 |
| `RangeProfileBlock` | `(M, P, R)` | 已完成脉压或距离 FFT；仿真、回放、未来实测共用 |
| CPI RDM | `(M, D, R)` | 通道、Doppler 单元、距离单元；单通道兼容视图为 `(D, R)` |
| 空间快拍 | `(M, K)` | `M` 个阵元、`K` 个脉冲/历史列 |
| 协方差 | `(M, M)` | 仅描述选定阵元的二阶空间统计 |
| 二维角谱 | `(E, A)` | 俯仰网格 × 方位网格 |
| 检测与航迹 | 结构化记录 | 保留索引、距离、Doppler、门限、角度、关联状态和质量标记 |

`signal/noise/received`、理论噪声协方差和 Scene 真值位于独立评估通道，只用于 SNR、
误差和统计报告；正常检测、测角和回放只消费实际含噪观测。这条隔离是仿真能够替换为
实测数据的关键。

## 当前拓扑的完成边界

已贯通：PD/FMCW 完整仿真、运动/RCS/噪声、连续接收、统一距离像、标准保存回放、CPI
运行器、可替换前后端节点、CFAR、Doppler、ULA/二维阵列测角、源数估计、角度关联、
基础跟踪、TDM-MIMO、CLI 和本地工作台。Rust/PyO3/Rayon、wgpu 混合叠加核、长记录和
恢复也已有实现与本机证据。

仍待完成：真实设备文件与标定、真实杂波/现场统计、完整 GPU 传播及更广的前端/FFT 下沉、持续实时
吞吐和跨平台实际 CI、根项目授权与外部分发。因而这张图表示的是“核心链路已贯通的开发
候选”，不是设备验证完成或 v1.0 稳定发布声明。
