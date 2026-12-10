# RadarForge：Python + Rust 跨平台雷达仿真库开发教案

> **定位更新（2026-10-24）**：本文保留早期设计和项目拥有者的个人学习路线。当前产品目标是一套软件雷达系统：完整仿真与未来的 300 MHz 带宽、脉压后多通道逐脉冲复数 IQ 接入同一个处理后端。目前暂无真实文件，先完成统一接口、完整仿真和标准保存/回放验证，设备适配后续补充；教学与小测不属于产品功能或发布门槛。最新产品范围、数据通路和实施优先级见 [软件雷达愿景](docs/vision.md)，开发规则见 [development.md](docs/development.md)。下文的早期版本排序与课程要求作为历史记录保留。

> **文档定位**：项目总设计 + 分阶段课程 + 实施清单 + 验收规范，可直接作为 Git 仓库中的 `ROADMAP.md`，供本人或 Codex 逐章推进。  
> **编写日期**：2026-10-15  
> **工作名称**：`RadarForge`（暂定代号，发布前检查 GitHub/PyPI 名称冲突）  
> **最终愿景**：对标 RadarSimPy 的**系统建模思想、可用性、扩展性与数值可信度**，构建支持 PD/FMCW、多散射点、CPU/GPU 加速、跨平台 Python 调用的开源雷达信号级仿真库。  
> **执行原则**：每章先理解原理，再亲自实现，最后通过理论与自动化测试；**前一阶段未验收，不进入下一阶段**。

---

## 0. 先读这三条：项目边界和开发纪律

1. **先正确，再快速，最后丰富。** 纯 Python `float64/complex128` 是数值参考；Rust CPU 是生产级正确性与性能基线；GPU 是可选加速路径，绝不是正确性依据。
2. **先信号级，后场景级。** 第一版不做三维射线追踪、全波电磁仿真、复杂 GUI、真实射频硬件联合仿真。所谓“对标 RadarSimPy”，首先对标模块化思路，而非马上复制全部功能。
3. **同一场景、两种体制、统一结果协议。** PD/FMCW 共用目标几何、运动、散射和传播模型；分别实现波形及接收链。绝不维护两套互相独立的“物理世界”。

**项目的第一个产品目标**：给定两个匀速点目标，同一场景分别使用 PD（LFM 脉冲）和 FMCW（Chirp 序列）仿真，输出满足理论预期的相干 IQ、距离谱、距离-多普勒图；支持 NumPy 与 Rust CPU 两种引擎，二者数值一致。

**项目的第一个 GPU 目标**：在 Apple M1 Max 上使用 `wgpu → Metal` 加速同一个相干多点回波核，并与 CPU 高精度真值比较幅相误差及端到端耗时。

### 0.1 版本边界

| 版本 | 必须实现 | 暂不实现 | 毕业条件 |
|---|---|---|---|
| v0.0 / 教学基线 | Python 理论参考模型、PD/FMCW 两个最小例子、数学约定与测试 | Rust、GPU | 两套链路都能复原已知目标 |
| v0.1 / Rust 核心 | 纯 Rust 回波引擎 + PyO3 + NumPy；CPU 单线程与并行 | GPU、射线追踪 | Python/Rust 幅相一致、打包可安装 |
| v0.2 / 正式 PD/FMCW | 统一配置、收发窗口、复杂点目标、多目标、RDM/CFAR 基础 | 复杂 3D、MIMO | 同一个 `Scene` 驱动两种体制 |
| v0.3 / 跨平台 GPU | wgpu/WGSL、macOS Metal、Linux Vulkan、Windows DX12/Vulkan、CPU 回退 | 自研 CUDA/Metal 专用核 | GPU 通过精度门槛且在适当规模下确有加速 |
| v0.4 / 科研场景 | 多散射点、6DoF 运动、相位噪声、多通道/MIMO、干扰与杂波基础 | 全波电磁 | 相干性与多通道几何验证通过 |
| v1.0 / 稳定发布 | 文档、测试矩阵、性能报告、多平台 wheels、SDR IQ 数据接口 | 完整对标全部高级功能 | 新用户能从安装运行到复现实例 |
| v2.x / 长期探索 | 网格目标、可见性、射线追踪、极化/RCS、可选原生 CUDA/Metal | — | 按独立研究计划验证 |

> 版本号表示功能依赖关系，不表示必须按某个日程完成。任何性能加速都不能绕过数学验证。

---

## 1. 先建立正确的系统观：什么需要共享、什么不能共享

### 1.1 总体框图

```text
                         Python Public API
              Radar / Transmitter / Receiver / Scene
                                  │
                       配置验证与采样计划
                                  │
               ┌──────────────────┴───────────────────┐
               ▼                                      ▼
        发射波形/时钟模型                         目标/场景模型
    Pulsed LFM / FMCW / CW                      位置、速度、RCS
               └──────────────────┬───────────────────┘
                                  ▼
                      统一传播/散射物理内核
              时延、幅度、载频相位、运动、叠加
                                  │
                ┌─────────────────┴─────────────────┐
                ▼                                   ▼
          PD 接收链                           FMCW 接收链
    复基带IQ + 匹配滤波                  Dechirp/IF + Range FFT
                └─────────────────┬─────────────────┘
                                  ▼
                Doppler FFT / CFAR / Visualization
                                  │
                      标准 SimulationResult

计算后端（可替换）：
  NumPy Reference  →  Rust CPU/Rayon  →  Rust wgpu/WGSL GPU
                                              ├─ Metal (macOS)
                                              ├─ Vulkan (Linux/Windows)
                                              └─ DX12 (Windows)
```

**关键区别**：统一的是**传播物理和场景定义**，不必强制统一雷达的 ADC 采样机制。PD 可输出接收复基带采样，FMCW 可直接仿真 Dechirp 后的 IF/ADC 信号，避免生成根本不需要的超高采样率宽带数据。

### 1.2 你需要掌握的五个层次

1. **波形层**：波形幅相是时间的什么函数？绝对时间和 chirp 内局部时间如何处理？
2. **场景层**：目标的位置、速度、姿态和散射点如何随时间演化？
3. **传播层**：双程时延、传播损耗、相干相位如何确定？
4. **接收层**：雷达在什么时刻采样、用什么本振混频、输出什么数据？
5. **处理层**：匹配滤波、Dechirp、FFT、CFAR 怎么将 IQ 变成检测结果？

每一层必须能独立单测。禁止在 `simulate()` 里把这些逻辑写成一个不可拆的大函数。

---

## 2. 首先冻结数学与数据约定（这是全项目最重要的一章）

**本章必须形成 `docs/conventions.md`。以后所有 CPU/GPU 版本只能遵守它，不得各自定义相位方向。**

### 2.1 坐标、速度与单位

- 全部物理内部单位使用 SI：m、s、Hz、rad、W、m²。
- 世界坐标系：右手笛卡尔坐标 `(x, y, z)`；雷达位置、天线位置和目标散射点采用同一世界坐标的明确变换。
- 单站雷达：`R(t) = ||p_target(t) - p_radar(t)||`。
- 视线向量 `u = (p_target - p_radar) / R`，**径向速度** `v_r = dot(v_target - v_radar, u)`：`v_r > 0` 为远离雷达；`v_r < 0` 为靠近雷达。
- 对于单站雷达，一阶近似多普勒频率 `f_D = -2 v_r / lambda`，其中 `lambda = c / f_c`。**这是传播回波复基带的符号约定**。经过特定方向的 Dechirp，IF 上的频率符号可能反转；最终显示的 `radial_velocity_mps` 必须始终遵守“正值远离”。
- 角度对外 API 建议默认使用弧度；如果允许度数，必须显式后缀（例如 `azimuth_deg`）。
- 配置对象允许 dB 单位输入时使用显式 `_db`/`_dbm` 后缀；底层 Rust 使用线性物理量。

### 2.2 信号与相位约定

设发射 RF 解析信号为：

\[
 s_{\rm RF}(t)=u(t)\,\exp(j2\pi f_c t)
\]

其中 `u(t)` 表示整个脉冲/Chirp 序列的复包络，而不是一个只在局部时间存在的、不带时序的数组。

第一阶段采用单站、视线传播、远场、窄带包络模型：

\[
 y(t) = \sum_{k=1}^{K} a_k(t)\,u(t-\tau_k(t))\,
 \exp\big(-j2\pi f_c\tau_k(t)\big)+n(t),
 \qquad \tau_k(t)\approx\frac{2R_k(t)}{c}.
\]

**非常重要**：如果让 `tau(t)` 随运动变化，那么 `exp(-j2π f_c tau(t))` 已包含主要的运动多普勒相位，**不能再无条件乘一个独立的多普勒指数，否则会重复计算**。若采用 `stop-and-hop`、窄带多普勒频移近似，应明确记录具体假设，并与上述完整时变时延模型比较。

第一版把 `a_k(t)` 视为归一化的复幅度（允许设定散射相位），目的是先验证相位和时延；之后再加入功率与噪声的绝对标定。

工程级单站雷达方程应满足：

\[
 P_r=\frac{P_t G_t G_r \lambda^2\sigma}{(4\pi)^3R^4L}.
\]

因此若接收增益和阻抗约定固定，**信号幅度随 `sqrt(sigma)/R²` 缩放，接收功率随 `sigma/R⁴` 缩放**。不允许把功率的 `1/R⁴` 错误地直接施加给 IQ 幅度。

### 2.3 FMCW 的 Dechirp 符号必须明确

假设某个上扫 Chirp 的复基带为：

\[
 u(t)=\exp(j\pi S t^2),\quad S=B/T.
\]

采用本振乘以**接收信号共轭**的约定：

\[
 z_{\rm IF}(t)=u(t)\,y^*(t).
\]

在缓慢运动、无距离门偏移的近似下，单目标差拍频率可写为：

\[
 f_b\approx S\frac{2R}{c}+\frac{2v_r}{\lambda}
\]

这是**本文所选 Dechirp 方向下**的符号表达。若改成 `rx * conj(tx)`，频率符号随之改变。对于高精度目标、Chirp 内显著运动、上下扫频或更复杂的本振参考，应直接从时变时延波形推导，并验证距离-速度耦合项，而不是始终使用这个一阶公式。

必须专门测试：静止目标、远离目标、靠近目标、上扫 Chirp、下扫 Chirp、`tx*conj(rx)` 与 `rx*conj(tx)`。

### 2.4 时间轴与数据形状

建议首版统一使用以下数据布局：

```text
adc_iq: complex128 或 complex64
shape = (n_rx_channels, n_sweeps, n_fast_samples)
轴名：rx_channel / sweep / fast_time
```

- `n_sweeps` 对 PD 是发射脉冲序号，对 FMCW 是 Chirp 序号；后续 MIMO 需要额外的 Tx 调度元数据。
- 每个 sweep 有实际的 `start_time_s`，采样时刻不得只靠“整数序号 × 统一 PRI”猜测。
- 必须记录 `fs_adc_hz`、`fc_hz`、`t_fast_s`、`sweep_start_times_s`、`rx_reference_delay_s`、`backend`、`precision`、`noise_seed` 和信号处理阶段。
- 输出区分 `rx_baseband`、`dechirped_if`、`range_compressed`、`rdm`；**不能把不同处理阶段都叫 raw IQ**。
- 约定数组为 C-contiguous 时，最后一维快时间连续；Rust/WGSL 按此布局读取。
- 单纯 `complex64` 与 `complex128` 可作为公共 API 数据类型，但 GPU 内部按实部/虚部两路 `f32` 或 `vec2<f32>` 实现。

### 2.5 必须记录的模型近似

首版默认：理想单站、点散射体、视线传播、远场、有限速但近似双程时延、理想时钟、理想天线方向图、无杂波/多径、受控白噪声。

依次扩展：精确收发时序 → Chirp 内运动 → 射频本振/接收窗口 → 多通道 → 多径/非理想。

每引入一个近似，文档要写明：**适用条件、忽略的项、可能产生的误差以及反例测试**。

**第 2 章验收**：不用写仿真代码，也能独立解释：为什么 `v_r>0` 的回波多普勒为负、为什么 Dechirp 后可能为正、为什么目标运动相位不能重复乘两次。

---

## 3. 技术栈与仓库组织

### 3.1 技术选型

| 层次 | 首选 | 作用 / 选用原则 |
|---|---|---|
| Python 公共 API | Python 3.11+ | 场景、配置、验证、脚本与 Notebook |
| 参考模型和 DSP | NumPy + SciPy | 高精度参考、匹配滤波、FFT、窗函数、检测 |
| Rust 核心 | 稳定版 Rust，Cargo workspace | 独立运行且可测的物理计算内核 |
| 结构/向量计算 | nalgebra（可选） | 三维几何与旋转；禁止把大型 ndarray 转换成本身不必要的对象树 |
| CPU 并行 | Rayon | 在性能测试确认瓶颈后，分块并行 |
| Python 绑定 | PyO3 + `numpy` crate（rust-numpy） | 参数输入和 NumPy 数组互操作 |
| Python/Rust 构建 | maturin | 本地开发、wheel 发布 |
| GPU | wgpu + WGSL | 单套内核运行 Metal/Vulkan/DX12；`f32` 精度策略须验证 |
| CPU/GPU 基准 | Criterion、pytest-benchmark 或自定义稳定计时 | 每项结果记录硬件、数据规模、预热状态 |
| 自动化 | GitHub Actions（或同类 CI） | macOS、Linux、Windows 测试与打包 |
| 文档 | Markdown + MkDocs | API、理论、教学案例、变更日志 |

版本依赖以开始实施时相互兼容的稳定版为准，写入 lockfile/版本范围；**PyO3、rust-numpy、wgpu 的新版本可能存在破坏性 API 变化，不要从过时教程逐行照抄**。

### 3.2 初期仓库（刻意保持最小）

```text
radarforge/
├── pyproject.toml
├── Cargo.toml                 # Rust workspace
├── README.md
├── ROADMAP.md                 # 本文档
├── LICENSE
├── python/radarforge/
│   ├── __init__.py
│   ├── models.py              # Python 数据模型
│   ├── reference.py           # 高精度参考实现
│   ├── processing.py          # PD/FMCW 处理
│   └── plotting.py
├── crates/
│   ├── radarforge-core/       # 纯 Rust，绝不依赖 PyO3
│   │   └── src/
│   └── radarforge-py/         # PyO3 薄绑定，依赖 core
│       └── src/
├── tests/
│   ├── theory/                # 对照解析结果
│   ├── integration/           # 跨模块测试
│   └── regression/            # 版本回归
├── benchmarks/
├── examples/
└── docs/
    ├── conventions.md
    ├── physical_models.md
    └── architecture.md
```

GPU 稳定以后，再增加 `crates/radarforge-gpu/` 和 `shaders/`。**不要在仓库建立时一次性生成几十个空文件夹**。

推荐原则：`radarforge-core` 的公开 Rust API 与 Python 无关；`radarforge-py` 只负责翻译数据和错误；Python 公共模块负责用户体验。

### 3.3 用户 API 目标示意（不是现成代码）

```python
import radarforge as rf

scene = rf.Scene([
    rf.PointTarget(range_m=300, radial_velocity_mps=3, rcs_m2=10),
    rf.PointTarget(range_m=600, radial_velocity_mps=-2, rcs_m2=5),
])

pd = rf.Radar.pulsed_lfm(fc_hz=10e9, bandwidth_hz=20e6, ...)
fmcw = rf.Radar.fmcw(fc_hz=10e9, bandwidth_hz=20e6, ...)

pd_result = pd.simulate(scene, backend="cpu", precision="accurate")
fmcw_result = fmcw.simulate(scene, backend="auto", precision="balanced")

pd_result.rdm().plot()
fmcw_result.rdm().plot()
```

对外 API 应允许手动取得各阶段的数据，例如 `result.adc_iq`、`result.sweep_times` 和 `result.processing(...)`，而不只是自动作图。API 应尽量避免位置参数过多、dB/线性单位混用。

---

## 4. 阶段 A：环境、课程工具链与可重复性（暂不做雷达引擎）

### 目标

可以在 Mac Apple Silicon 本机运行 Python/Rust 项目；提交到 Git 后，另一台 Linux 或 Windows 机器能复现相同测试。先解决工程基础，而不是一开始写 GPU。

### 学习内容

- Python 打包：`pyproject.toml`、虚拟环境、editable install。
- Rust：Cargo、crate、workspace、`Result`/错误传播、slice 与借用、`#[cfg(test)]`。
- Git：功能分支、最小提交、代码格式化、CI。
- pytest：`parametrize`、数值误差断言、随机种子、黄金数据。

### 动手任务

- [ ] 创建 Git 仓库，选定许可协议（若要开源，需要自行作出许可选择）。
- [ ] Mac 执行 `python3 --version`、`rustc --version`、`cargo --version`、`uname -m`；确认是原生 `arm64` 环境而非意外 Rosetta 运行。
- [ ] 建立 Python 环境，安装 `numpy scipy matplotlib pytest maturin` 等开发依赖。
- [ ] 在工作区新建 **纯 Rust** `radarforge-core`，实现一个非常简单的纯函数并为其编写 Rust 单元测试。
- [ ] 配置 `ruff`、`pytest`、`cargo fmt`、`cargo clippy`、`cargo test`。
- [ ] 固定一个随机种子、一份最小仿真配置和所有运行环境信息。
- [ ] 创建 Mac/Linux/Windows CI 基础矩阵；无需第一天就跑 GPU CI。

**验收**：`pytest`、`cargo test`、格式检查全部通过；仓库 README 给出的安装/测试命令可重复执行；能解释 Python 包与 Rust crate 的区别。

**本阶段不要做**：PyO3 大规模绑定、实际雷达模型、GPU Compute Shader。

---

## 5. 阶段 B：纯 Python 建立波形与传播的真值模型

**此阶段非常关键：后续 Rust/GPU 必须与这一套高精度参考对齐。**

### B1. 波形：先画对再算对

依次实现：

- [ ] 单个复基带 LFM：输入 `bandwidth_hz`、`duration_s`、`fs_hz`，输出连续时间评价函数与离散样本。
- [ ] LFM 脉冲序列：输入脉宽、PRI/PRF、脉冲数；验证关断区确实为零。
- [ ] FMCW Chirp 序列：输入带宽、扫频时长、Chirp 周期、Chirp 数；区分扫频激活期与空闲期。
- [ ] 统一的 `Waveform` 最小接口：`evaluate(t_seconds)`；后续可以增加已采样波形输入。
- [ ] 明确每个 Chirp 的相位策略（连续相位 / 受控复位），默认采取文档中固定的一种，不可不加说明就改变。

**学习要点**：瞬时频率与复相位的关系；`f(t) = (1/2π) dφ(t)/dt`；局部时间和全局时间不能混淆。

**理论测试**：波形模长、脉冲占空比、LFM 频率斜率、Chirp 起止频率、相邻 Chirp 的绝对相位行为。不要只看频谱图。

### B2. 最简单的单目标回波

- [ ] 静止目标：`R=R_0`，时延 `tau=2R/c`。
- [ ] 直接对**解析波形函数**求 `u(t-tau)`，先避开“目标时延不是整数采样点”的插值难题。
- [ ] 增加复载频传播相位 `exp(-j 2π fc tau)`。
- [ ] 加入线性运动 `R(t)=R_0+v_r t`，使相位随时间连续演化。
- [ ] 加入任意 K 个点目标，按复数叠加；每点支持独立的散射复幅度与初始相位。
- [ ] 先采用归一化幅度；添加真实 RCS/接收功率后移到阶段 F。

**必须做的反例**：

- 目标移动一个波长/若干分之一波长时相位变化是否正确？
- 目标距离恰好处于两个采样点之间，时延是否仍然连续？
- 两个完全同距的散射点若相位差 π，是否发生相消？
- 目标靠近/远离时，多普勒符号是否符合第 2 章约定？

### B3. 引入统一的 `Scene`

- [ ] `PointTarget(position, velocity, complex_scattering)`，第一阶段可提供 `range`/`radial_velocity` 便捷构造器。
- [ ] 场景负责提供**任意绝对时刻**的目标状态，不允许引擎在“第几个 Chirp”处偷偷重置目标运动。
- [ ] 支持静态雷达位置和静态点目标；移动平台、刚体模型后续添加。

**阶段 B 验收**：至少三组独立测试场景的信号与解析表达式一致；两点相消/相长正确；更改采样率不改变解析目标的真实距离与速度。

---

## 6. 阶段 C：纯 Python 完成 PD 和 FMCW 两套基础接收链

### C1. 脉冲多普勒 PD

- [ ] 定义接收时间窗：PRI、采样起点、采样数与发射脉冲 blanking/收发隔离的理想化条件。
- [ ] 生成 `n_pulses × n_fast_samples` 复基带回波。
- [ ] 实现匹配滤波（时域卷积先验算，再用 FFT 卷积）。
- [ ] 验证匹配滤波时延峰、压缩主瓣宽度与旁瓣（分别测试矩形窗和加窗）。
- [ ] 沿慢时间 FFT，建立多普勒和速度轴，明确 `fftshift` 及正负号映射。
- [ ] 为检测结果加入距离/速度单位，而不是裸 FFT 下标。

**理论检查**：`ΔR≈c/(2B)`；速度分辨能力与 CPI 有关；多普勒无模糊范围与 PRF 有关。早期须区分“理想数字波形的结果”和“实际单站脉冲收发盲区”。

### C2. FMCW

- [ ] 实现上扫 Chirp 的 Dechirp：明确定义 `tx × conj(rx)`。
- [ ] 生成各 Chirp 的 `IF` 数据（快时间差拍）；不能直接套用 PD 的匹配滤波。
- [ ] 先验证单个静止目标的拍频及距离反演。
- [ ] 再加入运动目标，检查 Chirp 内距离变化与 Chirp 间相位变化。
- [ ] 实现快时间 Range FFT、慢时间 Doppler FFT、FFT 轴与速度映射。
- [ ] 显式区分 Chirp 激活时长 `T_on` 与 Chirp 重复周期 `T_c`；最大距离与 ADC IF 采样率关系必须写入测试。
- [ ] 再考虑三角波上/下扫、距离-速度耦合修正；首版不强制完成。

**理论检查**：`S=B/T_on`、静止点目标 `f_b≈S·2R/c`、`ΔR≈c/(2B)`（使用有效带宽与窗函数时注意区别理想指标和实测主瓣）。速度分辨率取决于有效 CPI；速度模糊范围取决于 Chirp 重复周期和采样方案。

### C3. 双体制集成验证

采用同一 `Scene`：两个不同距离、不同径向速度的目标（例如 `300 m, +3 m/s` 和 `600 m, -2 m/s`），分别选择**满足各自无模糊条件**的 PD/FMCW 参数。

- [ ] 两种 RDM 都能区分两个目标。
- [ ] 距离和速度峰误差不超过对应 FFT 的 **半个 bin**，或对峰值插值误差另行定义验收条件。
- [ ] 输出保留原始 IQ/IF、快慢时间坐标及物理参数。
- [ ] 给每幅图加标题、单位、动态范围与参数摘要。

**阶段 C 验收**：完成 `examples/01_pd_two_targets.py` 和 `examples/02_fmcw_two_targets.py`，另有自动化测试而非只有图片。

> 到这里，你已经完成了一个真正可用的 Python 雷达信号级小型仿真器。下一步才是把**已经验证的数学**搬到 Rust。

---

## 7. 阶段 D：纯 Rust CPU 内核，不要先碰 PyO3

### 目标

创建一个**不依赖 Python 的 Rust crate**，能接受相同物理输入，输出与 Python 参考模型一致的回波数组。

### D1. Rust 数据类型

学习并实现：

- [ ] `TargetState`：位置、速度、复散射幅度。
- [ ] `RadarState`：雷达位置、载频、接收时间轴。
- [ ] `SimulationConfig`：显式参数验证，失败返回 `Result<_, SimulationError>`。
- [ ] `Complex<f64>` 或等价结构；确认实部/虚部、内存布局和运算的正确性。
- [ ] 最简单的 `simulate_echo(...)`，先单目标、后多目标，使用**单线程**。
- [ ] 不采用 `unsafe` 作为第一版优化手段；不用自己发明复杂数组类。

### D2. 数值对照

将 Python 测试数据保存为可版本化的小型测试数据集，包含：

- 静止单点：精确时间延迟与复相位。
- 运动单点：逐采样相位与多普勒。
- 同距相消双点：复数求和。
- 多点不同距离：幅相及多普勒同时正确。

使用明确的 `rtol/atol`、相位差和归一化误差指标。示例初始目标（根据算法实际误差再固化）：`f64` 核与 Python 解析参考的归一化复数误差约 `1e-10` 量级；如果算法使用不同近似，则先统一模型，不可仅放宽阈值。

### D3. Rust 单元测试和基准

- [ ] `cargo test` 完全脱离 Python 环境可运行。
- [ ] 同规模对比 NumPy 向量化版本与 Rust 单线程版本。
- [ ] 测量耗时和峰值内存，记录 CPU 型号、线程数、数据 dtype。

**阶段 D 验收**：任意支持的单站点目标场景不依赖 Python 即可复现；Rust 输出不只是“峰位置大致一样”，而是复数相位与参考一致。

---

## 8. 阶段 E：PyO3 + maturin，让 Rust 成为 Python 的计算后端

### 目标

用户 `import radarforge`，统一调用一个 Python 接口；内部选择 NumPy 参考实现或 Rust CPU 实现。

### 学习主题

- PyO3 的模块/函数导出、错误类型与所有权边界。
- `numpy`（rust-numpy）读写数组、连续内存、dtype、shape、借用与生命周期。
- maturin 混合项目的打包结构、editable install、构建 release wheel。
- Rust CPU 密集计算与 Python 解释器分离（当前 PyO3 提供 `Python::detach`）；保持内存安全。

### 任务

- [ ] 首先用一个简单数组平方/复数缩放函数测试 Python ↔ Rust 往返。
- [ ] 实现配置输入的检查：NaN、负采样率、超大维度、非法目标参数。
- [ ] `simulate_echo_numpy()` 与 `simulate_echo_rust()` 输出完全一致的形状、dtype、元数据。
- [ ] 单次调用处理一个数据块，禁止每个采样点都跨语言调用。
- [ ] 明确哪些数组可以只读借用、哪些由 Rust 分配、哪些需要拷贝；**不能把“共享底层内存”与“所有场景零拷贝”画等号**。
- [ ] 用 Python `pytest` 重跑阶段 C 的全部例子，对 Rust 后端建立集成回归。

### 安装/构建流程（以实际工作区配置为准）

```bash
python -m pip install maturin numpy scipy pytest
# 完成 PyO3 crate / pyproject.toml 配置后：
maturin develop --release
python -m pytest -q
cargo test --workspace
```

**阶段 E 验收**：一个 `Radar.simulate(..., backend="cpu")` 能通过 Python 调用 Rust 并得到正确数据；Rust crate 自己仍可独立运行；Mac ARM64 + Linux 至少完成安装测试。

---

## 9. 阶段 F：给物理模型加入工程真实性

先做基础链路预算，再做复杂系统，不要反过来。

### F1. 电磁传播与幅度

- [ ] RCS 的线性值与 dBsm 换算；散射相位与 RCS 幅度分开。
- [ ] 单站雷达方程：发射功率、收发增益、波长、RCS、距离、系统损耗。
- [ ] 天线方向图先从“常数增益”开始，随后支持 `gain(azimuth, elevation)`。
- [ ] 记录所采用的 IQ 幅值/功率归一化和接收阻抗约定，杜绝“幅度看起来正确但功率差几十 dB”。

### F2. 接收机与噪声

- [ ] 明确 RF/IF/ADC 的抽象层级及噪声应该在哪里加入。
- [ ] 独立复高斯白噪声参考模型，固定随机种子。
- [ ] 噪声功率与 `kTB`、噪声系数、采样率/等效噪声带宽的关系。
- [ ] 检查单目标理论输入 SNR、匹配滤波处理增益和实测输出 SNR 的一致性。
- [ ] 相位噪声、泄漏、量化/ADC 饱和等以后逐项加入，不能第一天混在一起。

### F3. 运动和时序的精度升级

- [ ] 目标加速度、径向速度在一个 Chirp 内变化。
- [ ] 偏离整数采样时延的验证：解析求值优先；用户自定义离散波形则采用带限分数延时方法。
- [ ] 可配置本振参考与收发窗口；FMCW 允许直接生成 IF，不强制生成 RF 全带宽数组。
- [ ] 对“采样前混频”与“数字采样后混频”建立明确接口，不能默默混用。

**阶段 F 验收**：两倍距离下电压幅度按模型下降约 4 倍、功率下降约 16 倍（其他参数不变）；噪声/SNR 验证通过；长 CPI 相位连续且无伪多普勒。

---

## 10. 阶段 G：CPU 性能工程——Rust + Rayon

### 不要先优化错误的热点

在 Mac 的 M1 Max 与 Linux 主机上分别测量：

1. 场景/参数准备；
2. 目标轨迹更新；
3. 回波生成；
4. Rust → Python 数据转换；
5. 脉压与 FFT；
6. 整体 `simulate()` 时间。

### 优化顺序

- [ ] 单线程 Rust CPU 建立基线。
- [ ] 优化内存分配：预分配输出数组，消除每个采样点的临时 `Vec`。
- [ ] 优化数据布局：目标参数 SoA/AoS 对比，按连续快时间块读写。
- [ ] Rayon 并行**互不重叠**的输出数据块，例如接收通道/Chirp/时间片；保证每个线程拥有独立输出切片，避免共享可变数组的数据竞争。
- [ ] 目标求和顺序、浮点加法非结合性需明确；并行不同线程可能产生细微尾数差异。
- [ ] 与 NumPy、Rust 单线程相比，分别比较整链路加速与内核加速，不只报告最有利的数字。
- [ ] 处理超大输入：按块生成、必要时在处理前直接进行降维或累积，避免一次性保存 `K × channels × chirps × samples` 这样的大型临时数组。

### Benchmark 固定场景

| 场景 | 目标数 K | sweep 数 | 快时间点数 | 测试重点 |
|---|---:|---:|---:|---|
| S1 | 1 | 128 | 1024 | 单次调用/开销 |
| S2 | 100 | 128 | 2048 | 正常点目标仿真 |
| S3 | 1000 | 128 | 4096 | 多点/并行收益 |
| S4 | 10000 | 256 | 4096 | 内存/分块/吞吐（按设备资源决定） |

结果必须包括预热、线程数、峰值内存、总耗时、中位数和重复测量波动；不能只挑一次最快运行。

**阶段 G 验收**：最优 CPU 实现有可信的性能报告，且单/多线程均满足数值验证。允许小问题规模上并行比串行慢，禁止人为宣称所有规模都加速。

---

## 11. 阶段 H：学习跨平台 GPU 的最小必备知识（先不写雷达）

### 先弄明白这几个概念

- GPU 中的 `adapter`、`device`、`queue`、`buffer`、`bind group`、`compute pipeline`、`workgroup` 与 `dispatch`。
- WGSL Compute Shader 的入口点、线程索引和并行任务划分。
- GPU buffer 的上传、异步提交、同步以及读回；GPU 计时不等同于 Python `time()` 计时。
- `wgpu` 后端：Apple Silicon → Metal；Linux 常见 Vulkan；Windows DX12/Vulkan。具体可用性取决于 GPU、驱动与运行环境，**不得把“编译支持”当成“任何设备都能用”**。
- 数据在 GPU 内尽量完成多步计算，频繁 CPU↔GPU 同步可能抵消加速。

### H1. 从最小 Compute Shader 开始

- [ ] 用 Rust + wgpu 枚举 GPU，显示设备、后端、可用内存限制、工作组限制。
- [ ] 实现 `vector_add`：两个 `f32` 数组在 GPU 相加并读回。
- [ ] 实现元素级复数乘法：`vec2<f32>` 储存 `(real, imag)`。
- [ ] 实现多目标复数相加的一个最小 reduction 示例。
- [ ] 比较 1e3、1e5、1e7 元素时 CPU、GPU 的计算耗时和端到端耗时。
- [ ] Mac Metal 路径运行成功；再在 Linux Vulkan 环境下测试；Windows 最后加入。

**阶段 H 验收**：完全不涉及雷达物理的 GPU 数值小练习正确运行；知道 GPU 为什么有时比 CPU 慢；可解释显存/统一内存和缓冲区生命周期。

---

## 12. 阶段 I：Rust + wgpu 实现相干回波 GPU 内核

### I1. 先选正确的并行划分

首版采用简单方案：**每个 GPU invocation 负责一个输出采样点，遍历 K 个散射点并求和**。输出点之间彼此独立，因此不需要对同一个输出地址做浮点 atomic 写入。

随后优化：

- [ ] 按快时间连续位置映射 invocation，保证较好的内存访问局部性。
- [ ] 对目标数量较大的情况按 target tile 分组；必要时进行局部和与二次归约。
- [ ] 比较 `vec2<f32>` 复数表示、三角函数计算量、复指数查表/递推的数值与性能权衡。
- [ ] 把配置预处理与输出缓冲管理保留在 Rust CPU；GPU 只做明确的批量数值运算。

### I2. 精度是硬性关卡：不能直接把 `R=100 km` 转 `f32` 再算相位

WGSL 常规浮点仅包括 `f32` 和可选的 `f16`，没有通用的 `f64`。而相干雷达的传播相位包含极大的绝对值：

\[
 \phi(R)=-\frac{4\pi R}{\lambda}.
\]

例：`fc=10 GHz` 时波长约 `3 cm`；100 km 距离对应数千万 rad 的相位，直接用 `f32` 计算绝对相位会损害毫米位移的相位分辨。

**建议研究并实际验证以下策略**：

1. CPU `f64` 计算每个块的参考距离 `R_ref` 和相位模 `2π` 后交给 GPU。
2. GPU 只处理**小范围偏差** `ΔR=R-R_ref` 与对应差分相位；要注意 `ΔR` 必须先用高精度计算，不能对两个已经舍入的 `f32` 大数作减法。
3. 对每目标/每 Chirp 做局部相位中心化，保持跨 Chirp 相位连续。
4. 对需要的场景比较逐样本计算、相位递推、分段相位展开/拆分等技术。
5. 对于最终不满足精度要求的复杂场景，允许**自动或显式退回 `cpu/accurate`**，不能牺牲结果真实性。

**专项验证：远距离微动相位测试**

- 基线距离 `R_0 = 100000 m`，载频 `fc = 10 GHz`。
- 让散射点产生 `ΔR = 1 mm` 位移；双程相位增量绝对值应约为 `4πΔR/λ ≈ 0.419 rad`。
- 重复移动位移为 `0.1 mm`、`1 mm`、`10 mm` 的测试。
- 比较 CPU `f64` 与 GPU 相邻采样点的**相位差**，不只比较 FFT 峰值。
- 初始建议门槛：这些规定场景的 GPU 相位差误差尽量低于 `0.01 rad`；若硬件或算法无法达到，需记录失败原因并缩小支持范围或调整方案。这不是任意场景通用精度保证。

### I3. wgpu 数据与错误语义

- [ ] `backend="auto"`：设备可用且数据规模适合时使用 GPU，否则明确记录 CPU 选择原因。
- [ ] `backend="cpu"`：始终 CPU。
- [ ] `backend="wgpu"`：明确请求 GPU；若设备不可用或精度要求无法满足，应给出**可诊断错误**，不要悄悄假装 GPU 成功。
- [ ] `precision="accurate"`：CPU `f64/complex128` 保证较高精度。
- [ ] `precision="balanced"`：使用有精度验证的 GPU/CPU 混合路径；具体容差由测试规定。
- [ ] 性能报告区分：编译/初始化、缓冲区上传、GPU 核计算、下载、端到端总耗时。

### I4. 为什么不从 GPU FFT 开始

第一版 CPU 直接复用 SciPy 的 FFT；GPU 先加速**回波生成**。待证明确实存在“计算和结果都停留 GPU”且数据规模足够大的需求，再调研成熟 GPU FFT 实现。不要为了“全 Rust”去重写成熟的 FFT 库。

**阶段 I 验收**：M1 Max 通过多散射点相位精度测试；Linux/Vulkan 上至少通过一组相同计算单测；S2/S3/S4 场景中明确报告 GPU 何时快、何时慢；PyO3 接口不泄漏底层 GPU 生命周期。

---

## 13. 阶段 J：从“点目标雷达”升级到“科研场景雷达”

这一阶段最贴近舰船、角反射器、微动与电子对抗研究。**仍然先扩展物理目标模型，而不是马上做射线追踪**。

### J1. 多散射点与运动

- [ ] `Scatterer`：局部坐标、复反射系数、可选频率依赖。
- [ ] `RigidBody`：中心位置 + 姿态旋转，内部固定散射点的局部坐标。
- [ ] `Motion`：平动、匀速、加速度、横摇、纵摇、偏航；姿态最好采用清晰的旋转顺序或四元数约定。
- [ ] 绝对时刻将局部散射点坐标变换到世界坐标，计算每点距离和相位。
- [ ] 支持多个刚体独立运动，也支持多个散射点固定在同一刚体上。

**物理验证**：

- 刚体不动时，散射点间几何距离始终保持常数。
- 刚体转动时，散射点世界坐标变化正确，视线距离微动与预测一致。
- 微动回波中不会因为逐帧重建目标坐标而发生无物理意义的相位跳变。
- 使用相同散射点几何，PD 和 FMCW 测得的运动相位差关系与各自采样模型一致。

### J2. 多通道 / MIMO

- [ ] Tx、Rx 天线空间位置与阵列坐标系。
- [ ] 单站同址阵列与收发分置时延的区别：一般 Tx-Rx 路径 `tau=(R_tx+R_rx)/c`，不能继续对所有通道硬写 `2R/c`。
- [ ] 阵列相位梯度、DOA 基础处理。
- [ ] TDM-MIMO 的 Tx 发射调度与慢时间多普勒-角度耦合。
- [ ] 数据元数据扩展为“物理 Rx 通道 + 发射调度”，而不是未经定义就把所有维度压平成一个“通道”。

### J3. 噪声与干扰

按从简单到复杂的顺序：热噪声 → 本振相位噪声 → 自泄漏 → 目标起伏（例如 Swerling 模型） → 简单杂波 → 已定义的干扰源。

每加一种非理想因素都必须做到：`关闭时` 严格回到对应理想模型；`开启时` 与理论或独立数值参考吻合；并且随机种子可复现。

**阶段 J 验收**：一组具有 6DoF 运动的 6～20 散射点刚体，两种雷达都可生成相位连续的 IQ/IF 和可解释的微多普勒结果；不要求生成真实船舶形状的物理 RCS。

---

## 14. 阶段 K：将来的 RadarSimPy 高级能力，不要误排到 v0.1

以下方向建议分别立项，依赖不同专业知识，不应同时开发：

### K1. 三维场景与可见性

- Mesh 读取与坐标变换。
- 射线求交、BVH 加速结构、遮挡判断。
- 镜面反射、多径路径跟踪。
- 物理光学与散射/RCS 简化模型。
- 极化与散射矩阵；相位一致性验证。

“射线交到三角面”不等于“得到可信的电磁散射”。复杂 RCS 需要电磁建模依据和标准算例验证。

### K2. 额外计算后端

仅在性能分析证明 wgpu 明显受限时考虑：

- `MetalBackend`：Apple GPU 原生专用优化。
- `CudaBackend`：NVIDIA GPU 专用优化和计算库。

两者必须遵守同样的 `SimulationBackend` 协议与相同真值测试，且不应影响 CPU/wgpu 基础功能。

### K3. SDR / 实测数据接入

- 提供 `IQDataset`：`complex64/128`、采样率、中心频率、采集起点、Chirp/PRI/触发元数据。
- 区分“外部采集 IQ”和“仿真原始复基带/差拍 IF”；二者不可因为都叫 IQ 就直接混入同一算法。
- 为 FMCW 硬件保留 Dechirp 前后、同步和扫频标定信息。
- 对 AD9361 类 SDR 增加采样率、带宽、增益、频率同步与射频前端的显式限制。

---

## 15. 完整的测试体系：每加功能都必须通过

### 15.1 正确性测试金字塔

```text
  Level 4: 跨硬件、跨后端性能与长期回归
  Level 3: PD/FMCW 全链路 RDM、检测与多目标场景
  Level 2: Python/Rust/GPU 相同模型逐采样幅相对照
  Level 1: 数学函数、时延、几何、单位、噪声基础单测
```

| 测试编号 | 场景 | 观察量 | 应满足 |
|---|---|---|---|
| T01 | 静止点目标 | 时间延迟 | `2R/c`、可处理分数时延 |
| T02 | 匀速点目标 | 复基带多普勒 | 符合规定符号与理论频率 |
| T03 | 同距相反相位两点 | 输出 IQ | 复数相消而非功率相加 |
| T04 | 载频变化，R 不变 | 相位变化 | 符合 `-2πfc tau` |
| T05 | 目标从 R 到 2R | IQ 幅度与功率 | 幅度约 1/4；功率约 1/16 |
| T06 | LFM 脉冲压缩 | 峰位置、主瓣 | 理论距离、预期压缩宽度 |
| T07 | FMCW 上/下 Chirp | Beat 频率 | 与 Dechirp 约定及符号一致 |
| T08 | 两个相反速度目标 | RDM | 符号正确，峰在可分辨的 bin |
| T09 | 远距离微位移 | 相邻时刻相位差 | `4πΔR/λ`；GPU 严格对照 CPU |
| T10 | 更改数据块大小 | 全部 IQ | 结果一致（在约定浮点容差内） |
| T11 | 相同随机种子 | 带噪数据 | 可重复；更改种子结果统计一致 |
| T12 | 改变工作后端 | 复数 IQ 与谱峰 | CPU/GPU 精度门槛全部满足 |
| T13 | 阵列多通道 | 空间相位差 | 与天线基线几何一致 |
| T14 | 旋转刚体 | 散射点距离、微动相位 | 几何刚性与相干性正确 |
| T15 | 非法采样率/参数 | 异常行为 | 报错清楚，不静默产生错误数组 |

### 15.2 误差指标

对参考值 `x_ref` 和待测 `x` 同时检查：

- 复数相对误差：`||x-x_ref||₂ / max(||x_ref||₂, ε)`。
- 幅度误差：`abs(|x|-|x_ref|)`，必要时转换 dB。
- 相位误差：`angle(x * conj(x_ref))`，只在**有效幅度高于门槛**的样本比较。
- 微动差分相位误差：比较 `angle(x[t+1] conj(x[t]))` 的结果而不是只对绝对相位做模 2π 比较。
- 谱峰差值：距离与速度单位 + bin 误差。
- 性能：端到端耗时、核执行耗时、峰值内存、线程/设备使用情况。

**不能用单一“RDM 看起来差不多”证明 GPU 的相位精度。**

### 15.3 性能实验报告模板

每一行记录以下信息：

```text
Date | OS | CPU | GPU | RAM | Python | Rust | wgpu version
Scenario ID | K | n_rx | n_sweeps | n_fast | dtype | accuracy_mode
Backend | warmup count | repetitions | num_threads
Initialization | upload | kernel | download | DSP | end-to-end
Peak RAM | numerical error | phase error | speedup_vs_cpu
```

**严禁**只展示 GPU kernel 的速度，却不计入上传、下载、FFT 和 Python 接口的总时间。

---

## 16. 开发里程碑与 Git issue 拆分（推荐按顺序执行）

每个 issue 尽量只涉及一个可独立验收的知识点。

| 顺序 | Issue 标题 | 完成产物 | 前置 |
|---:|---|---|---|
| 01 | 创建 Python + Rust workspace | 可运行、可测试仓库 | 无 |
| 02 | 固定坐标/时间/相位约定 | `docs/conventions.md` | 01 |
| 03 | Python LFM 解析波形 | `reference_lfm` + 单测 | 02 |
| 04 | Python FMCW 解析波形 | Chirp + 单测 | 03 |
| 05 | Python 单目标解析回波 | 传播时延 + 幅相单测 | 04 |
| 06 | 多目标复数求和 | 叠加/相消单测 | 05 |
| 07 | PD 脉压与 Doppler FFT | PD RDM 示例与测试 | 06 |
| 08 | FMCW Dechirp 与 2D FFT | FMCW RDM 示例与测试 | 06 |
| 09 | 统一场景与结果数据格式 | 一个 Scene 驱动两种雷达 | 07,08 |
| 10 | 纯 Rust 单线程回波核 | `radarforge-core` + cargo test | 09 |
| 11 | Rust 与 Python 逐采样对照 | 黄金数据与误差报告 | 10 |
| 12 | PyO3 + maturin 绑定 | pip 安装可用的 Rust 后端 | 11 |
| 13 | RCS/天线增益/噪声 | 工程链路预算单测 | 12 |
| 14 | Rust 缓冲区/内存优化 | CPU 版性能报告 | 13 |
| 15 | Rayon 分块并行 | 线程数-吞吐量对照 | 14 |
| 16 | wgpu 设备探测/向量计算 | Mac Metal Compute Demo | 15 |
| 17 | WGSL 点目标回波核 | GPU/CPU 对照 | 16 |
| 18 | GPU 相位中心与精度校正 | 100 km / 1 mm 专项测试 | 17 |
| 19 | GPU 批处理、后端自动选择 | 多平台性能与错误报告 | 18 |
| 20 | 多散射点与 6DoF | 旋转刚体仿真示例 | 19 |
| 21 | 多 Rx / MIMO | 阵列相位与 DOA 样例 | 20 |
| 22 | 文档/测试/打包 | 可发布的 wheel 和指南 | 21 |

每完成 3～5 个 issue，回顾 API：复杂度是否在正确的位置？是否存在两个后端都要维护的重复物理公式？结果是否可解释？

---

## 17. 推荐的每章学习流程（用于 Codex 辅导）

**每一个 issue 都依次执行以下六步，减少“让 AI 写一堆代码但自己不理解”的风险。**

1. **原理**：先写出数学模型、输入输出单位、前提假设；如果模型有歧义，先解决歧义。
2. **接口**：先定义最小函数签名、数组形状和错误类型。
3. **测试**：先写至少 1 个正常样例、1 个边界样例、1 个明确会失败的非法样例。
4. **亲自实现**：先写最直观的版本，无需第一次就向量化、并行或上 GPU。
5. **对照验证**：运行测试、对比理论和 Python 高精度参考；定位误差来源。
6. **整理提交**：文档说明思路、明确设计取舍、更新变更记录，然后再开始下个 issue。

### 可以直接交给 Codex 的“导师提示词”

```text
你是我的雷达信号处理与系统软件开发导师，熟悉 PD、FMCW、
Python、Rust、PyO3 和 wgpu/Metal/Vulkan。

项目开发必须严格遵循仓库 ROADMAP.md 和 docs/conventions.md。
每次只辅导当前 issue，不擅自扩展至后续版本。

教学要求：
1. 先用简明语言讲物理/数学原理，再讲数据结构和算法。
2. 提前指出最容易犯的相位符号、双程时延、单位和采样问题。
3. 优先给出接口建议、步骤提示、关键测试和调试方向；
   除非我明确要求，否则不要直接贴出整个可运行实现。
4. 由我先完成主体代码；你根据实际代码审查算法和 Rust 所有权问题。
5. 对所有性能优化，先要求 benchmark 和数值误差报告。
6. 如果当前阶段没有通过验收，不进入下一阶段。
7. 不改变已冻结的符号、速度方向、时间轴或数组形状；
   如有必要修改，必须说明迁移计划与所有受影响测试。
8. 不能把 RadarSimPy 的 API/结果当成唯一真值，优先用可独立推导的
   解析算例和明确物理假设进行验证。

现在请先读取 ROADMAP.md，确认当前 issue 所在阶段，
指出我需要先掌握的概念、实现步骤以及最小验收测试。
```

### 标准 issue 模板

```markdown
## 任务目标
一句话说明要完成什么，不超过一个模块。

## 数学依据与假设
给出公式、符号定义、单位、有效范围。

## 输入输出协议
参数、类型、shape、dtype、坐标/时间含义。

## 最小实施步骤
1. ...
2. ...
3. ...

## 测试与验收
- [ ] 正确样例
- [ ] 边界样例
- [ ] 与 Python 高精度参考一致
- [ ] 文档已更新

## 不在本次范围
明确列出暂时不做的事情。
```

---

## 18. 重要的架构决策记录（ADR）

随着项目发展，在 `docs/adr/` 保存以下决策，避免之后重复争论：

- ADR-001：为什么以单站点目标复基带作为第一阶段物理模型？
- ADR-002：为什么 `v_r>0` 定义为远离，Dechirp 为什么用 `tx*conj(rx)`？
- ADR-003：为什么 Rust core 不直接依赖 PyO3？
- ADR-004：为什么第一版 FFT 保留在 SciPy？
- ADR-005：为什么选择 wgpu 作为优先 GPU 后端而不是直接开发 Metal/CUDA？
- ADR-006：为什么 GPU 需要相位参考中心和 CPU `f64` 计算？
- ADR-007：为什么 ADC 信号与仿真前端原始 IQ 分开命名？
- ADR-008：如何定义跨平台后端失败、自动回退及精度保证？

每份 ADR 写清问题、选项、最终选择、放弃方案的原因、预期风险和未来重审条件。

---

## 19. 现在真正应该开始做的事情（第一批动手任务）

**现在先不要写 GPU，也先不要写完整的 Radar 类。**

第一轮只交付下面六项：

1. `README.md`：用简明中文写明项目目标、支持平台、第一版范围。
2. `docs/conventions.md`：抄写并整理第 2 章的坐标、相位、时间、数据协议；如需变动先解释原因。
3. `python/radarforge/reference.py`：只完成**单个理想 LFM 复基带波形评价器**，能在任意时间点计算值。
4. `tests/theory/test_lfm.py`：验证斜率、模长、时序和两个典型采样率；测试不是仅比对图像。
5. `crates/radarforge-core`：Cargo 能编译、测试、运行简单纯函数，不必包含雷达计算。
6. 第一个最小 Git commit：记录使用环境、测试命令及运行结果。

交付后再进入“目标往返时延 + 相干回波”任务。这样可以在学习 Rust 和构建大型 API 之前，先拥有一条物理可信的、可持续扩展的主线。

---

## 20. 项目成功与失败的判断标准

### 成功的最低标准

- 初学者能用 20 行左右的 Python API 配置一个基本的 PD 或 FMCW 场景。
- 两种体制共享同一目标、运动、传播定义，返回有明确物理单位和元数据的结果。
- 点目标结果可由解析公式独立验证；多目标的距离、速度、幅相符合预期。
- Rust CPU 与 Python 参考计算数值一致，且在适当场景具有明确的性能收益。
- Apple Silicon Metal GPU 与 Linux/Windows 可用 GPU 后端在明确支持范围内通过数值测试。
- `backend="cpu"` 永远可用；GPU 不可用不会造成无法安装或使用库。
- 用户能获取每一级 IQ/IF 数据，能接入自定义算法与实测 SDR 数据。

### 必须主动避免的失败模式

- “想对标 RadarSimPy”，于是第一天就开发三维模型、雷达方程、MIMO、GPU、GUI，结果没有一条完整可工作的信号链。
- 波形/时延/相位符号没有统一规范，CPU/Metal/Vulkan 结果不一致。
- FMCW 为了模拟数 GHz 带宽，无条件生成不必要的射频离散全波形，导致内存与计算成本失控。
- 把 Rayleigh、RCS、复散射相位和噪声等模型混成无法独立验证的黑盒。
- 过度优化，报告 GPU kernel 加速很高但总仿真耗时没有降低。
- 直接使用 WGSL `f32` 计算超大绝对传播相位，使毫米级微动信息丢失。
- 为了性能引入大量 `unsafe`、复杂 FFI 和多份重复数值内核，却缺少自动回归测试。

---

## 21. 官方参考资料（实施时以最新版文档为准）

以下来源主要用于了解系统设计与当前工具链，不代表复制其实现：

1. **RadarSimPy 主页/说明**：https://github.com/radarsimx/radarsimpy  
   重点查看系统模型、收发机接口、CPU/GPU 支持范围。
2. **RadarSimPy System Model**：https://radarsimx.github.io/radarsimpy/user_guide/system_model.html  
   对照 Transmitter/Receiver/Radar 职责和信号数据结构。
3. **RadarSimPy Transmitter**：https://radarsimx.github.io/radarsimpy/user_guide/transmitter.html  
   注意 FMCW、脉冲、时序参数表达。
4. **RadarSimPy Receiver**：https://radarsimx.github.io/radarsimpy/user_guide/receiver.html  
   对照 ADC 采样、参考延迟和 Dechirp 建模。
5. **PyO3 User Guide**：https://pyo3.rs/  
   学习 Rust/Python 绑定、并行与生命周期。
6. **maturin User Guide**：https://www.maturin.rs/  
   学习混合项目的构建、调试与 wheel 发布。
7. **rust-numpy (`numpy` crate)**：https://docs.rs/numpy/  
   学习 NumPy 数组和 Rust ndarray/切片互操作。
8. **wgpu Rust Docs**：https://wgpu.rs/doc/wgpu/  
   学习 GPU adapter、compute pipeline 与平台后端。
9. **WGSL 标准**：https://www.w3.org/TR/WGSL/  
   核对浮点类型、计算着色器限制及数值行为。
10. **Rayon 文档**：https://docs.rs/rayon/  
    Rust CPU 数据并行。
11. **Apple Metal 资源存储模式**：https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus  
    了解 Apple Silicon 统一内存不等于免同步或自动零拷贝。
12. **RustFFT**：https://docs.rs/rustfft/  
    未来如果有理由将 FFT 下沉 Rust，再开展对比测试。

> **最后提醒**：在任何性能优化之前先回答“当前模型在什么条件下物理上正确”；在任何 GPU 优化之后再回答“它在保留所需相干相位精度的前提下是否真的更快”。这是让项目从练习代码走向可信雷达仿真库的关键。
