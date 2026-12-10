# Radarlib / RadarForge

软件雷达仿真与处理库：PD/FMCW 仿真、复数距离像回放、检测、测角和本地浏览器工作台。
GitHub 仓库名为 **Radarlib**，Python 包名和命令仍为 **`radarforge`**。

项目采用 [MIT 许可证](LICENSE)；附带船舶数据的原始版权与许可见
[第三方署名](THIRD_PARTY_NOTICES.md)。

## 在另一台电脑上使用

安装 [Git](https://git-scm.com/downloads) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后：

```bash
git clone https://github.com/Joknem/Radarlib.git
cd Radarlib
uv python install 3.11
uv sync --locked --extra ui --extra viz
uv run --locked --extra ui --extra viz radarforge serve
```

浏览器打开 `http://127.0.0.1:8765`。默认 CPU 安装不需要 Rust 或 NVIDIA 显卡；
`uv` 在新电脑上创建自己的 `.venv`，使用仓库的 `.python-version` 和 `uv.lock`。

Windows/macOS/Linux 安装、首次 PD 仿真与回放、Rust/CUDA 选装、服务器访问、
双机更新和在自己的 Python 项目中引用，见 [安装与多机使用](docs/installation.md)。

## 当前版本与能力

当前候选版本为 **0.2.0rc6**，加入运行前脉压后 IQ 导入能力检查，并保留[检测与父候选保留](docs/detection-candidates.md)以及[记录规模与状态定位验收](docs/record-scale.md)。本机源码、统计与安装证据分别记录，当前分发包及安装结果以 `artifacts/releases/0.2.0rc6/` 的验收报告为准；rc1～rc5 的固定产物保持原目录。安装包与源码包的验收流程见[候选构建说明](docs/release-candidate.md)，能力变化及迁移见[更新记录](CHANGELOG.md)。

rc6 候选包含[检查点编码与恢复成本](docs/checkpoint-cost.md)以及运行前 IQ 能力预览：空间历史写紧凑数组状态并兼容旧格式，运行报告细分保存与恢复费用，NPY 来源在 CLI 和浏览器配置检查阶段暴露同一份导入诊断。

后续源码还完成[长采集验收](docs/long-capture.md)：65.536 秒观测与 300 MHz 四通道大记录分开验证，40 项进程任务完成全产品对照；默认连通域选峰消除重复全图扫描。进一步的 [CFAR 优化](docs/cfar-performance.md)通过 24 项进程任务对照，宽带 PD/FMCW 回放中位时间分别减少 46.0%/37.7%。最新源码增加显式运动历史对齐、一致性自适应窗口、[观测驱动运动先验](docs/motion-prior.md)、双目标先验注册表、在线因果先验、交叉关联歧义诊断、离线多假设身份解析和在线有限多假设关联，并加入 MHT 新生门限的有限样本标定和独立验证、显式元数据 NPY 距离像适配源、二维规则阵列相干源空间平滑、带保护空时隙的任意固定循环 TDM-MIMO 调度、非周期 TDM 事件时间表、非周期虚拟阵列测角，以及基于实际脉冲时间的非均匀 Doppler 投影和分数距离走动补偿；当前全量 **851 项 Python 测试通过，2 项按环境跳过**，宽带运行按离线处理能力报告。

RadarForge 是一套正在完善的软件雷达：完整 PD/FMCW 仿真和标准文件回放，在复数距离像边界汇合，复用同一个处理器、运行器和本地浏览器界面。未来的脉压后实测复数 IQ 通过相同 Source 协议接入；当前已有带显式元数据和摘要校验的 NPY 导入边界，具体设备格式与现场标定待真实数据验证。

本轮已实现统一距离像、标准保存/回放、CPI 与状态恢复、插件、CLI/浏览器，以及高级 CFAR/测角、三维几何、接收非理想、可选平面跟踪和 TDM-MIMO。平面跟踪还会报告关联代价间隔，在线先验在交叉歧义时暂停写入。可选 Rust/Rayon 与 wgpu 混合叠加核已经通过本机幅相测试；新增 CuPy/CUDA 矩阵后端、自动选择、精度对照和 Rust/NumPy 回退，详见 [后端与性能文档](docs/backends.md)。完整状态、适用范围和待验收项见 [实施记录](docs/implementation.md)，长期目标见 [软件雷达愿景](docs/vision.md)。

## 从这里开始

```bash
uv sync --locked --extra viz --extra ui
uv run radarforge validate examples/configs/pd.toml
uv run radarforge run examples/configs/pd.toml --output artifacts/first-run
uv run radarforge serve
```

打开 `http://127.0.0.1:8765`，完成“配置仿真 → 保存 → 查看 RDM/检测/测角 → 使用本次记录回放 → 更换算法”的流程。`native`、`gpu` 和 `cuda` 是独立可选依赖组，普通使用只需 Python；服务器启用 NVIDIA 路径时执行 `uv sync --locked --extra cuda --extra viz`。

- [海况、波浪与船体六自由度响应](docs/sea-state.md)
- [操作与配置指南](docs/user-guide.md)
- [v0.2 发布候选验收与剩余交付](docs/release-readiness.md)
- [核心 API、配置版本与兼容规则](docs/api-contract.md)
- [PD 工作台实跑：保存、回放与测角对比](docs/workbench-walkthrough.md)
- [全部目录和模块职责](docs/architecture.md)
- [统一数据与保存格式](docs/data-format.md)
- [按 CPI 定位、连续状态与回放成本](docs/replay-seek.md)
- [用户插件、算法分支与设备适配](docs/plugins.md)
- [完整仿真前端：替换波形、接收和距离处理](docs/frontend-pipeline.md)
- [脉压前保存续算与有色噪声统计](docs/frontend-recording.md)
- [前端 IQ 流式记录、连续回放与块边界诊断](docs/frontend-stream.md)
- [连续三维接收、分块与状态恢复](docs/continuous-receiver.md)
- [采集状态直接恢复、CPI 余量与记录续写](docs/direct-checkpoint.md)
- [崩溃记录恢复分支、原文件保留与工作台续算](docs/recovery.md)
- [通道与慢时间相关背景、联合噪声统计](docs/joint-noise.md)
- [候选角与 Doppler 检测的关联](docs/angle-doppler-association.md)
- [同距离—速度单元的多方向点迹与拟合分量](docs/spatial-components.md)
- [观测背景加权分量、同级参考与独立门限实验](docs/weighted-components.md)
- [分量门限的有限样本置信标定、配置绑定与独立验证](docs/component-calibration.md)
- [几何对称背景、邻频训练与漏检对照](docs/structured-background.md)
- [方位／俯仰二维测角、成对点迹与热图](docs/direction-maps.md)
- [二维相干源与空间平滑](docs/planar-spatial-smoothing.md)
- [TDM-MIMO 发射调度与虚拟通道时间偏移](docs/mimo-scheduling.md)
- [非均匀慢时间 Doppler 投影](docs/nonuniform-doppler.md)
- [非周期 TDM 事件时间表](docs/mimo-scheduling.md#非周期事件时间表)
- [非周期 TDM 虚拟阵列测角](docs/mimo-scheduling.md#非周期事件时间表)
- [未知源数估计与自动测角](docs/source-count.md)
- [观测训练区与空间预白化](docs/spatial-noise-reference.md)
- [训练区污染、一致性筛选与失败状态](docs/training-screening.md)
- [跨 CPI 空间快拍、历史窗口与运动代价](docs/spatial-history.md)
- [工作数据预算、长任务索引与成本测量](docs/resources.md)
- [标准记录规模、状态缓存与定位成本](docs/record-scale.md)
- [长时记录、300 MHz 数据规模与停止恢复](docs/long-capture.md)
- [CFAR 窗口数值稳定性与端到端成本](docs/cfar-performance.md)
- [运动历史对齐与错误先验对照](docs/history-motion.md)
- [距离走动补偿与载频相位选项](docs/range-migration.md)
- [脉压后复数 IQ 导入预览与能力检查](docs/measured-import.md)
- [距离走动补偿可视化示例](examples/62_range_migration_compensation.py)
- [脉压后 IQ 导入预览示例](examples/63_measured_import_preview.py)
- [观测驱动运动先验与两遍回放](docs/motion-prior.md)
- [双目标先验注册表与测角替换示例](examples/48_motion_prior_bank.py)
- [在线因果运动先验与检查点恢复示例](examples/49_online_motion_prior.py)
- [多目标交叉关联歧义诊断示例](examples/50_track_association_ambiguity.py)
- [交叉目标关联 Monte Carlo 统计示例](examples/51_crossing_association_statistics.py)
- [`resolve_track_sequence` 离线多假设身份解析](docs/user-guide.md#交叉目标与离线身份解析)
- [在线有限多假设关联](docs/association-mht.md)
- [在线有限 MHT 可视化示例](examples/52_online_mht_crossing.py)
- [在线关联漏检统计验收](examples/53_online_association_statistics.py)
- [在线虚警与未知目标数统计验收](examples/54_online_clutter_statistics.py)
- [MHT 新生质量门的有限样本标定](docs/birth-threshold-calibration.md)
- [新生质量门标定与独立验证示例](examples/55_birth_threshold_calibration.py)
- [完整 PD/FMCW 仿真新生门限标定](examples/56_pd_fmcw_birth_calibration.py)
- [算法、物理假设与诊断图](docs/algorithms.md)
- [复杂场景统计验收、门限标定与失败样例](docs/statistical-validation.md)
- [原生/GPU 后端与性能证据](docs/backends.md)

下面保留已有 Python 使用示例和功率/SNR 说明。

## 环境

Python 版本和依赖由 `uv` 管理：

```bash
uv python install 3.11
uv python pin 3.11
uv sync --all-groups --extra viz
```

CUDA 矩阵精度与性能基准：

```bash
uv run --extra cuda --extra viz examples/68_cuda_matrix_benchmark.py
```

## 检查

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

## 生成波形验证图

```bash
uv run --extra viz python examples/plot_lfm.py
```

图像会写入 `artifacts/lfm_waveform.png`，不会进入 Git 提交。

传播和多目标相干叠加图：

```bash
uv run --extra viz python examples/plot_precompression.py
```

输出为 `artifacts/precompression_propagation.png`。

含噪双目标示例（同时生成文件名带 `_clean` 的无噪声对照图，并打印 SNR）：

```bash
uv run --extra viz python examples/01_pd_two_targets.py
uv run --extra viz python examples/02_fmcw_two_targets.py
```

最小公共 API（下面显式演示归一化无噪声模式，含噪用法见下一节）：

```python
from radarforge import PointTarget, Radar, Scene

scene = Scene(
    [
        PointTarget(300.0, radial_velocity_mps=3.0),
        PointTarget(600.0, radial_velocity_mps=-2.0),
    ]
)
pd_result = Radar.pulsed_lfm(
    fc_hz=10e9,
    bandwidth_hz=20e6,
    pulse_width_s=10e-6,
    pri_s=100e-6,
    n_pulses=128,
    fs_adc_hz=50e6,
    n_fast_samples=1024,
).simulate(scene)
```

项目结构和依赖边界见 [`docs/architecture.md`](docs/architecture.md)，日常开发命令和协作规则见 [`docs/development.md`](docs/development.md)。

## RCS、功率与噪声

```python
from radarforge import PointTarget, Radar, RadarEquation, Scene, ThermalNoise

# 也可对 FMCW 雷达调用相同的 simulate 参数。
scene = Scene([PointTarget(600.0, rcs_m2=1.0)])
budget = RadarEquation(tx_power_w=1.0, tx_gain_db=20.0, rx_gain_db=20.0)
noise = ThermalNoise(source_temperature_k=290.0, noise_figure_db=3.0)
radar = Radar.pulsed_lfm(
    fc_hz=10e9,
    bandwidth_hz=20e6,
    pulse_width_s=10e-6,
    pri_s=100e-6,
    n_pulses=128,
    fs_adc_hz=50e6,
    n_fast_samples=1024,
)
result = radar.simulate(scene, link_budget=budget, noise=noise, noise_seed=42)
print(result.metadata["target_link_budgets_at_t0"])
```

标定后的原始 IQ 单位为 √W，`abs(IQ)**2` 为输入端等效功率。RCS 决定幅度，单位模 `complex_scattering` 决定散射相位。当前离散白噪声的总复基带带宽取 ADC 采样率，噪声在匹配滤波/Dechirp 之前加入。

**`simulate(scene)` 默认不加噪声；只传 `link_budget` 也不会自动启用噪声。** 物理模式传入 `noise=ThermalNoise(...)`；实验模式传入 `noise=SNRNoise(...)`，两者互斥。物理输入 SNR 由回波功率与噪声功率共同决定，记录在 `result.metadata["target_link_budgets_at_t0"]` 中。RDM 的归一化 dB 色标不代表 SNR。

```bash
uv run --extra viz python examples/04_power_noise.py
```

生成 `artifacts/04_power_noise.png`、`artifacts/04_snr_gain.png` 和固定种子的 JSON 实验报告。详细公式、API、图形解读和自测题见 [功率与噪声学习记录](docs/learning/04_power_noise.md)，单位和模型边界见 [数学约定](docs/conventions.md)。

## 信号分量、SNR 统计与指定 SNR 实验

默认保留各阶段的信号和噪声，原有接收数据字段继续可用：

```python
signal = result.signal
noise_samples = result.noise
received = result.received  # 与 result.rx_baseband 相同，等于 signal + noise_samples
input_report = result.snr_reports["rx_baseband"]  # 完整窗口，包含占空比
rdm_parts = result.components["rdm"]  # 同时包含 signal/noise/received/expected_noise_power
```

指定 SNR 必须说明参考范围。下面将目标 0 的初始开启期输入 SNR 设为 −12 dB：

```python
from radarforge import SNRNoise

experiment = radar.simulate(
    scene,
    link_budget=budget,
    noise=SNRNoise(snr_db=-12, reference="target_t0", target_index=0),
    noise_seed=42,
)
```

另外支持 `window`（完整原始窗口）、`mask`（自定义原始样本选区）及 `fixed`（外部固定参考功率）。距离扫描建议使用物理噪声或固定参考，避免每个场景重新标定噪声抵消距离衰减。`retain_components=False` 可释放结果中的信号/噪声分量，仍保留接收数据和全数组 SNR 报告。

```bash
uv run --extra viz python examples/05_snr_components.py
```

生成逐阶段 SNR 图、PD/FMCW 的纯信号/噪声/接收结果六面板图，以及 64 种子统计报告。每行对照图共用参考尺度，噪声参考分母采用解析方差。完整接口、选区示例、验收与自测见 [第五轮学习记录](docs/learning/05_snr_components.md)。

## 多接收通道与 Bartlett 测角

```python
import numpy as np
from radarforge import PointTarget, Radar, Scene, UniformLinearArray, bartlett_spectrum

fc = 10e9
array = UniformLinearArray(n_elements=8, spacing_m=299_792_458 / fc / 2)
radar = Radar.pulsed_lfm(
    fc_hz=fc,
    bandwidth_hz=8e6,
    pulse_width_s=8e-6,
    pri_s=32e-6,
    n_pulses=128,
    fs_adc_hz=16e6,
    n_fast_samples=320,
    rx_array=array,
)
result = radar.simulate(Scene([PointTarget(600, azimuth_deg=20)]))
ri = int(np.argmin(abs(result.rdm.range_axis_m - 600)))
snapshots = result.range_compressed[:, :, ri]  # 通道×脉冲，同一已知距离单元
spectrum = bartlett_spectrum(snapshots, array, fc, np.linspace(-60, 60, 1201))
```

ULA 沿 +y 排列，方位角从 +x 朝 +y 为正，俯仰固定为零。配置阵列后，各级数据增加首位通道轴；未配置则保留旧二维数据。每个通道保持独立噪声、信号/噪声/接收分量和同级 SNR 报告。

FMCW 的 IF/RDM 因 `tx*conj(rx)` 使用 `phase_convention="conjugated"`，原始接收与 PD 使用 `"receive"`。`result.metadata["spatial_phase_conventions"]` 记录各级约定。多通道 RDM 绘图应显式传入 `channel=0`，二维 CFAR 传入所选通道切片。

```bash
uv run --extra viz python examples/06_ula_bartlett.py
```

生成 `06_channel_phase.png`、`06_bartlett_spectra.png`、`06_array_snr.png` 和 JSON 实验报告，展示通道相位、单/双目标角度谱、近角双目标主瓣合并和阵列 SNR 增益。公式、API、统计选区、模型限制与自测题见 [第六轮中文学习记录](docs/learning/06_ula_bartlett.md)。

## 目标架构

```mermaid
flowchart LR
    Scene["场景与雷达配置"] --> Sim["完整仿真：发射、传播、接收、采样与脉压"]
    Sim --> Range["标准复数距离像"]
    Real["实测：脉压后复数 IQ"] --> Adapter["格式与元数据适配"]
    Adapter --> Range
    Range --> Backend["共用后端：杂波、Doppler、检测、测角"]
    Backend --> Output["结果显示、保存与回放"]
    Backend --> Compute["计算执行：NumPy / Rust / 可选 GPU"]
```

## 开发协作与个人学习

开发中继续提供中文原理说明、代码注释和关键节点可视化，配合项目拥有者的个人学习。阶段学习记录位于 `docs/learning/`，不属于产品功能或发布验收要求。工程开发按接口、实现、测试和诊断验证推进，数学约定位于 `docs/conventions.md`。
