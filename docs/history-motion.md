# 运动历史对齐：复数距离插值、空间相位与先验边界

`MotionAlignedHistorySelector` 在用户指定的运动假设和距离门内，将多个 CPI 的实际空间观测映射到当前 CPI 中点。它替换 `snapshots` 节点；距离像、当前 Doppler FFT、检测和保存的原始观测保持原有数据通路。

这是显式先验驱动的空间统计功能。轨迹参数由用户配置，也可由项目外插件提供独立估计。当前内置节点不自动读取跟踪器状态，更不从 `Scene` 或仿真真值取得轨迹。多目标现在可以通过 `MotionPriorBank` 注册多条已确认航迹，并按当前检测单元的距离/速度门选择唯一先验；门内有多个候选时返回 `motion_prior_ambiguous`，不会静默混用两个目标。航迹交叉、身份切换和实时因果更新仍属于后续关联节点。

## 1. 参考坐标与公式

轨迹在固定阵列坐标系中定义，x 前、y 左、z 上。给定参考时刻 t₀，

`p(t) = p₀ + v₀(t−t₀) + ½a(t−t₀)²`。

位置单位 m，速度 m/s，加速度 m/s²。令当前 CPI 中点为 t★，`R(t)=|p(t)|`、`u(t)=p(t)/R(t)`。当前检测距离格 r 对应 Rᵣ，历史列应读取的位置为：

`q(t) = r + [R(t)−R(t★) + β(vᵣ(t)−vᵣ(t★))]/ΔR`。

β 是显式 `range_doppler_factor_s`，用于已知距离坐标中的速度耦合；默认 0 表示几何距离近似。例如上扫 FMCW 的一阶拍频近似可用 β=fc/K，K 为 Chirp 斜率。它不补偿高阶宽带时延、脉内运动或未知设备处理。PD 的 LFM 距离—Doppler 耦合也应依据实际脉压约定给定，不能仅凭 `receive` 相位符号猜测。

距离差使用 `(|p+δ|²−|p|²)/(|p+δ|+|p|)` 计算，避免大距离直接相减。逐列对复数 IQ 做 2L 点 Lanczos 插值：

`wⱼ ∝ sinc(q−j) sinc((q−j)/L)`，权重和归一化为 1。

整数格精确读取原样本。非整数格的每个非零权重支撑都必须存在于 ROI，且全部所选通道有效；不满足时整帧退出该点的统计，不补零充当有效观测。插值是有限支撑近似，带边、欠采样或很窄主瓣需要单独检查幅相误差。

阵元相对位置为 bₘ。历史列乘以：

`exp(j s 2πfc/c · bₘ·[u(t★)−u(t)])`，

其中 PD/原始接收 s=+1，共轭 IF s=−1。该变换将空间相位转到当前方向；公共载频相位仍来自实际观测。二阶矩中每列公共相位抵消，所以这不是跨 CPI 的相干 Doppler 积累，速度分辨率保持不变。

## 2. FMCW 距离 FFT 的相位中心

常规 FFT 的输入采样索引从 0 开始。复数距离谱含线性相位；直接把它作为零中心带限信号插值会造成幅度抵消。对于 N 点输入，先乘 `exp(jγk)`，插值后乘 `exp(−jγq)`，其中 `γ=π(N−1)/N`。

内置 `range_fft` 距离像根据 `calibration.range_input_samples` 取得 N。元数据缺失时拒绝猜测。外部距离处理可以显式设置 `range_phase_ramp_rad_per_bin`；填 0 表示输入已经符合零中心约定。理论测试用独立 DTFT 直接核对非整数频点的复数值。

## 3. 配置与能力检查

```toml
[plugins.snapshots]
kind = "motion_history_snapshots"
mode = "range_pulses"
range_indices = [200, 201, 202, 203, 204] # 示例；实际应覆盖完整运动路径和插值支撑
history_cpis = 4
min_cpis = 2
max_age_s = 0.3
reference_time_s = 0.0
range_gate_m = 50.0
interpolation_half_width = 12
range_doppler_factor_s = 0.0

[plugins.snapshots.trajectory]
position_m = [600.0, 0.0, 0.0]
velocity_mps = [10.0, 200.0, 0.0]
acceleration_mps2 = [0.0, 0.0, 0.0]
```

这段说明参数语法；五个示例距离格不足以支撑一般的 24 点插值。可运行的完整选区和 PD/FMCW 配置由 `examples/46_motion_history.py` 生成。

| 条件 | 行为 |
|---|---|
| 均匀距离轴、载频、已标定相干阵列、明确相位 | 必须具备；不推断未知设备元数据 |
| `range_pulses` | 当前支持；RDM 历史列不能还原 FFT 内逐脉冲运动，明确拒绝 |
| 当前点与预测距离差超过 `range_gate_m` | 保留检测，标记 `outside_motion_gate`，不强行赋角 |
| 有效支撑帧少于 `min_cpis` | `history_warmup`，不生成零快拍 |
| 前置 `motion` 节点同时启用 | 预检查拒绝，避免重复改变距离坐标 |
| 未同步 TDM 通道 | 沿用脉冲历史的拒绝规则 |
| 轨迹穿越阵列原点 | 拒绝未定义的方向 |
| 平台姿态或近场效应显著 | 当前固定阵列远场空间相位模型不直接适用 |

Python 入口为 `MotionAlignedHistorySelector`，`trajectory` 接受 `LinearTrajectory` 或参数字典。节点继承历史的独占会话、容量/年龄淘汰、缺口处理与 v1/v2 状态读取。检查点保存原始 ROI 和配置身份；恢复时重新建立当前只读变换。更改先验后不能继续旧检查点，可从保存的原始观测重新处理。

多目标时使用：

```python
bank = MotionPriorBank.from_estimates(estimate_track_priors(confirmed_tracks))
selector = MotionAlignedHistorySelector.from_bank(
    bank,
    range_indices=roi,
    history_cpis=4,
    min_cpis=2,
    range_gate_m=45.0,
)
```

`process()` 从当前 `RDM` 单元读取 `range_m`，从速度轴可用时读取
`velocity_mps`，然后把选择证据写入
`snapshots.selection.history.selected_prior`。这一步只选择历史变换，不改变
检测掩码；因此同一检测单元换成 Bartlett、MUSIC 或其他满足协议的测角节点时，
输入距离像和空间快拍保持一致。

需要连续因果运行时使用 `MotionAlignedHistorySelector.from_online()`。它要求
`RadarRun` 配置 `PlanarTracker` 或提供等价的 `TrackEstimate` 输出；当前 CPI
先以 `(M,1)` 单元快拍启动观测，运行器在结果完成后调用插件的
`after_result`，下一 CPI 才能使用拟合 bank。在线历史、bank 和跟踪器都进入同一
检查点，恢复时不跨越时间顺序。示例和图形见
`examples/49_online_motion_prior.py`。

## 4. 背景与数据形状

每帧保存 `(M,P,R_roi)`；四帧、8 通道、64 脉冲得到最多 `(8,256)` 空间快拍。当前 RDM 仍为 `(8,64,R)`。历史量只受容量与 ROI 约束，不随整段任务无限增长。

`RangeNoiseReference` 使用同一个历史窗口，训练距离也执行相同的距离插值和通道旋转，并选择完全相同的帧和列。背景保护半宽必须至少覆盖插值半宽；实际目标主瓣更宽时还应增大保护区。

结果逐列记录 `white_range_noise_gain=Σ|w|²`，仅表示距离白噪声经过插值的功率增益。脉压、FFT 加窗后的距离噪声通常相关，此时应计算 `wᴴCw`，不能把这个字段当成实际 SNR 或独立样本数。观测背景参考保留这种实际变换后的统计。

工作台单元诊断显示“显式运动先验对齐至 … s”，同时显示使用帧数。JSON 保存轨迹、目标时刻、源距离格、噪声增益、被拒绝帧和相位斜坡，方便复盘错误先验。

## 5. 一致性自适应历史窗口

固定使用最近四帧并不等于四帧都适合进入同一空间协方差。错误速度先验、遮挡、目标切换或突发干扰会让较旧帧即使能够插值，也不再与当前帧描述同一个稳定空间结构。`AdaptiveHistoryPolicy` 在运动对齐之后、空间协方差之前检查每帧实际 IQ：

1. 计算 `C=XXᴴ/K`，再按迹归一化，比较与当前帧的 Frobenius 形状距离；
2. 比较非零协方差元素的最大相位差；
3. 比较迹功率的 dB 偏差。

策略只保留**连续的最新后缀**，从最旧处丢弃不一致帧，不把两个时间段重新拼接。`min_cpis` 是安全下限；若保留帧不足，结果为 `history_inconsistent`，不会用零快拍或真值补齐。阈值是观测一致性门限，不是虚警率、检测概率或目标真值判决，低 SNR 和多目标场景仍需单独统计校准。

```toml
[plugins.snapshots.consistency]
max_shape_distance = 0.25       # 归一化二阶矩的 Frobenius 距离
max_phase_spread_rad = 0.6      # 协方差元素最大相位差
max_power_deviation_db = 5.0    # 相对当前帧的迹功率偏差
min_cpis = 2
```

结果元数据中的 `consistency.frames` 保存每帧三个诊断量、`selected_frame_ids` 保存最终后缀、`discarded_frame_ids` 保存被剔除的旧帧，`used_cpis` 保存实际快拍来源。这样可以区分“没有检测”“历史尚未暖机”和“历史被一致性策略拒绝”。这些统计仍来自实际观测，不访问 `Scene` 或仿真真值。

## 6. 完整仿真与图形

```bash
uv run --extra viz python examples/46_motion_history.py --trials 8
uv run pytest tests/theory/test_history_motion.py tests/integration/test_motion_history_pipeline.py
```

实验使用 1 GHz 载频、20 MHz 带宽、8 个半波长阵元、1 ms 周期、512 脉冲、每 CPI 64 脉冲。PD 为 40 MHz 采样、4 μs 脉宽和 512 点接收窗；FMCW 为 16 MHz IF 采样、20 μs Chirp。三维逐路径前端的目标初始位置 `(600,0,0)` m、速度 `(10,200,0)` m/s；输入固定参考 SNR 为 −16 dB。

每次独立采集生成一次实际 IQ，再分为当前 CPI、固定格四帧历史、正确参数对齐、错误先验的自适应窗口、错误先验的固定窗口五条链。正确先验只证明模型和参数成立时的条件性收益；自适应窗口则验证不一致旧前缀会被剔除。角度估计仍来自观测，不直接填入轨迹预测角。统计保留未检测、暖机、历史不一致和未关联结果，配对 RMSE 仅用各分支同时赋角的相同 CPI；独立样本单位为整次采集。

| 图 | 观察什么 | 异常时先检查 |
|---|---|---|
| `motion-history-comparison.png` | 同一实际观测的角度轨迹、共同样本误差、赋角数和平均历史窗；自适应窗口下方标注实际保留帧及剔除数 | 参考时刻、轨迹参数、距离门、相位约定、当前单元关联和一致性阈值 |
| `motion-history-alignment.png` | 历史每列实际读取格、通道互功率相位和插值噪声增益 | ROI 完整支撑、FFT 相位中心、通道顺序；白噪声增益不能替代相关背景统计 |
| `motion-history-consistency.png` | 逐帧形状距离、相位扩散、功率偏差与门限；红点是剔除的旧前缀，绿点是保留的连续后缀 | 若大量新帧被剔除，先检查 SNR、通道标定、运动先验和阈值，而不是提高 `min_cpis` |

首份采集另外检查不同传输块的标准回放和中途停止恢复，比较完整产品摘要。数值、配置、原始观测和图形保存在忽略的 `artifacts/motion-history/`。正式统计与最终回归在本轮验收结束后记录。

多目标注册表和 Bartlett/MUSIC 替换对照见
`examples/48_motion_prior_bank.py` 及 [观测驱动运动先验](motion-prior.md)。
后续仍需把它扩展为在线因果反馈，处理同一距离门内不同运动的目标交叉，并对
实际背景与模型失配开展独立统计验证。
