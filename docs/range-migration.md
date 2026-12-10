# 距离走动补偿

`RangeMigrationCorrection` 是后端的可替换无状态节点。它处理已经完成脉压或距离 FFT 的复数距离像，输入和输出都保持 `(通道, 脉冲, 距离单元)`，不会重新生成场景、噪声或距离像。速度参数必须来自用户配置或独立估计节点，处理器不会读取仿真真值。

## 为什么需要它

目标在一个 CPI 内移动时，回波包络会从一个距离单元逐渐走到另一个距离单元。直接沿慢时间做 Doppler FFT，会把同一目标的能量分散到多个距离单元，造成峰值变低、距离—速度图变宽，甚至让后续空间快拍从不同距离位置混合不同观测。

令距离网格间隔为 `ΔR`，目标径向速度为 `v`，参考时刻为 `t₀`。第 `p` 个脉冲需要移回的距离单元数为

```text
δ[p] = v (t[p] − t₀) / ΔR
```

节点在距离轴上使用补零后的频域相位斜坡实现分数单元平移。补零是为了避免 `fft` 的周期卷绕把目标从一端复制到另一端；边界和无效样本会同步传播到 `validity`。

`velocity_mps > 0` 的含义是距离随时间增加。`RangeMigrationCorrection` 会把这个正向走动移回参考格；它不改变原始数据的通道顺序、距离坐标或脉冲时间。

## Doppler 相位是否保留

默认 `compensate_carrier=False`，只补偿复数包络的位置，保留实际慢时间相位。这样可以继续做 Doppler 估计，适合“先消除距离走动、再估计速度”的流程。

如果明确需要把运动目标的载频相位也转回参考距离，可以设置 `compensate_carrier=True`。此时要求输入同时提供 `acquisition.fc_hz` 和 `phase_convention`。对于 `receive` 约定，节点乘以

```text
exp(+j 4π fc v(t−t₀)/c)
```

对于 `conjugated` 约定使用相反符号。这个选项会改变慢时间相位，因而会消除由径向位移产生的载频 Doppler；它用于相干积累或相位诊断时，不能再把结果当作未补偿 Doppler 输入。

## 使用方式

Python 中可以直接插入处理器：

```python
from radarforge import RadarProcessor, RangeMigrationCorrection

processor = RadarProcessor().with_step(
    "motion",
    RangeMigrationCorrection(
        velocity_mps=35.0,
        reference_time_s=0.0,
        compensate_carrier=False,
    ),
)
```

配置文件中使用：

```toml
[plugins.motion]
kind = "range_migration"
velocity_mps = 35.0
reference_time_s = 0.0
compensate_carrier = false
```

节点要求距离轴等间隔，并拒绝非有限速度、缺少载频/相位约定的载频补偿，以及不满足输入协议的距离像。补偿后 `provenance.history` 会追加 `range_migration:complex_frequency_shift`，便于保存文件和回放报告审计处理顺序。

## 数据形状和图形解释

示例：

```bash
uv run --extra viz python examples/62_range_migration_compensation.py
```

输出到 `artifacts/range-migration/`：

* `range-migration-compensation.png`：三列分别是未补偿、只补偿距离走动、同时补偿载频相位；第一行看斜线是否变为参考距离处的竖线，第二行看复数慢时间求和后的功率，第三行看逐脉冲峰值相位是否被显式选项展平。
* `summary.json`：记录输入/输出形状、距离间隔、速度、补偿前后峰值单元范围、载频补偿相干度和操作标识。

本例输入和输出均为 `(1, 48, 320)`。输入峰值从第 120 单元走到第 126 单元；只补偿距离走动后峰值回到第 120 单元。载频补偿的相干度接近 1，说明相位选项确实作用于复数观测，而不是只移动功率图。

异常时按以下顺序检查：

1. `range_axis_m` 是否严格递增且等间隔，`velocity_mps` 是否使用 m/s；
2. `pulse_times_s` 是否为真实脉冲时间，参考时刻是否与速度估计一致；
3. `receive`/`conjugated` 相位约定、载频和是否已经有另一个运动补偿节点；
4. 目标是否靠近距离窗口边缘，补偿后的无效区是否被误当成零回波；
5. 分数单元插值误差是否与距离主瓣宽度、采样率和窗口函数相称。

## 能力边界

该节点是匀速径向、一维距离网格上的复数包络补偿。它不自动解决以下问题：

* 未知或随时间变化的速度；
* FMCW 高阶距离—Doppler 耦合、脉内运动和宽带逐 Tx/Rx 精确时延；
* 非均匀脉冲时间的 Doppler 估计；应先使用 `NonuniformDoppler` 或明确重采样策略；
* 多个速度目标占据同一距离门；应分别在检测/跟踪假设下补偿，不能用一个速度覆盖所有目标；
* 由插值和脉压引起的相关噪声统计；`validity` 只表示样本是否可用，不是独立样本权重。

因此，“补偿后峰值变窄”只能证明给定速度模型下距离包络对齐，不能单独证明速度估计正确。速度误差、SNR、主瓣宽度和相位误差应通过独立仿真或实测标定继续验收。
