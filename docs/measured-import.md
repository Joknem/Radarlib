# 脉压后复数 IQ 导入预览

未来设备数据的接入边界是已经完成脉冲压缩的复数距离像。设备专用适配器负责读取原始文件、通道重排、共轭/缩放、距离轴和时间轴标定，然后构造 `RangeProfileBlock` 或调用 `save_numpy_range_profile()`。RadarForge 不会根据 300 MHz、默认 PRI 或仿真阵列猜测缺失事实。

## 预览报告包含什么

```python
from radarforge import NumpyRangeProfileSource

preview = NumpyRangeProfileSource("artifacts/measured-array").inspect()
```

返回值保留原 `describe()` 字段，并增加 `preview`：

| 字段 | 含义 |
|---|---|
| `status` | `ready` 表示协议、轴和能力字段完整；`limited` 表示可以读取，但部分后端能力被元数据限制 |
| `missing_fields` | 没有提供的物理事实，例如载频、相位约定或阵元坐标；不会填入默认值 |
| `warnings` | 非均匀轴、无效样本、非相干输入等需要在运行配置中处理的情况 |
| `axes` | 距离范围、距离间隔、脉冲时间范围、PRI 是否均匀 |
| `iq` | 有效比例、幅度最小/最大/RMS，以及逐通道统计 |
| `channel_phase` | 通道对的复相干度、平均相位差和圆周标准差；默认使用所有有效样本，噪声和背景会影响该指标 |
| `capabilities` | 距离像、Doppler Hz、速度 m/s、阵列测角分别是否可用及原因 |

`channel_phase` 是接入诊断，不是目标角度估计。它把通道对的复数互功率

```text
Cᵢⱼ = Σ conj(xᵢ) xⱼ
```

归一化为

```text
γᵢⱼ = |Cᵢⱼ| / sqrt(Σ|xᵢ|² Σ|xⱼ|²)
```

并以 `angle(Cᵢⱼ)` 报告平均相位差。相干度低可能来自通道失配、时间不同步、相位随机化、低 SNR 或把背景区域全部纳入统计；它不能单独证明阵列标定错误。需要目标门内诊断时，应在独立检测结果或用户指定 ROI 上重新统计。

## 能力判定

导入预览只做能力检查，实际算法仍由 `RadarProcessor` 决定：

* `range_profile` 只要求距离像协议有效；
* `doppler_hz` 要求跨脉冲相干，并使用真实 `pulse_times_s`；
* `speed_mps` 还要求 `acquisition.fc_hz` 和已知 `phase_convention`；
* `array_angle` 还要求相干通道、载频、相位约定和全部阵元三维坐标。

缺少载频时可以继续输出 Doppler Hz，但速度应保持缺失。缺少阵元坐标时可以继续做单通道检测，但不能把通道数量当作阵列孔径。脉冲时间不均匀时，普通 Doppler FFT 会被拒绝，应选择 `NonuniformDoppler` 或明确重采样策略。

## CLI 与可视化

```bash
uv run radarforge inspect artifacts/measured-array
uv run radarforge validate path/to/measured-config.toml
uv run --extra viz python examples/63_measured_import_preview.py
```

CLI `inspect` 对 NPY 适配目录直接输出 `preview`。示例会生成：

* `artifacts/measured-import-preview/measured-import-preview.png`：通道幅度图、通道相位/相干度、IQ 幅度分布和能力清单；
* `artifacts/measured-import-preview/inspection.json`：完整可审计预览；
* `artifacts/measured-import-preview/array/`：可被同一 `NumpyRangeProfileSource` 回放的标准目录。

图形中的第一张图应先确认输入确实是 `(channel, pulse, range_bin)`，第二张图确认相邻通道的相位方向和相干性，右下角再确认速度与阵列测角是否被启用。异常时先回到设备适配器检查复数共轭、通道排序、时间戳和距离标定，不要直接修改后端算法的符号。

当配置的 `source.kind` 为 `numpy_range_profile` 时，`radarforge validate` 和浏览器的
配置检查也会在返回值的 `source_preview` 字段中嵌入同一份预览。这样用户可以在开始
运行前看到 `shape`、有效样本比例、轴均匀性和能力限制；`status="limited"` 仍表示
距离像可以读取，只是某些速度或测角能力需要补齐元数据，不会被误报成仿真失败。

## 适配器交付前的检查顺序

1. 用 `inspect` 检查 `shape`、`dtype`、距离/脉冲轴和 `valid_fraction`；
2. 确认 `calibration.iq_unit` 和 `acquisition.range_method` 表示上游已经完成的处理阶段；
3. 确认相位约定、载频、通道坐标和相干性来自设备文档或标定，而不是配置默认值；
4. 用目标无关的已知相位输入检查通道互功率方向；
5. 用同一份导入目录分别运行 Bartlett、MUSIC 或用户算法，保存配置快照和预览 JSON；
6. 只有预览和能力检查通过后，才把目录接入正式检测/测角流程。

该预览不替代真实设备现场验证。它能证明适配器没有丢失协议事实，并能在处理前暴露能力缺口；设备的 ADC 标度、脉压窗、通道延迟、杂波环境和现场标定仍需用实际文件单独验收。
