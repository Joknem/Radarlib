# 上尾裁剪均值 CFAR

RadarForge 的 CA-CFAR 假设训练区来自同一个背景分布。当训练区里混入强旁瓣、邻近目标或局部杂波时，均值会被这些大功率样本抬高，弱目标可能在检测器之前就被漏掉。上尾裁剪均值 CFAR（`method="trimmed"`）提供一个显式可替换的诊断分支：先从训练功率中删除最高的一部分，再用剩余样本估计背景。

设训练功率为 `z_1,...,z_N`，按升序排列为 `z_(1) <= ... <= z_(N)`，裁剪比例为 `q`，则：

```text
k = floor(q N)
background = (z_(1) + ... + z_(N-k)) / (N-k)
threshold = threshold_scale * background
```

这里的 `q` 只描述要删除的上尾比例，不能根据目标数量自动调整。裁剪比例过小可能留下污染，过大则会降低背景估计的统计效率。

## 接口和约束

```python
from radarforge import cfar_power_2d

result = cfar_power_2d(
    power,
    training_cells=(4, 4),
    guard_cells=(1, 1),
    training_axis="range",
    method="trimmed",
    trim_fraction=0.25,
    threshold_scale=4.0,
)
```

输入 `power` 的形状仍为 `(doppler_bin, range_bin)`，单位是线性功率；输出 `CFARResult` 的 `background_power`、`threshold_power` 和 `detections` 与 CA/OS 共用。保护区仍以 CUT 为中心，边缘和含无效训练格的窗口仍不可检测。

裁剪均值不使用 CA 或 OS 的解析 Pfa 公式，因此传入 `pfa` 会直接报错。实际使用时，应从独立的无目标观测中计算 `CUT/background` 比值，再用 `radarforge.evaluation.calibrate_threshold()` 得到 `threshold_scale`。标定集和验证集必须使用不同的完整 CPI；不能把同一幅图中的相邻距离格当作独立试验。

当 `CFARDetector(sum_channels=True)` 把多个接收通道的功率相加时，Trimmed 仍可使用
显式 `threshold_scale`。此时每个距离单元的功率是多 look Gamma 型统计量，不能沿用
单通道解析 Pfa；应在相同通道数、通道有效性和噪声相关模型下重新标定。OS 也遵循同一
规则：多 look 只接受独立标定倍率，解析 OS Pfa 仍限于单 look 指数背景。

```python
from radarforge.evaluation import calibrate_threshold

scale = calibrate_threshold(independent_ratios, pfa=0.02)["threshold_scale"]
result = cfar_power_2d(
    power,
    method="trimmed",
    trim_fraction=0.25,
    threshold_scale=scale,
)
```

`CFARResult.background_model` 会记录裁剪比例和实际删除的训练单元数，例如 `trimmed_upper_tail:trim_fraction=0.25:trim_cells=28`。这个身份必须进入实验报告和配置快照；更换裁剪比例、训练窗或接收链后需要重新标定。

在 TOML 中不能写 `null`，因此用 `pfa = "empirical"` 明确表示下面的乘数来自独立标定：

```toml
[plugins.detector]
kind = "cfar"
method = "trimmed"
pfa = "empirical"
threshold_scale = 4.0
trim_fraction = 0.25
```

配置装配器会把这个字符串转换成 Python 的 `None`，并在运行前检查经验门限是否存在。

## 和 CA/OS 的关系

| 方法 | 背景估计 | Pfa 能否直接解析 | 适合观察 |
|---|---|---|---|
| CA | 全部训练功率均值 | 独立同分布模型下可以 | 均匀白噪声背景 |
| OS | 指定次序统计量 | 单 look 指数背景下可以 | 多目标污染的稳健对照 |
| trimmed | 删除上尾后求均值 | 不能，必须独立标定 | 少量强污染下的弱目标门限 |

它不是默认检测器，也不能保证任意杂波下改善检测率。若污染覆盖整个训练区，裁剪无法识别“背景”和“目标”；若背景本身非平稳，应先缩小训练区、按距离方向训练，或建立明确的场景标定矩阵。

## 可视化实验

运行：

```bash
uv run python examples/64_trimmed_cfar.py
```

输出写入被 Git 忽略的 `artifacts/trimmed-cfar/`：

- `background-comparison.png`：功率、CA 背景、OS 背景和裁剪背景。观察强训练污染是否只抬高 CA 曲线。
- `threshold-comparison.png`：三种门限与弱目标位置。若裁剪分支的门限突然贴近零，先检查裁剪比例和训练格数量。
- `report.json`：输入形状、参数、背景值、检测掩码、独立 H0 标定门限和验证集 Wilson 区间。

示例还用 2048 次标定 CPI 和另一组 2048 次验证 CPI 演示 `pfa=0.02` 的经验门限。这个
统计结果只适用于示例的指数功率背景；换成脉压、接收滤波或相关杂波后必须重新标定，
并把验证失败保留在报告中。

图中使用的是合成线性功率，目标真值只用于竖线和离线诊断，不进入 CFAR 计算。异常时先检查保护区索引、训练区是否真的含污染、`threshold_scale` 是否来自独立验证，以及脉压相关性是否破坏了独立背景假设。
