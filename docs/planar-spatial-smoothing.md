# 二维相干源与空间平滑

`SnapshotSelector.planar_smoothing_shape` 为规则平面阵列提供二维空间平滑。它
不改写原始 `RangeProfileBlock`，而是在“距离像 → 空间快拍”之间把每个平移子阵
提取出来，再沿快拍轴拼接。随后 `SampleCovariance` 仍使用同一个协方差实现，
`DirectionAngleEstimator` 只看到第一个子阵的相对几何，因此旧的一维 ULA 接口和
没有平滑的二维测角都不受影响。

## 为什么需要它

两个目标的空间快拍若共享同一个复包络，观测可以写成

\[
X = (a_1 + \alpha a_2)s^T,
\qquad R=XX^H/K.
\]

这种相干场景的理想协方差只有一个显著特征值。MUSIC 需要信号子空间与噪声子空间
分离，因而直接在整阵列上使用 MUSIC 不能可靠地分辨两个方向。对同一规则阵列的
多个平移子阵分别估计协方差并平均，可以让两个源在子阵之间获得不同的相对相位，
恢复可用的秩。实现上将子阵列按列拼接后调用普通样本协方差，数学上等价于这些
子阵协方差的平均。

## 配置与数据形状

```python
processor = processor.with_step(
    "snapshots",
    SnapshotSelector(
        mode="range_pulses",
        planar_smoothing_shape=(3, 3),
    ),
).with_step(
    "angle",
    DirectionAngleEstimator(
        algorithm="music",
        n_sources=2,
        planar_side=1,
    ),
)
```

以 `4×4` 阵列、`64` 个原始脉冲、`3×3` 子阵为例：

| 节点 | 数据形状 | 含义 |
|---|---:|---|
| `RangeProfileBlock.data` | `(16, 64, R)` | 通道、脉冲、距离 |
| 普通 `SpatialSnapshots` | `(16, 64)` | 一个距离单元的整阵列快拍 |
| 平滑后 `SpatialSnapshots` | `(9, 256)` | 4 个 `3×3` 子阵，每个子阵 64 列拼接 |
| `CovarianceResult.matrix` | `(9, 9)` | 子阵孔径的复协方差 |
| 二维 MUSIC 谱 | `(E, A)` | 俯仰网格 × 方位网格 |

拼接后的 256 列不是 256 个独立实验。`selection.planar_spatial_smoothing` 会记录
网格形状、子阵形状、子阵数量和原始列数；源数估计也会把原始列数作为有效样本数，
并在诊断中标记“空间平滑列不独立”。

## 几何约束与检查顺序

- 所有参与通道必须有已标定的三维坐标，且位于一个二维平面。
- 两个阵列方向必须构成等间距笛卡尔网格；缺失或重复阵元会在快拍节点直接报错。
- 子阵的两个尺寸至少为 `2`，且不能超过实际网格。
- 平滑后只允许交给 `direction_angle` 二维测角节点；一维 `SpatialAngleEstimator`
  不会静默接收二维子阵。
- 平面阵列仍有前后镜像，必须配置 `planar_side=+1/-1`。空间平滑不会消除这个
  几何镜像。

## 可视化

```bash
uv run python examples/58_planar_coherent_sources.py
```

输出目录为 `artifacts/planar-coherent-sources/`，其中
`coherent-music-comparison.png` 左图显示未经平滑的秩亏 MUSIC 谱，右图显示
平滑后的谱；青色叉号是算法选出的两个候选方向。`summary.json` 同时记录两条
数据形状、子阵数量、特征值和估计方向。图中若平滑后仍只有一个峰，先检查原始
信号是否确实相干、子阵是否按规则网格排列，再检查载频和 receive/conjugated
相位约定。

该节点解决的是相干源造成的空间秩亏，不替代低 SNR、阵元失配、宽带波束偏斜或
运动目标补偿。那些因素仍需在各自阶段单独建模和验证。
