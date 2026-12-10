# CFAR 背景统计矩阵

`examples/65_cfar_statistical_matrix.py` 把 CA、OS 和上尾裁剪均值（Trimmed）
放入同一套独立 Monte Carlo 协议。它回答的是“在声明的背景模型和处理窗口下，
这些分支的固定 CUT 虚警、全图虚警比例和目标检出如何变化”，不是给任意真实杂波
提供一个普适的 Pfa。

## 统计单位和数据形状

每次试验生成一张完整的二维线性功率图，形状为：

```text
(doppler_bin, range_bin) = (17, 161)
```

固定 CUT 默认是 `(8, 80)`。训练窗为 `(2, 8)`，保护窗为 `(1, 2)`；因此
CUT 周围的训练单元以该单元为中心，不能把同一幅图中的相邻距离格当作独立试验。

每个背景模型都有独立的 H0 标定流和 H0/H1 验证流：

```text
calibration(model, method) → CUT / background 样本 → threshold_scale
validation_h0(model)        → 固定 CUT 虚警、全图虚警比例
validation_h1(model)        → 固定 CUT 目标检测率
```

三种 CFAR 都使用独立标定出来的 `threshold_scale`，所以 Trimmed 分支不会把
CA/OS 的解析门限公式伪装成自己的 Pfa。随机种子由
`radarforge-trial-seed-v1`、背景名、试验序号和具名流共同决定，改变模型遍历顺序
不会改变已经定义的试验。

## 背景模型

| 模型 | 生成方式 | 主要检查 |
|---|---|---|
| `iid_exponential` | 复高斯白噪声功率 | 解析 CA/OS 假设的基线 |
| `correlated_gaussian` | 距离与 Doppler 方向 AR 相关复高斯功率 | 脉压或接收滤波后相关性 |
| `structured_clutter` | CUT 左侧训练区中的局部强杂波脊 | 训练窗污染、强旁瓣和局部结构 |
| `range_varying` | 随距离平滑变化的指数功率尺度 | 非平坦噪声底和局部恒虚警失效 |

这些是可复现的替代模型。结构化杂波不是地杂波或海杂波的物理分布；真实数据到位
后，应该把同一报告协议接到 `RangeProfileBlock` 的完整观测，而不是把这里的数值
结果当成设备性能。

## 运行和图形

```bash
uv run python examples/65_cfar_statistical_matrix.py

# 快速回归
uv run python examples/65_cfar_statistical_matrix.py \
  --calibration-trials 64 --trials 64 \
  --output artifacts/cfar-statistical-matrix/quick
```

输出目录包含：

- `report.json`：配置、模型、门限倍率、独立样本数、Wilson 区间和全图均值区间；
- `false-alarm-rates.png`：四种背景下三种 CFAR 的固定 CUT 虚警率；
- `detection-rates.png`：加入固定相对功率目标后的 CUT 检出率；
- `threshold-scales.png`：每个背景和算法单独标定得到的门限倍率。

![固定 CUT 虚警率](../artifacts/cfar-statistical-matrix/false-alarm-rates.png)

图中观察每个背景行内算法之间的差异，以及实际虚警率是否落在目标 `Pfa=0.02`
附近。异常时先检查独立标定/验证是否真的使用不同随机流、CUT 是否位于完整训练区、
以及背景模型是否在训练窗内非平稳。全图虚警比例和固定 CUT 虚警率有不同分母，不能
互相替代。

## 如何解读结果

1. 独立指数背景下，CA/OS 的结果是实现和标定协议的基线；它不证明相关背景下的恒虚警。
2. 相关或距离变化背景中，固定 CUT 率与全图平均比例可能同时偏离目标，这反映了局部
   背景统计不再满足同分布假设。
3. 结构化杂波中，Trimmed 可能保留比 CA 更低的背景估计，但它也可能在未重新标定时
   提高虚警；本矩阵始终重新标定，避免把演示倍率当成概率保证。
4. H1 检出率只是加入目标后的条件试验。目标功率按当前整图均值的固定倍数加入 CUT，
   不等同于接收 SNR，也不包含完整波形、传播和匹配滤波增益。

完整雷达链的真实统计验收仍应使用 `docs/statistical-validation.md` 中的 PD/FMCW
场景、标准保存回放和失败记录。本工具补充的是可快速重复的 CFAR 背景层矩阵，方便
在更换训练窗、接收滤波或新背景模型后先发现门限统计变化。
