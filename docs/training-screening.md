# 训练区一致性筛选：何时停止空间估计

`RangeNoiseReference.screening` 默认是 `None`，保持原来的观测平均行为。显式传入 `TrainingScreen()` 或参数字典后启用筛选，默认策略为 `reject`：发现不一致就保留距离、速度与检测结果，停止该点测角。可选 `trim` 允许剔除少量异常训练格后继续。该节点位于[空间背景参考](spatial-noise-reference.md)内部，不修改 RDM、CFAR 门限或检测掩码。

## 原理与假设

对训练距离格 r 的实际快拍 Xᵣ，计算二阶矩、总功率和相对中位功率：

\[
C_r=X_rX_r^H/K,\quad p_r=\operatorname{tr}(C_r),\quad
\delta_r=10\log_{10}p_r-\operatorname{median}_j(10\log_{10}p_j).
\]

高功率和低功率异常格均列为可疑。在功率检查通过的格中，以单位迹矩阵 `Hᵣ=Cᵣ/pᵣ` 表示空间结构，选择总 Frobenius 距离最小的实际矩阵作为 medoid：

\[
r_* = \arg\min_j\sum_i\lVert H_i-H_j\rVert_F,\qquad
d_r=\lVert H_r-H_{r_*}\rVert_F.
\]

超过形状距离门限的格也被标记。这能检查等功率但空间结构改变的背景。公共功率缩放和酉通道基变换不改变判据；任意通道失配仍须校准。最终参考仍是保留格的**实际二阶矩均值**，单位迹矩阵只用于筛选。检查在空间平滑、前后向平均和收缩之前执行。

该方法假设多数训练格代表同一背景。它识别内部差异，无法识别全部训练格受到相同污染，也无法仅凭训练区证明 CUT 与其背景一致。`contamination_proven_absent` 始终为 `false`；有限列数不等于独立样本数。经典检测门限也需要匹配积分方式和背景分布，不能直接把经验筛选门限叫作给定虚警率。[MathWorks 的 CFAR 示例](https://www.mathworks.com/help/phased/ug/constant-false-alarm-rate-cfar-detection.html)

## 配置与 API

```toml
[plugins.noise_reference]
kind = "range_noise_reference"
range_indices = [87, 91, 95, 99, 103, 107]
guard_bins = 3

[plugins.noise_reference.screening]
policy = "reject"
max_power_deviation_db = 6.0
max_shape_distance = 0.5
min_training_cells = 3
min_cell_snapshots = 16
max_rejected_fraction = 0.4
```

距离索引适用于配套示例，不能直接照搬到另一采样率/脉宽的采集。

| 参数 | 默认值及解释 |
|---|---|
| `policy` | `reject` 停止不一致参考；`trim` 允许有限剔除 |
| `max_power_deviation_db` | 6 dB，双侧相对中位功率门限，不是 SNR |
| `max_shape_distance` | 0.5，无量纲的单位迹矩阵距离门限 |
| `min_training_cells` | 3，筛选前后至少保留的距离格数 |
| `min_cell_snapshots` | 16，每格至少使用的列数，不保证列相互独立 |
| `max_rejected_fraction` | 0.4，允许剔除比例，必须小于 0.5 |

这些是固定工程规则，未标定为误拒绝率或污染概率。一个 Doppler 格只有一列的 `rdm_cell` 默认不能满足筛选要求；降低列数门槛也不能产生原本不存在的信息。

```python
from radarforge import RangeNoiseReference, TrainingScreen

reference = RangeNoiseReference(
    (87, 91, 95, 99, 103, 107),
    guard_bins=3,
    screening=TrainingScreen(policy="reject"),
)
print(reference.describe())
```

独立接口 `TrainingScreen.select(matrices, range_indices, sample_columns)` 接受 `(训练格数,通道数,通道数)` 的实际二阶矩，返回保留掩码与诊断。矩阵/参数错误直接报错，局部参考不足通过 `NoiseReferenceUnavailable` 表达。用户仍能替换整个 `noise_reference` 节点。

| 状态 | 行为 |
|---|---|
| `consistent` | 未发现超门限的内部差异，继续空间估计 |
| `trimmed` | 有限剔除后继续；质量标记提示验证剩余参考 |
| `inconsistent_training` | reject 发现不一致，保留检测、停止该点测角 |
| `excessive_training_rejection` | 剔除比例超过限制，保留检测、停止该点测角 |
| `insufficient_training` | 格数或列数不足，保留检测、停止该点测角 |
| `degenerate_training` | 没有非零背景功率，保留检测、停止该点测角 |

每种状态均保存可用诊断。`screening` 字段记录候选索引、相对功率、形状距离、medoid 索引、拟保留/拟剔除列表及门限；零功率或未检查形状使用 `null`，不是 NaN。成功参考中的 `range_indices` 是实际参与最终平均的格；失败时的 `proposed_indices` 只是候选。工作台显示状态和可疑格数，并保留完整 JSON。

启用筛选后的工作内存为 O(NM²)，medoid 计算量为 O(N²M²)。逐中心计算距离，未分配 N×N 距离表；矩阵和诊断已纳入运行预算。大规模训练可通过同一插件协议采用其他估计器。

## 完整仿真与验收结果

```bash
uv run --extra viz python examples/24_training_screening.py
```

正式实验：`artifacts/training-screen/5633f8650eb9/`。8 组各 64 次完整前端采集，同一实际观测经过未筛选、reject、trim，共 1536 次后端处理。门限固定为上表值；没有依据验证结果反调门限。固定 1200 m 的源数评分不以检测成功为前提。

| 场景 | 未筛选 | reject | trim |
|---|---|---|---|
| PD 干净双目标 | 正确 64/64 | 正确 64/64 | 正确 64/64 |
| FMCW 干净双目标 | 正确 64/64 | 正确 64/64 | 正确 64/64 |
| PD 局部污染 | 错误 64/64 | 不可估计 64/64 | 错误 64/64 |
| FMCW 局部污染 | 错误 64/64 | 不可估计 64/64 | 正确 56/64，错误 8/64 |
| PD 多处污染 | 错误 64/64 | 不可估计 64/64 | 不可估计 64/64 |
| 少量训练/快拍 | 正确 1/64 | 不可估计 64/64 | 不可估计 64/64 |
| 低 SNR 双目标 | 未匹配物理目标数 64/64 | 同左 | 同左 |
| 慢时间相关纯噪声 | 正确 63/64 | 正确 63/64 | 正确 63/64 |

“正确”只表示计数等于固定距离处的物理目标数，不表示全部点迹已正确关联。不可估计不计为成功。PD 局部污染说明剔除最强格仍可能留下其他训练格的污染；FMCW 的 56/64 也不是自动清洗的普遍保证。低 SNR、有限样本与时间相关的任务失败仍在分母中。

- `training-screen-outcomes.png`：绿色正确计数、橙色计数未匹配物理目标数、灰色不可估计；全部试验为分母，各类 Wilson 区间保存在 JSON。异常先看训练状态、样本数，再检查源数假设。
- `training-cell-diagnostics.png`：首个 CPI 的功率和空间形状门限。绿色只是拟保留，整组仍可能因剔除过多而失败；功率检查失败的格不重复计算形状距离。异常先检查泄漏、背景边缘和训练选区。

每组首份观测按 7 脉冲保存、11 脉冲回放，三种分支的结果一致。改变筛选策略时 RDM、CFAR 门限和检测掩码逐元素相同。逐试验记录还报告实际检测数、已赋角数量和空间不可用数量，避免把单一计数指标推广为整个任务成功。

理论测试覆盖等功率方向污染、公共尺度 `10⁻²⁰⁰…10²⁰⁰`、酉基变换、顺序变化、整体污染无法辨识、病态输入，以及 128 次独立均匀背景采样。集成测试覆盖两种相位约定、两种策略、外部观测回放、资源费用与配置，浏览器及仓库外安装验证覆盖实际筛选诊断。
