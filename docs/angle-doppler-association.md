# 角度—Doppler 关联：候选角如何对应到速度

`association` 是测角之后的可选处理节点。全脉冲 MUSIC、Root-MUSIC、ESPRIT 等可以在一个距离单元上给出多个候选角；关联节点再用每个检测 Doppler 单元的复数通道向量，检查哪个候选方向占主导。它不读取 `Scene`、真实目标数或纯信号/噪声。

默认不启用该步骤，保留已有行为。启用后，关联证据随结果保存，内存、仿真和回放都执行同一个节点。

## 1. 输入信息与数据形状

```mermaid
flowchart LR
    B[距离像 M×P×R] --> S[同一距离全部脉冲 M×P]
    S --> C[协方差 / 空间平滑]
    C --> A[测角：K 个候选角]
    B --> D[复数 RDM：M×D×R]
    D --> F[CFAR 与峰值选择]
    F --> Z[检测单元复数通道向量 M]
    D --> Z
    A --> J[association：联合空间拟合与门控]
    Z --> J
    J --> O[距离、Doppler、速度、主导方位或未关联状态]
```

`M` 是接收通道数，`P` 是本 CPI 脉冲数，`R` 是距离格数，`D` 是 Doppler 格数。这里 `K` 表示**上游实际返回的角度候选数量**，与空间快拍列数是不同概念。

例如，两个目标都在 1200 m，角度分别为 −20°/+30°、远离速度约 +9.37/−14.05 m/s。全脉冲测角可能得到 `[-20,30]`，但该数组没有说明谁对应哪个速度。排序角度和排序速度后按位置配对没有物理依据。实际复数 RDM 在每个速度格保留了空间相位，因此可以继续做关联。

## 2. 联合拟合和三个门控量

对于检测单元 \((d,r)\)，取测角使用的相同通道子集：

\[
z=\operatorname{RDM}[:,d,r],\qquad
A=[a(\theta_1),\ldots,a(\theta_K)],\qquad
\widehat s=\arg\min_s\|z-As\|_2^2.
\]

ULA 沿 +y 排列，接收约定的导向矢量为

\[
a_m(\theta)=\exp\left(j\frac{2\pi f_c d_m\sin\theta}{c}\right).
\]

FMCW 共轭接收约定使用相反空间相位符号，仍使用其真实 Doppler 频率和已有速度轴。不能为配对方便把 FMCW 数据额外共轭一次。

实现使用 `numpy.linalg.lstsq` 求解，不显式计算正规方程的逆；该函数以残差二范数为目标，并返回矩阵秩和奇异值。[NumPy 官方说明](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)

三个门控量分别回答不同问题：

| 指标 | 定义 | 默认门限与含义 |
|---|---|---|
| 条件数 | \(\kappa(A)=\sigma_{max}/\sigma_{min}\) | ≤30；候选方向过近时，不把不稳定分解当成可靠配对 |
| 残差比例 | \(\eta=\|z-A\widehat s\|^2/\|z\|^2\) | ≤0.2；候选集合应能解释当前实际通道向量 |
| 主次优势 | \(10\log_{10}(|\widehat s_{max}|^2/|\widehat s_{second}|^2)\) | ≥6 dB；需要一个明确主导候选 |

只有一个候选或次峰严格为零时，主次优势没有有限数值，保存为 `None`；条件数、残差与非零能量检查仍执行。缺候选、零能量、欠定/病态、阵列角度模糊时直接保留未关联。半波长阵列的 ±90° 端射歧义也不会被当作已确定方向。

`coefficient_power` 是拟合系数模方，与本级复数 IQ 平方同单位。它既不是 MUSIC 伪谱，也不是仿真真值功率或 SNR。非正交候选之间有交叉项，因此各系数功率相加不等于总通道向量能量。门控值是明确的工程规则，尚未标定为关联概率或给定误配率。

## 3. 接口、替换与结果

已有配置增加：

```toml
[plugins.snapshots]
kind = "snapshots"
mode = "range_pulses"

[plugins.covariance]
kind = "covariance"
smoothing_elements = 6

[plugins.angle]
kind = "spatial_angle"
algorithm = "music"
n_sources = 2

[plugins.association]
kind = "angle_doppler_association"
min_dominance_db = 6.0
max_residual_fraction = 0.2
max_condition = 30.0
```

这里源数 2 仍为用户明确提供的算法假设，不是从仿真场景读取。未知源数可使用独立 [source_count 节点](source-count.md) 并把 `n_sources` 设置为 `"auto"`；自动估计仍受模型和快拍条件限制。

Python 可以对已有处理器调用：

```python
from radarforge import AngleDopplerAssociator

processor = processor.with_step("association", AngleDopplerAssociator())
result = processor.process(block)
```

独立数值入口：

```python
from radarforge import UniformLinearArray, associate_doppler_cell

array = UniformLinearArray(8, 299792458 / 10e9 / 2)
# sample 是已经选择的一个 (8,) 复数通道向量；候选来自上游观测估计。
association = associate_doppler_cell(sample, array, 10e9, [-20, 30])
angle = association.azimuth_deg
diagnostics = association.describe()
```

完整节点输入 `BartlettResult`，输出 `AngleAssociation`；上下文包含实际距离像、复数 RDM、空间快拍、候选、检测单元与采集描述。外部纯函数仍使用 `(value, context)`，也可实现标准 `describe/prepare/process/finish` 生命周期。替换节点可以更换判据，但必须保留上游候选集合，不得静默重新测角。需要不同候选时应替换 `angle`。

`AngleAssociation` 保留候选、系数功率、索引、残差、功率优势、条件数和方法身份。只有 `associated` 状态允许返回选中角；自定义方法可通过 `method` 标明算法名称。

| 状态 | 含义 | 检测记录方位 |
|---|---|---|
| `associated` | 存在通过门控的主导候选 | `azimuth_deg` 为选中候选 |
| `ambiguous` | 多个候选贡献接近或拟合无主导能量 | `None` |
| `model_mismatch` | 候选无法充分解释当前通道向量 | `None` |
| `ill_conditioned` | 候选欠定或难以区分 | `None` |
| `spatial_aliasing` | 阵列存在声明范围内的角度歧义 | `None` |
| `no_candidates` / `no_energy` | 缺少可配对的信息 | `None` |

`Detection.association_status` 是新增可选字段，未启用关联和旧文件中均可缺失。原 `azimuth_candidates_deg` 继续保留全候选，不因已选定一个主导方向而删除其他候选。`angle_spectra[i].spatial_metadata["association"]` 保存对应证据和配置；工作台显示选中方位、Doppler Hz、残差与“非 SNR”的候选优势。

`snapshots.doppler_associated` 仍描述原始选区，不会因后续关联成功改写为 True。全脉冲快拍依然包含多个速度，最终关联结论是另一个节点的输出。

## 4. 能力范围和失败的意义

本实现针对已标定 ULA、给定 CPI 内近似固定的候选方向、保留复数空间相位的 Doppler 单元。选出的子阵可以使用，但关联必须读取同一通道集合。TDM 已知存在通道时间偏移时，必须先执行对应 Doppler 时间补偿。

本节点关联成功表示**在当前候选模型和门控下有一个主导方向**，不证明单元只含一个目标；同单元多个显著方向仍保持歧义。需要多方向独立点迹时，显式替换为 [SpatialCellResolver](spatial-components.md)，按分量检查后输出。少估目标数、低 SNR、角度偏差或通道失配可能造成拒绝，也可能出现错误配对，需要独立场景验收。当前最小二乘没有做相关背景预白化，不宣称是最优或概率标定关联。

它不提升 Doppler 分辨率，不消除速度模糊，也不完成跨帧航迹关联。检测掩码、门限、复数 RDM、距离和速度均保持不变；变化的是候选方位与已有检测的配对关系。跟踪器只使用已确定的方位，未关联点不会被强行投到某个平面方向。

## 5. 完整实验与图形

```bash
uv run --extra viz python examples/21_angle_doppler_association.py
```

默认五组各 64 次独立完整仿真，前四组固定参考输入 SNR 为 10 dB，所有目标在 1200 m。前两组分别用 PD/FMCW 验证异速双目标；第三组同速同强，预期保留 `ambiguous`；第四组故意将 MUSIC 源数设置为 1，预期缺失方向的检测保留 `model_mismatch`。第五组把 PD 输入 SNR 降到 −35 dB，明确保留漏检、未关联和错误关联。真值仅用于固定距离/速度门控和最终评分，未检测到目标也计入失败分母。有限算例的成功比例不推广为任意场景保证。

输出目录 `artifacts/angle-doppler/<实验ID>/` 包含：

- `angle-velocity.png`：上方是实际 RDM 与配对后的角度，下方是候选拟合系数随速度的变化。预期不同方向在不同速度格占主导；异常先查空间相位约定、候选集合、通道标定与 Doppler 泄漏。
- `association-boundaries.png`：同速同强时两个系数接近；少估候选时另一个速度单元残差大。小残差不意味着只有一个源，残差和主次优势需要分别看。
- `association-statistics.png`：分别统计两个目标均检测到、两个目标均正确关联的 CPI 比例。低 SNR 下漏检不能被条件角度误差隐藏；区间以独立 CPI 为单位。
- 每场景的 `report.json`：完整参数、每次种子、匹配点和失败状态、Wilson 区间；`observations/` 保留第一组实际距离像。
- `candidates-only/` 与 `associated/`：同观测的两次标准运行，可从工作台登记实验目录后对比；`replay.json` 可直接交给 CLI 或工作台加载。RDM 和检测门限应保持一致。

自动化测试另外使用独立解析空间指数验证拟合系数、候选顺序不变性、相位共轭、残差投影、幅度缩放、子阵、欠定、栅瓣、文件回放、外部插件与工作台诊断。真实背景和更多模型组合继续纳入统计验收。
