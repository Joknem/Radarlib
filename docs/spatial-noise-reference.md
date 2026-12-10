# 空间噪声参考与预白化

`noise_reference` 在空间协方差之后、源数与测角之前运行。内置 `RangeNoiseReference` 从用户给出的距离区域读取**实际接收观测**，估计背景空间二阶矩。它与仿真的精确噪声附件无关；内存、回放和未来设备源使用相同节点。

```mermaid
flowchart LR
  B["处理后的距离像 M×P×R / 复数 RDM"] --> X["被检距离的快拍 M×K"]
  X --> C["观测二阶矩 C：L×L"]
  B --> T["显式训练距离区 + 保护区 + 有效性检查"]
  T --> N["背景参考 N：L×L"]
  C --> G["广义特征值与子空间"]
  N --> G
  G --> S["MDL/AIC → 自动阶数"]
  G --> A["MUSIC / Root-MUSIC / ESPRIT"]
  S --> A
  N --> V["训练记录、矩阵、条件数与失败状态"]
```

原始 IQ、距离像、RDM、CFAR 门限和检测掩码保持不变。本节点只改变空间估计采用的背景模型。Bartlett 与 MVDR 的原通道功率谱保持原算法；MVDR 使用自动阶数时，候选峰数量可随源数估计改变。已有角度—Doppler 关联仍采用普通最小二乘，本轮未把关联残差改成带背景权重的统计量。

## 1. 为什么需要同时处理数据和阵列响应

设去除数值加载后的观测二阶矩为 C₀，背景矩阵为 N，Cholesky 分解 `N=LLᴴ`。空间预白化变换为 `W=L⁻¹`：

\[
C_w=W C_0 W^H,\qquad a_w(\theta)=W a(\theta).
\]

白化同时改变阵列响应。不能只变换数据、却仍把白化后的行当成原来的物理阵元。实现采用等价的广义 Hermitian 特征值问题：

\[
C_0 V=NV\Lambda,\qquad V^HNV=I.
\]

如果白化矩阵的特征向量为 U，则 `V=L⁻ᴴU`。因此：

- 源数估计使用广义特征值；其单位为 `noise_reference_ratio`，不再是原始功率。
- MUSIC 的伪谱正比于 `1/‖V_noiseᴴ a(θ)‖²`。代码只作统一数值缩放，不改变谱形。
- Root-MUSIC 使用 `V_noise V_noiseᴴ` 的对角线和形成 ULA 多项式。
- ESPRIT 先用 `N V_signal` 恢复物理信号子空间，再使用相邻阵元的平移关系。直接对白化后的阵元做平移拟合是错误的。

计算使用 [SciPy 的广义 `eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html)，输入自行检查 Hermitian 与正定性。空间白化和导向矢量同步变换的示例可参阅 [MathWorks 的 whiteningmat 文档](https://www.mathworks.com/help/phased/ref/whiteningmat.html)。这里的背景来自观测训练区，不能把有限样本参考当作精确已知噪声。

标量对角加载 αI 是数值正则化；先从 C 中扣除，再求广义子空间。把加载后的矩阵直接白化会将 αI 变成一个非白项，从而改变信号子空间。原始 `CovarianceResult.matrix/loading` 仍保留，Bartlett/MVDR 继续使用原有语义。

## 2. 配置和 API

下面的训练索引适用于示例中的 PD 参数，实际任务应根据距离轴选择区域，不能照搬索引：

```toml
[plugins.snapshots]
kind = "snapshots"
mode = "range_pulses"

[plugins.noise_reference]
kind = "range_noise_reference"
range_indices = [87, 91, 95, 99, 103, 107]
guard_bins = 3
shrinkage = 0.0
max_condition = 100000000.0

[plugins.source_count]
kind = "source_count"
method = "mdl"

[plugins.angle]
kind = "spatial_angle"
algorithm = "music"
n_sources = "auto"
```

训练节点支持 `range_pulses`、`rdm_cell` 和 `rdm_neighborhood`，分别从当前处理级的同一脉冲或同一 Doppler 选区取样。通道顺序、相位约定和校准保持一致。它逐距离累积二阶矩，不把所有训练距离展开成一个大数组。

使用 [HistorySnapshotSelector](spatial-history.md) 时，三个对应的 `history_*` 选区沿用当前检测实际选择的历史帧和列。训练距离必须包含在历史 ROI 内；任一所选历史样本无效时，该训练距离整体剔除。记录 `history_selection` 和实际总列数，不把更短的背景窗口静默当成相同选区。

| 参数 | 行为 |
|---|---|
| `range_indices` | 必填、非空、递增、无重复的距离索引；不从目标真值推断 |
| `guard_bins` | 排除当前被检距离及两侧指定格数；保护区包含当前单元 |
| `shrinkage` | 0…1，`Nα=(1−α)N+α trace(N)/L I`；默认 0，不自动调整 |
| `max_condition` | 1…10⁸；过于病态时标记参考不可用，不静默增大加载 |

任一选定通道/脉冲无效时，该训练距离格不参与统计，实际剔除列表随结果保存。接收边缘的部分模板覆盖区也由既有有效掩码排除。空间平滑与前后向平均采用和目标协方差相同的操作；未知投影产生的降维矩阵需要用户自定义参考节点。

独立 API 可附加来自单独测量的背景矩阵：

```python
import numpy as np
from radarforge import estimate_covariance, estimate_source_count, with_noise_covariance

rng = np.random.default_rng(2026)
# 分别生成训练与验证数据；验证数据不能参与估计自己的背景。
mixing = np.eye(4) + 0.8 * np.ones((4, 4))
train = mixing @ (rng.normal(size=(4, 1024)) + 1j * rng.normal(size=(4, 1024)))
observed = mixing @ (rng.normal(size=(4, 128)) + 1j * rng.normal(size=(4, 128)))
covariance = estimate_covariance(observed)
reference = train @ train.conj().T / train.shape[1]
prepared = with_noise_covariance(covariance, reference)
print(estimate_source_count(prepared).describe())
```

`CovarianceResult.noise_matrix` 是同有效孔径、同阵元基底、同处理级功率单位的只读矩阵，`noise_metadata` 记录来源与参考属性。`with_noise_covariance()` 默认标为有限估计参考；不能重复覆盖。用户传入的独立标定矩阵也必须满足相同约定。

外部 `(covariance, context)` 函数通过 `processor.with_step("noise_reference", fn)` 接入，返回附加了参考的 `CovarianceResult`。处理器检查原观测矩阵、加载、快拍数和孔径没有被替换。旧数组式 angle 回调不能消费此协议，会在预检查时拒绝；协方差式 angle 插件可以读取参考字段。

## 3. 失败与模型边界

训练区被保护窗全部排除、没有有效样本，或背景矩阵奇异/超过条件数上限时，内置节点抛出 `NoiseReferenceUnavailable`。运行器保留该检测的距离、速度、功率和门限，将其空间估计标为不可用，继续处理其他检测点。不会退回独立白噪声假设。无效索引、错误尺寸、协议改变等配置/实现错误仍中止运行。

自定义节点也可用该异常表达局部数据不足；状态与中文原因必须能序列化。诊断中的 `no_training_cells` 和 `ill_conditioned_reference` 与“估计零源”不同。

需要特别区分：

- **参考均匀性**：训练区应与当前单元具有相同背景空间结构。目标污染、杂波边缘和增益变化可能使计数和测角严重偏离。可显式启用[训练一致性筛选](training-screening.md)，检查内部功率/空间结构差异；筛选通过不能证明与当前单元背景一致。
- **样本数**：`sample_columns` 是参与累积的列数。脉压后的邻距、相邻 Doppler 格、空间平滑子阵都可能相关，它不等于独立样本数。
- **统计分布**：有限样本背景矩阵具有估计误差；代入经典 MDL/AIC 后不再自动满足已知白背景的理论分布，保留 `finite_noise_reference_requires_validation`。
- **空间与时间**：本节点处理空间相关，不消除慢时间相关。跨 CPI 选区已有明确历史协议，仍须验证窗口内平稳性；源数准则的有效独立样本数不能直接由历史列数推定。
- **其他算法**：没有自动改变 CFAR 的虚警率标定，也没有完成同单元多方向点迹分离或概率化关联。

## 4. 文件、工作台与实验

每个谱结果的 `spatial_metadata.covariance.noise_reference` 保存矩阵实/虚部、条件数、选中/排除的训练索引、距离、脉冲或 Doppler 索引、通道、相位、收缩、样本列数和来源身份。失败时保存状态和原因。源数诊断标记特征值单位，界面展示参考及条件数；谱高仍不叫 SNR。

```bash
uv run --extra viz python examples/23_spatial_noise_reference.py
```

默认 8 组各 64 次完整前端采集：PD/FMCW 相关纯噪声、PD/FMCW 双目标、训练区污染、少量训练/快拍、慢时间相关背景和低 SNR。固定 1200 m 单元的计数评估不依赖检测成功；同一观测的两个处理分支使用同样的 CFAR 和关联规则。保存第一份观测与标准运行供工作台重新打开。

- `noise-reference-matrices.png`：训练背景与未参加训练的纯噪声验证单元分别展示；观察白化后是否接近单位阵。用训练矩阵自身白化得到单位阵不能证明泛化正确。
- `noise-reference-angles.png`：普通/广义特征值和自动阶数 MUSIC 对照。观察额外背景方向、真实峰及相位符号；虚线只属于独立评估。两条伪谱各自归一化，仅比较形状与峰位。
- `noise-reference-statistics.png`：固定距离格计数正确率及独立 CPI Wilson 区间。污染、样本不足与低 SNR 的失败继续计入分母。

生成版本、模型、参数、种子、全部计数与处理错误、标准观测、回放配置和分支结果位于 `artifacts/spatial-noise/<实验ID>/`。这组高斯背景实验不代表实测地/海杂波验收。
