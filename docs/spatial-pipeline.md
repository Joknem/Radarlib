# 独立空间处理链：快拍、协方差与测角

空间处理默认有快拍、协方差、测角三个独立替换点，另可配置空间噪声参考、源数估计与角度—Doppler 关联。它们只消费实际观测，不接收 `Scene`、精确信号/噪声或真实目标数。

```mermaid
flowchart LR
  B["复数距离像 M×P×R"] --> D["Doppler：M×D×R"]
  D --> CUT["检测单元 d,r"]
  B --> S["snapshots：选择 Mₛ×K"]
  D --> S
  CUT --> S
  S --> C["covariance：L×L 二阶矩"]
  C --> G["preflight：K、L、源数、加载与阵型能力"]
  G --> A["angle：功率谱 / 伪谱 / 角度候选"]
  S -. "选区、单位、相位、关联状态" .-> Report["结果与工作台诊断"]
  C -. "孔径、加载、特征值" .-> Report
  A --> Report
```

## 1. 选择快拍就是选择观测范围

`SpatialSnapshots.data` 为只读 `complex128 (Mₛ,K)`，列是空间快拍，行是被选通道。它携带通道描述、载频、相位约定、IQ 单位、选区和 `doppler_associated`。只读约束防止普通原地修改，不是恶意插件的内存沙箱。

| SnapshotSelector 模式 | 实际输入 | K | Doppler 关联 |
|---|---|---|---|
| `rdm_cell` | 一个检测距离/频率单元的通道向量 | 1 | 对应该单元 |
| `range_pulses` | 一个距离单元的选定脉冲 | 所选脉冲数 | 未关联；可能含多个速度 |
| `rdm_neighborhood` | 一个距离单元、中心频率格左右指定邻域 | 实际保留的频率格数 | 未关联；可能跨多个速度 |

非周期 TDM 使用 `NonuniformTDMSnapshotSelector` 时，`rdm_cell` 输出按真实事件时间
投影得到的 `(Tx×Rx, 1)` 虚拟通道；`rdm_neighborhood` 输出 `(Tx×Rx, K)` 的相邻
Doppler 选区。`channels` 中的位置是 `tx_position + rx_position`；单元模式的
`doppler_associated=True`，邻域模式明确为 `False`，因此后者只产生角度候选而不直接
写入检测点迹主角度。它必须与 `NonuniformDoppler` 配对；普通 FFT 或固定循环
`TDMDemultiplexer` 不会被隐式替换。

`channel_indices` 选择通道子集，`pulse_indices` 仅适用于 `range_pulses`，索引必须严格递增。`doppler_radius` 仅适用于 `rdm_neighborhood`，边缘截断后记录实际格点，不绕回另一端。无效样本不会被补零充当额外快拍。内置测角仍要求选出的通道构成已标定的 +y ULA。

对于已标定的规则平面阵列，可在同一个选择节点配置
`planar_smoothing_shape=(rows, columns)`。例如 4×4 阵列使用 3×3 子阵时，
每个原始脉冲距离单元会产生 4 个平移子阵，输出快拍从 `(16,K)` 变为
`(9,4K)`；后续协方差仍是普通 `SampleCovariance`，二维测角则消费第一个
3×3 子阵的相对坐标。拼接列不是新的独立试验，选择元数据和源数诊断会保留
原始 K。该选项只接受 `direction_angle` 二维测角，不能与一维 ULA 平滑混用。
完整公式、网格约束和相干双源图见[二维相干源与空间平滑](planar-spatial-smoothing.md)。

K 是列数，**不是有效独立快拍数**。加窗后的相邻 Doppler 格、重叠子阵、相干目标都可能相关，因此诊断中的 `independent_snapshots` 保留未知。TDM 通道尚带时间偏移时，直接使用 `range_pulses` 会被拒绝；应使用已经补偿的 RDM 单元或自行实现同步快拍节点。

运行前会把算法的必要条件提前写入 `preflight`。例如，未设置对角加载的 MVDR
需要有效快拍数 (K) 不小于协方差有效孔径 (L)；默认 `rdm_cell` 只有
`(M,1)` 一个空间快拍，不能在 `M>1` 时直接求逆。此时 `validate` 会保留明确的
`pending_checks`，取得数据后 `preflight(block)` 会在处理前报出“有效快拍数不足”，
而不是让 NumPy 的奇异矩阵异常出现在实际 CPI 中。配置 `diagonal_loading > 0`、
使用 `range_pulses`/历史快拍，或显式空间平滑后，仍需根据实际协方差条件数判断结果；
加载改善数值稳定性，不等于增加独立观测。

## 2. 二阶矩、平滑与加载分别改变什么

默认估计为

\[
\widehat R=\frac{XX^H}{K}.
\]

这里不减慢时间均值，以免删除静止目标。严格说是未中心化的二阶矩；API 保留常见的“空间协方差”称呼。若 IQ 单位为 `sqrt(W)`，矩阵单位为 W；若为归一化复幅度，矩阵就是对应的归一化功率。

`SampleCovariance` 可独立配置：

- **空间平滑**：原阵元数 Mₛ、子阵长度 L，平均 Mₛ−L+1 个连续子阵的二阶矩。它改变有效孔径，需要 ULA；子阵数不计入原始 K。
- **前后向平均**：`(R + J R* J)/2`，J 为反序矩阵；它利用阵列对称性，不声称多采集了一份数据。
- **对角加载**：`R_loaded = R + α trace(R)/L I`。α 无量纲，结果 `loading` 保存实际加入的功率。加载改善数值条件，不能凭空提供更多信号子空间信息。

`CovarianceResult` 包含只读矩阵、原始快拍数、有效阵元数、实际加载量和元数据。构造时检查尺寸、有限值、Hermitian 性和半正定性。诊断保留特征值、选区、平滑子阵数和估计器身份。当前保存轻量诊断和原始/预处理观测；没有默认复制每个检测点的完整快拍与矩阵。

## 3. 算法只消费已经选好的二阶矩

`SpatialAngleEstimator` 接受 `CovarianceResult`，不重新选取脉冲，不重复估计矩阵或施加加载。

可选 [noise_reference](spatial-noise-reference.md) 在协方差后附加同处理级的背景矩阵；MUSIC/Root-MUSIC/ESPRIT 使用广义子空间，ESPRIT 恢复物理阵元基底后再拟合平移关系。训练与原始 IQ 保持分开。

| 算法 | 输出 | 读图方式 |
|---|---|---|
| Bartlett | `aᴴRa/L²` | 同级波束功率 |
| MVDR | `1/(aᴴR⁻¹a)` | 同级自适应空间功率 |
| MUSIC | 噪声子空间伪谱 | 可比较峰位置和谱形；峰高不是功率或 SNR |
| Root-MUSIC / ESPRIT | 角度候选 | 工作台只画角度位置，不虚构谱幅度 |

MUSIC 类源数来自显式整数 `n_sources`，或在 `n_sources="auto"` 时消费独立 [source_count 节点](source-count.md) 的观测估计。显式源数超出秩上界、平滑长度超过选定通道或源数不小于有效阵元数时拒绝配置/处理；自动模式的不足/秩亏状态保留诊断及空候选。维度满足只是必要条件，不能保证有限 SNR 下可辨识。

**默认关联规则**：只有 `doppler_associated=True` 的快拍，单一估计角才能写入检测记录的 `azimuth_deg`。全脉冲或 Doppler 邻域给出的角度放在 `azimuth_candidates_deg`，即使只有一个候选，也保持 `azimuth_deg=None`。可选的独立 `association` 节点现在可以进一步使用当前复数 RDM 单元关联这些候选，只有通过门控才填入主导方位，见 [角度—Doppler 关联](angle-doppler-association.md)。原快拍选区的关联标记保持不变。

## 4. 配置与 Python API

将以下配置放入现有 PD/FMCW 仿真或标准回放配置：

```toml
[plugins.snapshots]
kind = "snapshots"
mode = "range_pulses"

[plugins.covariance]
kind = "covariance"
diagonal_loading = 0.001
forward_backward = true
smoothing_elements = 6

[plugins.angle]
kind = "spatial_angle"
algorithm = "music"
n_sources = 2
```

Python 中使用同一处理器：

```python
from radarforge import RadarProcessor, SampleCovariance, SnapshotSelector, SpatialAngleEstimator

processor = (
    RadarProcessor()
    .with_step("snapshots", SnapshotSelector("range_pulses"))
    .with_step("covariance", SampleCovariance(smoothing_elements=6))
    .with_step("angle", SpatialAngleEstimator("music", n_sources=2))
)
plan = processor.preflight(block)  # 有观测时可检查具体通道和维度
result = processor.process(block)
```

每次运行的三个节点都遵守 `describe/prepare/process/finish`，第三方节点可沿用独占状态和检查点协议。自定义快拍函数返回 `SpatialSnapshots`，自定义协方差函数返回 `CovarianceResult`。矩阵必须对应实际快拍批次，原始 K 必须一致。可选的 [HistorySnapshotSelector](spatial-history.md) 通过每 CPI 一次的观测钩子收集有限历史，并显式记录帧、列和时间；它不延长 Doppler FFT。输入不会因来自内存或回放而改变。

新测角回调显式声明协方差输入：

```python
from radarforge import FunctionStage, angle_from_covariance


def my_angle(covariance, context):
    """示例：复用固定二阶矩进行测角，不改变上游选区。"""
    return angle_from_covariance(
        covariance,
        context["array"],
        context["fc_hz"],
        context["scan_angles_deg"],
        algorithm="mvdr",
        phase_convention=context["phase_convention"],
    )


processor = processor.with_step("angle", FunctionStage(my_angle, input_kind="spatial_covariance"))
```

要让 TOML 导入此节点，可在用户模块中导出上述 `FunctionStage` 实例，然后配置 `angle = "my_package:my_stage"`。旧数组测角回调继续接收 `(M,K)`；同时显式配置协方差节点时，必须改为声明协方差输入，防止新矩阵被默默忽略。

## 5. 检查范围与兼容性

`preflight()` 不调用插件的 `process()`，检查三个空间位置的输入输出声明。`preflight(block)` 进一步检查已知通道、源数、平滑孔径、快拍秩上界及 TDM 同步限制。没有数据时，配置检查返回 `pending_checks`，不会声称已经验证实际采样、标定或矩阵条件。用户自定义选区/矩阵在返回时继续检查类型与尺寸。

旧 `CovarianceAngleEstimator` 和 `kind="angle"` 配置会展开为同一三节点链；显式 `snapshots`、`covariance` 可覆盖它们。默认单元 Bartlett 与旧路径在浮点容差内一致。全距离快拍的角度关联行为按第 3 节修正，历史已保存结果保持原记录。

执行身份增加 `pipeline_version=2`。旧执行身份的运行检查点不能跨版本继续，避免混用改变后的节点和关联语义；标准记录及结果文件仍可读取，可从已保存的原始距离像重放。数据容器 schema 没有改变。

## 6. 复现实验与验收

```bash
uv run examples/14_spatial_pipeline.py
uv run pytest tests/integration/test_spatial_pipeline.py
```

科学图与 JSON 诊断写入被忽略的 `artifacts/spatial-pipeline/`。实验经过完整 PD 接收与距离处理：10 GHz、2 MHz 带宽、8 MHz 采样、8 通道、64 脉冲、同为 300 m 的 −20°/+30° 两目标。设置不同速度使其 Doppler 分开，噪声采用固定归一化参考功率 1、输入 SNR 15 dB、种子 2718。

读图时依次观察：RDM 中两个速度峰 → 每个峰的通道相位斜率 → 单元 Bartlett 与全脉冲 MUSIC 的角度 → 两种选区的特征值。若相位斜率方向不符，先查混频约定和通道顺序；若多源谱退化，先查 K、孔径、相关性和源数，不先提高绘图分辨率。

自动化验收覆盖 PD/FMCW 相位约定、二阶矩解析值、平滑与加载、旧新接口一致、未选通道无效样本、外部协方差实际影响结果、内存/回放等价、契约提前失败和角度关联语义。
