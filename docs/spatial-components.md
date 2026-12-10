# 同一距离—速度单元的多方向点迹

`SpatialCellResolver` 是可替换的 `association` 节点。它在同一个复数 RDM 单元内联合拟合上游角度候选，将通过检查的多个方向输出为独立 `Detection`。距离、Doppler 和检测掩码保持原来的单元坐标，点迹各自携带方位、候选索引及拟合分量功率。

已有 `AngleDopplerAssociator` 继续只选择一个主导方向；新节点显式启用，默认处理流程不变。两个节点都不读取 Scene、目标真值、纯信号或纯噪声。

本文公式描述默认无权重模型。相关背景下可显式配置 `ComponentBackground`，用相同 RDM 级的观测训练区共同白化数据与导向；物理系数单位保持不变。该选项、背景不可用行为和独立门限实验见[观测加权分量](weighted-components.md)。

## 1. 从一个单元到多个点迹

```mermaid
flowchart LR
    B["距离像 M×P×R"] --> S["快拍、协方差、测角"]
    S --> T["K 个候选方向"]
    B --> D["复数 RDM M×D×R"]
    D --> C["CFAR / 凝聚：父单元 d,r"]
    C --> Z["实际通道向量 z，形状 M"]
    T --> F["联合空间拟合 + 分量检查"]
    Z --> F
    F --> A["通过两个方向：两条点迹，共用 d,r"]
    F --> U["证据不足：保留父检测，方位缺失"]
    A --> V["工作台 / 保存 / 可选平面跟踪"]
```

两个目标同在 750 m、径向速度同为 +10 m/s，但方位为 −20°/+30°，其回波可能落在同一个距离—速度格。MUSIC 的两个候选峰本身不足以证明当前 Doppler 单元同时包含两个方向；本节点读取该格的复数通道向量继续检查。

相干双目标在普通时间协方差中可能只有一个显著特征值。示例使用 ULA 空间平滑和前后向平均得到角度候选，随后在原通道孔径上联合拟合。节点不会凭空补出上游未返回的方向；源数少估仍可能漏点。

工作台中的通道相位可能偏离单目标的线性斜坡，因为所选单元是两个空间指数的复数叠加。应结合角度谱和联合残差检查，不能用单个相位斜率代替多方向拟合。

分解发生在 CFAR 之后。若两个目标在指定检测通道上相消而未形成父检测，本节点不会重新执行检测；需要多通道功率积累的任务应显式选择相应检测器，并按其背景统计校验门限。

## 2. 公式、单位与门限

设所选 ULA 有 M 个阵元，候选为 K 个角度，要求 K<M。通道向量和导向矩阵分别为：

\[
z=\mathrm{RDM}[:,d,r],\quad
A=[a(\theta_1),\ldots,a(\theta_K)],\quad
\widehat s=\arg\min_s\|z-As\|_2^2.
\]

接收相位约定使用正空间指数，FMCW 共轭约定使用相反符号。阵元响应模长为 1，系数功率 \(p_k=|\widehat s_k|^2\) 因此与该级 IQ 平方同单位；物理模式是该级输入等效功率，归一化模式是归一化幅度平方。

联合拟合使用最小二乘，噪声增益用 SVD 计算，不显式形成正规方程再求逆。[NumPy 最小二乘](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)、[SVD 接口](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)分别提供解、秩/奇异值与酉分解。

残差 \(e=z-A\widehat s\)，复残差维数 \(q=M-K\)。在候选预先固定、空间白背景的模型下，采用：

\[
\widehat\sigma^2=\max\left(\frac{\|e\|^2}{q},\epsilon\frac{\|z\|^2}{M}\right),\qquad
v_k=\widehat\sigma^2\left[(A^HA)^{-1}\right]_{kk},\qquad
g_k=10\log_{10}\frac{p_k}{v_k}.
\]

\(\epsilon\) 为 float64 机器精度，数值下限避免无噪声算例除零；它不是接收机噪声功率。`residual_degrees_of_freedom` 保存 q，表示复维数，实维数为 2q。SVD 为 \(A=U\Sigma V^H\) 时，逆 Gram 对角元等于 \(\sum_j |V_{kj}|^2/\sigma_j^2\)。

| 检查 | 默认值 | 作用 |
|---|---|---|
| 阵列歧义、候选秩 | 间距不大于半波长；排除端射歧义、欠定及重复方向 | 拒绝不可唯一解释的空间模型 |
| 条件数 | `max_condition=30` | 防止近共线候选的系数分解过度敏感 |
| 整体残差比例 | `max_residual_fraction=0.2` | 候选集合应能解释当前实际通道向量 |
| 分量残差比 | `min_component_ratio_db=10` | 每个输出方向具有足够的拟合贡献 |
| 相对动态范围 | `max_dynamic_range_db=30` | 要求分量功率距最强分量不超过 30 dB，可显式调整 |

多个通过检查的方向按方位从小到大输出，候选枚举顺序不决定点迹次序。零系数、数值余量和低于门限的候选仍保留在诊断中，但不生成独立点迹。

**分量残差比不是标定 SNR，也不是给定 Pfa 或关联概率。** 候选通常来自同一批观测，残差会受角度估计、遗漏目标、通道失配及背景相关性影响。当前使用未加权空间拟合；前序测角启用了预白化，也不表示本节点自动使用同一个噪声矩阵。相关背景的加权分解与概率标定属于后续工作。

## 3. 使用配置和 API

完整工作台/CLI 示例为 `examples/configs/pd_components.toml`：

```bash
uv run radarforge validate examples/configs/pd_components.toml
uv run radarforge run examples/configs/pd_components.toml --output artifacts/two-directions
uv run radarforge serve
```

工作台加载该 TOML 后运行。检测列表会出现两个方位不同、父单元相同的点迹；点击任意一行，查看共同角度谱、绿色输出标记及分量诊断。角度谱仍按原算法单位显示，绿色标记不将 MUSIC 伪谱变成物理功率。

在已有独立空间处理配置中加入：

```toml
[plugins.association]
kind = "spatial_components"
min_component_ratio_db = 10.0
max_dynamic_range_db = 30.0
max_residual_fraction = 0.2
max_condition = 30.0
```

Python 替换与独立数值入口：

```python
from radarforge import SpatialCellResolver, resolve_spatial_components

processor = processor.with_step("association", SpatialCellResolver())
result = processor.process(block)

# sample: (M,) 复数观测；candidates 由上游测角给出。
fit = resolve_spatial_components(sample, array, fc_hz, candidates)
angles = fit.describe()["resolved_angles_deg"]
```

算法假设本 CPI 内候选方向近似不变，阵列为已标定 ULA。通道子集与上游快拍一致；TDM 存在通道时刻偏移时，必须先完成 Doppler 时间补偿。历史快拍产生的候选也要通过当前单元拟合，不能直接把旧方向都输出。

## 4. 点迹协议和下游职责

`Detection` 新增三个可选字段；旧结果没有这些字段时仍可读取。

| 字段 | 语义 |
|---|---|
| `component_index` | 上游 `azimuth_candidates_deg` 的索引，不是全局目标 ID |
| `component_power` | 联合拟合系数模方，单位为本级 IQ 平方 |
| `component_ratio_db` | 上述分量残差比，仅作诊断 |
| 原 `power/threshold_power/background_ratio_db` | 父检测单元的统计量、门限和背景比，分裂后仍保留原值 |
| 原 `doppler_bin/range_bin` | 父单元坐标；同一 CPI 内可由多个点迹共享 |

同一父单元的功率列会重复，这是追踪检测证据所需，不能把这些列相加作为目标总功率。拟合分量之间也存在相干交叉项，\(\sum_k p_k\) 不等于原单元的相干总功率。原始 CFAR 掩码、门限和复数 RDM 均不改变。

`max_detections` 继续限制进入测角的父单元数量；启用本节点后，输出点迹数可以更大，每个单元最多 K<M 条。`angle_spectra` 仍与点迹逐项对应，同父点迹共享同一个谱对象；文件当前逐点保存谱与诊断，资源规划已计入增加的产品费用。

`AngleAssociation` 保留完整候选、系数功率、残差、条件数，新增 `component_indices`、`component_noise_power`、`component_ratio_db` 和残差维数。`resolved_multiple` 至少需要两个有证据的索引；单个通过者仍为 `associated`；全部分量未通过为 `no_supported_components`。模型不符、病态、栅瓣及缺失信息保留原状态和无方位父检测。

外部 association 插件可返回同一协议，但必须保留上游候选集合，并为输出分量提供统计证据。正常运行不向插件传递目标真值。跟踪器接收各独立方位量测，未赋角父检测不进入平面投影；当前基础跟踪仍采用自身的显式量测误差模型，不把分量比转换成关联概率。

## 5. 可视化、统计与验收

```bash
uv run --extra viz python examples/30_spatial_components.py --trials 32
uv run pytest tests/theory/test_spatial_components.py tests/integration/test_component_pipeline.py
```

实验每场景 32 次独立 CPI，共 256 次完整仿真；每次只生成一份 IQ 给旧单方向与新多方向分支。首组保存实际距离像、两套运行产品和 `replay.json`，可在工作台重开对照。示例 PD 距离像/RDM 为 `(8,32,223)`，FMCW 为 `(8,32,40)`。

本机实验 `artifacts/spatial-components/e526a0bca870/`：

| 场景 | 新节点完整正确点迹 | 单元多方向输出 |
|---|---|---|
| PD / FMCW 同距同速相干双目标 | 各 32/32 | 各 32/32 |
| PD 弱目标功率低 20 dB | 32/32 | 32/32 |
| PD 近角 −2°/+2° | 32/32 | 32/32 |
| PD 输入参考 SNR −25 dB | 8/32 | 15/32 |
| 单目标，算法假设双源 | 32/32 | 0/32 |
| 双目标，算法假设单源 | 0/32 | 0/32 |
| 纯噪声，算法假设双源 | 无赋角输出 32/32 | 0/32 |

除低 SNR 场景外，固定输入参考 SNR 为 20 dB；它不等于匹配滤波和 Doppler 后的 SNR。主目标在 750 m、+10 m/s，双目标通常为 −20°/+30°；复系数为 1 和 j，属于相干源。近角与强弱场景在给定高处理增益和网格条件下通过，不据此宣称一般角分辨率。

评分门限预先固定为距离 50 m、速度 6 m/s、角度 2°，一对一匹配；所有真目标都匹配且没有多余赋角点才算完整正确。漏检、未赋角、误配都计入任务失败；纯噪声以不输出赋角点为成功。执行异常另列，不能计为“无误分裂”。0/32 的误分裂观测对应 95% Wilson 上界约 10.7%，不是零概率或每单元 CFAR 虚警率。

| 图形 | 观察内容与预期 | 异常时先检查 |
|---|---|---|
| `components.png` 左列 | 空间平滑 MUSIC 候选与通过检查的方向一致 | 源数、平滑孔径、阵列相位与标定 |
| 中列 | 同一父单元中两个近等强拟合分量；残差比另标 | 联合拟合、条件数、噪声尺度、功率单位 |
| 右列 | 两个方位点迹投影到不同位置，真值只作评估 | 角度与速度关联、父单元坐标、几何约定 |
| `boundaries.png` | 正确点迹比例与多方向输出比例分开；低 SNR 下两者明显不同 | 漏检分母、候选遗漏、误分裂和门限选择 |

理论测试采用独立解析空间指数、正交残差和固定候选白噪声模型；集成覆盖 PD/FMCW、强弱目标、同插件跨来源、文件诊断、子阵/TDM 检查、资源预算、两条航迹及检查点恢复。真实浏览器验证两行点迹和分量显示。相关背景的可靠门限、二维测角与更一般多目标统计继续推进。
