# 从观测估计源数：MDL、AIC 与自动测角

`source_count` 是协方差之后、测角之前的可替换节点。它读取实际观测的二阶矩，输出可辨识信号子空间维数及诊断。仿真、标准回放和未来设备适配均使用这个接口；场景目标数、纯信号和精确噪声不进入算法。

```mermaid
flowchart LR
  X["快拍 X：M×N"] --> C["二阶矩 R：L×L"]
  C --> K["source_count：特征值 → MDL/AIC → 阶数"]
  C --> A["angle：MUSIC / Root-MUSIC / ESPRIT / MVDR"]
  K --> A
  A --> J["候选角 → 可选角度—Doppler 关联"]
  K --> V["评分、状态、假设 → 文件与工作台"]
```

这里 M 是实际选定通道数，N 是快拍列数，L 是协方差的有效孔径；不平滑时 L=M。

## 1. 估计的数量是什么

独立白背景模型下，空间二阶矩可写成 `R=A Rs Aᴴ+σ²I`。有用信号子空间的维数取决于阵列响应和源协方差的秩；它不一定等于物理目标数。两个同速、相位关系固定的目标可能只形成一维；弱目标也可能淹没在噪声特征值波动中。

本实现采用 Wax–Kailath 的复数据 MDL/AIC 准则。降序特征值为 λ₁…λL，对每个候选阶数 k，把末尾 L−k 个值作为噪声部分，计算其算术均值 aₖ 和几何均值 gₖ：

\[
\ell_k=N_{used}(L-k)\log(a_k/g_k),
\quad \operatorname{MDL}(k)=\ell_k+\tfrac12 k(2L-k)\log N_{used},
\quad \operatorname{AIC}(k)=2\ell_k+2k(2L-k).
\]

选择评分最小的 k。第一项衡量尾部特征值偏离等功率的程度，第二项惩罚复杂度。采用自然对数；评分及评分差都不是概率或 SNR。实现使用对数均值，避免直接连乘特征值；先扣除协方差节点声明的标量对角加载，防止把数值正则化当作采集噪声。

公式来源：[Wax 与 Kailath，1985](https://doi.org/10.1109/TASSP.1985.1164557)。有限快拍、秩亏及弱信号的可辨识限制可参阅 [Nadakuditi 与 Edelman，2008，第 II 节](https://math.mit.edu/~edelman/publications/sample_eigenvalue.pdf)。本实现没有实现该文提出的新估计器。

## 2. 使用方式

在现有仿真或回放配置中加入：

```toml
[plugins.snapshots]
kind = "snapshots"
mode = "range_pulses"

[plugins.source_count]
kind = "source_count"
method = "mdl"
assume_iid_white = false

[plugins.angle]
kind = "spatial_angle"
algorithm = "music"
n_sources = "auto"

[plugins.association]
kind = "angle_doppler_association"
```

`root_music`、`esprit` 和 `mvdr` 也接受自动阶数；MVDR 中它用于候选峰个数。Bartlett 不使用阶数，保持原有入口。已有整数 `n_sources` 行为不变。内置自动测角与 `source_count` 必须同时配置，避免估计被默默忽略。

完整可运行的独立 API 示例：

```python
import numpy as np
from radarforge import estimate_covariance, estimate_source_count

rng = np.random.default_rng(2026)
# 8 通道 × 256 个独立复白噪声快拍；纯噪声也允许估计为 0。
x = (rng.normal(size=(8, 256)) + 1j * rng.normal(size=(8, 256))) / np.sqrt(2)
estimate = estimate_source_count(estimate_covariance(x), assume_iid_white=True)
print(estimate.n_sources, estimate.status, estimate.describe())
```

`estimate_source_count(covariance, *, method="mdl", max_sources=None, sample_count=None, assume_iid_white=False)`：

| 参数 | 含义 |
|---|---|
| `max_sources` | 0…L−1，默认 L−1；这是搜索上限，不是真实目标数 |
| `sample_count` | 用户提供的有效样本数，1…原始 N；默认使用 N；不能乘上重叠子阵数 |
| `assume_iid_white` | 调用者是否声明独立快拍、复高斯白背景等模型条件；不是自动检验结果 |

源数节点类为 `SourceCountEstimator`，参数与数值函数相同。它遵守 `prepare/process/finish` 生命周期。外部纯函数 `(covariance, context)` 返回 `SourceCountEstimate`，通过 `processor.with_step("source_count", fn)` 注册；自定义测角节点从 `context["source_count"]` 读取，仍只消费实际观测。

## 3. 缺失、零源和不可靠条件如何表现

| 状态 | 返回阶数 | 下游行为 |
|---|---|---|
| `estimated` | 含 0 的非负整数 | 大于零时测角；零源时不产生角度候选 |
| `upper_bound_selected` | 搜索上限 | 使用该阶数，同时标记触及上限，不能据此排除更多源 |
| `insufficient_snapshots` | `None` | 有效 N 小于 L；不强行把单个 RDM 向量当成充分统计 |
| `singular_covariance` | `None` | 无噪声秩亏或条件数超出数值分辨范围；不凭空补白噪声底 |
| `no_energy` | `None` | 没有可用能量，不等同于经过统计推断得到零源 |

零源/未知都保留原有检测、门限和 RDM，只留下空角度结果及原因。关联节点收到空候选后返回 `no_candidates`，不会编造一个方向。`angle_spectra[i].spatial_metadata["source_count"]` 保存降序特征值、完整评分、候选阶数、原始/使用样本数和警告；工作台显示计数与模型状态，展开诊断可以查看全部数值。

默认 `assume_iid_white=False`，因为普通软件雷达输入不能自动证明模型成立。确定性脉冲回波、相干源、空间平滑、前后向平均、Doppler 邻域及接收相关噪声都需要专项验证。平滑和前后向平均始终保留警告；二者不增加原始 N。二维平面空间平滑会在快拍选择元数据中记录 `original_snapshot_columns`，源数估计使用该原始列数作为有效样本数，并额外警告拼接列不是独立数据。显式给出有效样本数也只是工程近似，不使相关样本变成独立 Wishart 样本。

可选 [noise_reference 节点](spatial-noise-reference.md) 现在可附加观测背景矩阵，源数估计使用广义特征值，`eigenvalue_unit="noise_reference_ratio"`；默认没有参考时仍为 `"input_power"`。有限参考的不确定性另行标记，不自动完成相关性检验。强相关纯噪声可以具有与“信号＋白噪声”相同的二阶矩，单靠目标单元仍无法区分。参考区均匀性、跨 CPI 选区与自适应模型选择需要继续验证，不能从仿真真值中补答案。

可选[历史快拍节点](spatial-history.md) 已提供固定网格的跨 CPI 选区。源数结果保留 `historical_stationarity_requires_validation`，表示过去与当前的方向/背景平稳性需独立验证；增大列数不会自动满足独立白背景假设。窗口中的目标转向还可能被解释成更高空间秩。

## 4. 完整仿真与读图

```bash
uv run --extra viz python examples/22_source_count.py
```

默认 8 组 × 64 次独立完整前端采集：PD 零/单/双目标、FMCW 双目标、PD 相干双目标、空间平滑、低 SNR 和强空间相关纯噪声。统一使用 10 GHz、2 MHz、8 通道、64 脉冲、固定 1200 m 评估距离格。模型参数、每次种子、全部失败、版本和完成标记写入 `artifacts/source-count/<实验ID>/`。

固定距离格的源数评估不以检测成功为条件；MDL/AIC 读取同一协方差。真实目标数只用于生成及最终评分。另行统计完整处理链的角度关联成功率。相干双目标被估计为一维时，物理目标计数仍记为漏估，不用改变真值改善分数。

- `eigenvalues-criteria.png`：比较异速双目标、相干双目标和平滑结果。观察特征值台阶及准则最小点；异常先查相干秩、孔径、加载和 SNR。
- `source-count-statistics.png`：每组独立 CPI 的计数分布。低 SNR 下的漏估、相关纯噪声下的多估均保留；异常先检查模型条件，再检查数值实现。
- 每组 `mdl/`、`aic/`：同一份实际观测的标准运行产品，可在工作台登记比较。`observations/` 与 `replay.json` 支持重开；算法分支不得改变复数 RDM 或检测门限。

图中“源数正确”与“角度正确”“关联正确”分别统计。任何一项通过都不能替代其他任务的验收。
