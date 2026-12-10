# 观测背景加权的空间分量与独立门限实验

`SpatialCellResolver` 和 `DirectionCellResolver` 可以显式配置 `ComponentBackground`，用当前 RDM 层的观测背景加权联合拟合。它们保持同一父检测的距离、Doppler、门限和功率，只改变方向分量的拟合与筛选。默认无背景参数时保留原来的白背景残差判据与节点身份。

rc3 后续源码增加可选[几何前后向平均](structured-background.md)，可与邻频训练共同使用。它保留完整孔径并按真实坐标配对，需要显式的背景对称假设；仍须分别重新标定和验证完整点迹结果。

## 为什么要把背景参考分开

空间相关噪声可能沿某个阵列方向形成很强的共同分量。普通最小二乘把所有通道方向等同看待，可能把该噪声方向拟合成目标，再把剩余的小残差误当作很低的噪声，从而产生很高的分量比。

测角快拍可能来自 `range_pulses`，其背景是脉压后的慢时间样本；分量分解使用 `rdm[:,d,r]`，背景已经经过慢时间加窗、FFT 和可能的 TDM 相位补偿。两者不能无条件混用。这里独立选择同一 Doppler 层的训练距离格，不读取上游可能经过空间平滑、历史合并或不同频率范围的参考。

```mermaid
flowchart LR
    RP["距离像 M×P×R"] --> SA["快拍、背景参考、协方差与测角"]
    SA --> A["候选导向 A：M×K"]
    RP --> D["复数 RDM：M×D×R"]
    D --> Z["父检测向量 z：M"]
    D --> T["当前 d 的训练距离格；排除 r 附近保护区"]
    T --> N["观测背景 N：M×M"]
    N --> W["Cholesky 共同白化 z 和 A"]
    Z --> W
    A --> W
    W --> F["联合拟合、残差尺度、分量门限"]
    F --> O["多个点迹 / 单点迹 / 保留未赋角父检测"]
```

权重只能改善已有候选的拟合，不能恢复上游遗漏的方向。完整相关背景实验同时给测角提供适合其快拍范围的观测参考；另保留关闭候选预白化的失败场景。

## 公式与单位

设实际通道向量为 z，候选导向矩阵为 A，背景形状矩阵为 N。先以 N 的最大元素幅度归一化，保持数值尺度，再做 `N₀=LLᴴ`：

\[
z_w=L^{-1}z,\qquad A_w=L^{-1}A,\qquad
\widehat s=\arg\min_s\|z_w-A_ws\|^2.
\]

样本和导向必须使用同一个变换。只白化数据会改变阵列物理响应，造成错误的功率和角度。实现用三角方程求解与 SVD，不显式求逆；公共背景尺度消去，因此 N 乘任意正数不改变最终拟合。相关数值接口见 [SciPy Cholesky](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cholesky.html)、[三角求解](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_triangular.html)，加权拟合的基本依据见 [NIST 加权最小二乘](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd432.htm)。

令 `q=M-K`，白化残差 `e_w=z_w-A_w ŝ`，仍由残差估计整体尺度：

\[
\widehat\sigma_w^2=\max\left(\frac{\|e_w\|^2}{q},\epsilon\frac{\|z_w\|^2}{M}\right),\quad
v_k=\widehat\sigma_w^2[(A_w^HA_w)^{-1}]_{kk},\quad
g_k=10\log_{10}(|\widehat s_k|^2/v_k).
\]

`coefficient_power` 和 `component_noise_power` 都保持原 RDM IQ 的平方单位。`residual_fraction` 与 `condition_number` 在白化度量下计算，工作台明确标为“白化残差”。`component_ratio_db` 是残差尺度比，不等于真实 SNR 或目标概率。

只有在候选**预先固定**、背景形状已知、复高斯独立观测且仅含噪声的理论条件下，单分量线性比 T 满足 `P(T>t)=(1+t/q)^(-q)`，即 F(2,2q) 的尾概率。本项目用独立解析构造与 3000 次采样验证该边界；CFAR 选点、观测选角、有限训练协方差和模型失配都会改变统计分布，生产节点不把这个公式标成通用 Pfa。

## 配置与公开 API

在已有多方向节点下加入背景参数：

```toml
[plugins.association]
kind = "spatial_components" # 二维使用 direction_components
min_component_ratio_db = 10.0
max_dynamic_range_db = 30.0
max_residual_fraction = 0.2
max_condition = 30.0

[plugins.association.background]
range_indices = [128, 132, 136, 140, 144, 148, 152, 156, 159]
guard_bins = 4
doppler_half_width = 0
min_training_cells = 8
shrinkage = 0.05
```

这组索引对应本文 PD 示例，其他采集必须根据实际距离轴重新选择。完整输入、角度与分量节点示例由 `examples/33_weighted_components.py` 保存成 JSON，可直接在工作台载入重放。

完整示范配置为 [pd_weighted_components.toml](../examples/configs/pd_weighted_components.toml)。工作台加载该文件即可运行；CLI 使用 `uv run radarforge run examples/configs/pd_weighted_components.toml --output artifacts/weighted-demo`。示范的 10 dB 门限用于观察行为，独立标定产生的四分支配置随下面的统计实验保存。

Python 入口：

```python
from radarforge import ComponentBackground, SpatialCellResolver

background = ComponentBackground(tuple(range(128, 160)), guard_bins=4, shrinkage=0.05)
node = SpatialCellResolver(background=background)
# processor.with_step("association", node) 接入同一内存/文件处理器。
```

纯函数 `resolve_spatial_components(..., noise_covariance=N)` 接受同一 RDM 级、相同通道顺序的背景矩阵。使用者负责提供正确参考；此入口不自动读取 Scene、真实噪声或目标数。

参数边界：

- 默认只使用当前 Doppler 单元。`doppler_half_width>0` 显式纳入邻频格，边界会截到实际轴范围；这增加“邻频背景可代表 CUT”的假设，不代表新增独立样本。
- 保护区围绕当前距离格，实际通道为测角选定的完整物理/虚拟通道；不会把上游缩短的平滑子阵当作完整孔径背景。
- 实际保留训练格至少为 `max(M+1,min_training_cells)`，矩阵须正定且条件数通过检查。此格数约束不等同于独立样本数。
- `shrinkage` 明确向白背景收缩。可选 `screening` 复用 `TrainingScreen`，至少需要三个每格快拍；默认单 Doppler 格不满足筛选样本数时会报告不可用。不能为了通过检查将一个快拍复制多次。
- 参考不足、奇异或筛选失败时，返回 `background_unavailable`，保留父 CFAR 检测和候选，方位/俯仰缺失。配置索引越界等错误在预检查直接拒绝。
- TDM 仍要求先完成通道时间补偿。加入邻频时，必须检查补偿后基底中的背景是否仍可共用。

## 结果与工作台

关联诊断新增可选 `background_metadata`：包含白化度量、形状归一化功率、条件数、参考矩阵、实际距离/Doppler 索引、通道、相位、训练数量和配置。它随已有角度产品保存；旧无权重结果不添加该字段，结果 schema 不变。

工作台显示“当前 Doppler 层、训练距离格数”和白化残差，详细参考可从空间诊断展开。相同输入分支的复数 RDM、CFAR 门限及原检测掩码必须完全相同；方向点迹及残差比可以不同。MUSIC 伪谱与拟合系数功率继续使用不同标签。

额外参考、Cholesky 工作区、筛选矩阵与逐点诊断纳入工作数据预算，见[资源文档](resources.md)。公共步骤和来源接口保持不变；外部插件可以封装同一节点处理内存与标准回放。

## 独立标定、验证与图形

```bash
uv run --extra viz examples/33_weighted_components.py --calibration-trials 128 --trials 128
```

程序先用 PD/FMCW 各自单目标的独立标定集，选取“每 CPI 额外赋角点迹”的 95% 经验分位门限，再使用不同具名种子的验证集。四条分支比较：无权重/10 dB、加权/10 dB、无权重/标定、加权/标定。标定结果先落盘，不看验证结果再调整门限；该实验不承诺跨场景 5% 错误率。

后续源码的示例 35 在此基线上加入[有限样本置信界、逐场景联合标定和配置绑定](component-calibration.md)。本节旧实验及原始失败数据继续保留，不用新方法的结果改写旧实验结论。

验证覆盖单目标、相干双目标、慢时间相关、训练区有额外目标、训练不足、纯噪声、低参考输入 SNR 和候选未预白化。每 CPI 最多保留四个父检测，完整掩码仍保存，截断情况单独计数。评分以距离 50 m、速度 6 m/s、方位 2° 的预先固定门限做一对一匹配；漏检、错配、额外赋角、参考不可用及程序异常保留在报告中。

- `statistics.png`：比较完整正确率和每 CPI 额外赋角率，显示 Wilson 95% 区间。低误输出但高漏检不代表整体改善。
- `background.png`：观察观测背景的空间相关幅相，以及同一候选在两种度量下的分量比。高相关方向被降权是否合理，要结合训练区与 CUT 的背景匹配判断。
- `summary.json`、`calibration.json`：保留种子、配置、逐次结果和失败分母；首份观测的四个分支均保存并换块长回放。

若纯噪声或污染场景仍产生高比值，先检查候选/检测的数据选择偏差和背景选区，再检查协方差条件数、收缩与门限。加权不能消除整区共同污染、近角病态、上游漏候选或空间模型失配。

## 2026-10-26 本机统计结果

`0.2.0rc2` 的正式产物位于 `artifacts/weighted-components/6d2bd2d34010/`。PD/FMCW 各 128 次独立标定，十类场景各 128 次验证，共 1536 次完整采集，程序异常为零。每类首份观测均以不同传输块长度重放，四条分支的 RDM、CFAR 掩码与门限不变，直连与回放点迹一致。

单目标标定得到无权重/加权门限：PD 为 31.840 / 16.306 dB，FMCW 为 31.592 / 17.538 dB。以下两种方法都使用各自标定门限，不把统一 10 dB 与标定结果混作同条件比较。

| 验证场景 | 无权重完整正确 | 加权完整正确 | 加权出现额外赋角 |
|---|---:|---:|---:|
| PD 单目标 | 32/128 | 112/128 | 12/128 |
| FMCW 单目标 | 33/128 | 112/128 | 6/128 |
| PD 相干双目标 | 0/128 | 115/128 | 13/128 |
| FMCW 相干双目标 | 1/128 | 121/128 | 7/128 |
| PD 慢时间相关 | 0/128 | 118/128 | 9/128 |
| PD 训练区有目标 | 2/128 | 111/128 | 17/128 |
| PD 训练不足 | 2/128 | 0/128 | 0/128 |
| PD 纯噪声 | 114/128 | 110/128 | 18/128 |
| FMCW 低参考 SNR | 0/128 | 0/128 | 1/128 |
| PD 候选未预白化 | 0/128 | 0/128 | 14/128 |

PD/FMCW 双目标完整正确率为 89.84% / 94.53%，Wilson 95% 区间分别为 `[83.40%,93.97%]` / `[89.14%,97.33%]`。这体现加权模型在本组相关背景中的收益，同时留下明确边界：

- PD 单目标额外赋角率 9.38%，95% 区间 `[5.44%,15.67%]`；本次验证未支持所期待的 5% 水平。128 次标定的经验分位有有限样本误差，不能当作概率保证。
- 纯噪声额外赋角率 14.06%，区间 `[9.08%,21.14%]`。单目标标定门限不能直接迁移为纯噪声或其他场景的虚警控制。
- 训练不足 128/128 次报告背景不可用。额外赋角为零来自拒绝赋角，完整正确同样为零。
- 低 SNR 和未预白化候选均未完整恢复双目标。后级加权不能补回缺失父检测或候选；首份未预白化观测的主单元候选为 −16°/−1.5°，偏离目标 −20°/+30°。
- 所有结论都针对最多四个父检测的配置。多数 PD CPI 发生记录截断，具体次数随 JSON 保存；这里没有测量无限输出列表的错误率。

实验开发期间发现 `slow` 被子字符串规则误当成 `low`，使慢时间相关组的 SNR 意外降至 −35 dB。已改为完整场景名匹配，新增配置回归并完整重跑；其余九类的汇总逐项不变。错误试跑不作为验收依据，校正记录保留在 `experiment-audit.json`。
