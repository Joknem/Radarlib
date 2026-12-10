# 在线有限多假设关联

`MultiHypothesisPlanarTracker` 是当前软件雷达中在线交叉目标关联的第一版节点。它
每次只读取当前 CPI 的检测和自身已经保存的历史，在有限预算内保留多条关联路径，
再把累计代价最低的路径输出为普通 `TrackEstimate`。它可以直接替换配置中的
`PlanarTracker`，不改变 `RadarRun → ProcessingResult → MotionPrior` 数据通路。

## 数据通路和形状

```mermaid
flowchart LR
    D["检测 tuple\nrange/azimuth"] --> Z["xy 量测\n(N,2)"]
    Z --> G["马氏门控\n代价矩阵 (K,N)"]
    G --> H["有限假设\n≤ max_hypotheses"]
    H --> K["Kalman 更新"]
    K --> O["TrackEstimate\n最多 max_tracks 条"]
    O --> S["检查点 / 下一 CPI"]
```

- 输入每个 CPI 是检测对象序列；有效二维量测转换为 `(N,2)`，单位是米。
- 每条假设维护若干 `_Track`，每条航迹状态是 `x=(x,y,vx,vy)`，协方差是 `(4,4)`。
- 关联代价矩阵是 `(K,N)`，不可通过马氏门的元素为无穷大。
- 输出仍是 `tuple[TrackEstimate]`；同一 `RadarRun` 内状态跨 CPI 延续。
- 检查点保存全部候选路径、累计代价、下一 ID 和最后时间，恢复后不重新读取未来数据。

## 代价和路径更新

对第 `i` 条航迹和第 `j` 个检测，节点计算

\[
d_{ij} = (z_j-Hx_i)^T(HP_iH^T+R)^{-1}(z_j-Hx_i)
\]

只有 `d_ij <= gate_chi2` 的配对可进入候选。每条路径还允许航迹漏检，代价增加
`miss_penalty`；未匹配量测在航迹预算未满时可建立新航迹，并增加 `birth_penalty`。
每个父路径只保留最低的 `max_assignment_candidates` 个一对一分配，跨 CPI 再保留
最低的 `max_hypotheses` 条路径。路径间隔

\[
\Delta J = J_2-J_1
\]

小于 `association_ambiguity_margin` 时，只把受影响的航迹标为 `ambiguous`；不会
偷偷选择一条路径并把它写成确定运动先验。精确重合时 `ΔJ=0`，这是物理不可辨识，
不是算法异常。`birth_penalty` 只计算真正写入路径且不超过 `max_tracks` 的新航迹；
超过容量的量测会被丢弃且不伪造出生代价。这是容量边界处理，还不是虚警概率模型，
未知目标数和杂波量测的显式分类仍待后续节点。

## 配置

```toml
[tracking]
kind = "multi_hypothesis"
measurement_std_m = 1.0
acceleration_std_mps2 = 0.2
association_ambiguity_margin = 0.5
confirmation_hits = 2
max_misses = 3
tentative_max_misses = 1
max_hypotheses = 16
max_assignment_candidates = 64
max_tracks = 8
miss_penalty = 2.0
birth_penalty = 10.0
clutter_penalty = 10.0
birth_ratio_db = 6.0
```

`tentative_max_misses` 只约束尚未达到 `confirmation_hits` 的航迹；设置为 `None` 时
沿用 `max_misses`，保持旧配置行为。`kind = "planar"` 或省略时仍使用原有全局最近邻
`PlanarTracker`。路径预算越大，
交叉时保留的备选越多，但每 CPI 的组合枚举和检查点大小也会增加；工作集预算应
把这些状态算入运行计划。`birth_ratio_db` 启用时，只有检测的
`background_ratio_db` 达到门限才允许新生；低于门限的未匹配量测记入
`clutter_count`。`clutter_penalty` 启用后，生成为新航迹和保留为杂波会同时进入有限
路径候选。首次 CPI 仍按同一规则初始化，未配置质量门时保持旧的容量截断行为。

## 图形和运行

```bash
uv run python examples/52_online_mht_crossing.py
```

图中左上比较真值、最近邻和 MHT 的轨迹；右上画最优/次优路径代价间隔，红线是歧义
门；左下画当前歧义航迹数和保留路径数；右下给出输入、输出和独立评分的形状。真值
只进入实验评估，不进入跟踪器。典型输出为观测 `(15,2,2)`、每帧两条
`TrackEstimate`，交叉重合后多个 CPI 保留 `ambiguous`。

`diagnostics()` 返回当前最佳路径的 `birth_count`、`clutter_count`、候选数和路径代价，
可用于工作台和统计图；这些字段是诊断附件，不会混入 `TrackEstimate` 的物理位置。

`birth_ratio_db` 不应长期手工猜测。可以用独立无目标 CPI 的
`background_ratio_db` 样本运行[有限样本标定](birth-threshold-calibration.md)：标定报告给出
门限，另一组独立样本给出验证率、Wilson 区间和单侧上界，再通过
`apply_birth_ratio_calibration()` 生成带门限的空状态 MHT。门限只对声明的背景、训练窗和完整处理链有效；
换这些条件必须重新标定。

## 当前边界

该节点已经是在线因果多假设关联，但仍是有限模型：二维固定坐标系、单站位置量测、
常速度 Kalman、最多 `max_tracks` 条航迹。它还没有完成未知目标数估计、稀疏漏检下
的全局轨迹管理、平台运动补偿、非均匀杂波下的关联概率标定或多传感器融合。在线漏检
矩阵已经加入。显式生命周期配置在当前合成交叉场景中改善了身份切换，但牺牲了漏检时的
位置覆盖；它还没有证明 MHT 在综合指标上优于最近邻。未来仍要在不同 SNR、漏检率、
目标数变化和有限延迟下继续统计，并和离线 `resolve_track_sequence` 分开报告。

## 漏检统计验收

```bash
uv run python examples/53_online_association_statistics.py
```

该实验使用 128 次独立试验、每次 21 帧、同一随机观测分别送入最近邻和有限 MHT，
漏检率为 0%、20%、40%。MHT 分支显式配置两次命中确认、未确认航迹漏检阈值 1（首次
漏检即淘汰）、确认后漏检阈值 3、漏检代价 2 和出生代价 10。当前报告中，20%/40% 漏检时最近邻
身份切换试验比例为 5.47%/14.84%，有限 MHT 为 1.56%/6.25%；对应位置覆盖率为
最近邻 98.81%/92.21%，有限 MHT 97.66%/88.30%。这说明生命周期规则改善了身份保持，
但引入了更多漏检和航迹重生；当前配置仍不能宣称综合性能优于最近邻。结果和配置均
保留在图和 JSON 中，后续要在不同目标密度、SNR 和漏检模型下重新标定。

## 虚警与未知目标数专项

```bash
uv run python examples/54_online_clutter_statistics.py
```

示例在同一观测上比较“所有未匹配量测都可新生”和“`background_ratio_db >= 6 dB`
才可新生”的两条 MHT。输入包含第二目标的出现/消失、15% 目标漏检和每帧平均 2 个
低质量杂波；图中同时报告输出航迹数、显式 `clutter_count`、目标覆盖率和错误航迹数。
64 次试验的平均覆盖率为 95.80%/95.51%（全部新生/质量门控），错误航迹数为
2.91/0.65，平均输出航迹数为 4.33/2.03。质量门控显著减少错误航迹，同时在这组
参数下基本保持覆盖率；这项结果用于标定取舍，不把某一组门限宣称为通用虚警概率模型。

随后可运行 `uv run python examples/55_birth_threshold_calibration.py`，查看标定集与独立验证集的分布、经验生存函数和置信区间。
