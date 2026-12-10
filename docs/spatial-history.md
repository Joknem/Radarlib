# 跨 CPI 空间快拍：有限历史、状态恢复与运动代价

`HistorySnapshotSelector` 在显式距离选区内保存多个 CPI 的实际复数观测，供空间协方差、源数与测角节点使用。内存源、仿真源和标准回放共用该节点。默认处理链仍只使用当前 CPI，历史积累需要显式配置。

它解决的是“用于空间统计的样本太少”。Doppler FFT 仍在当前 CPI 内执行；积累四个 CPI 的空间快拍，不会把速度分辨率提高四倍。

## 1. 数据通路与公式

```mermaid
flowchart LR
    B["当前距离像 M×P×R"] --> D["当前 Doppler FFT：M×P×R"]
    B --> H["每 CPI 一次 observe：保留有限 ROI 历史"]
    D --> H
    D --> F["当前检测 d,r"]
    H --> S["process：只读选择历史列 Mₛ×K"]
    F --> S
    S --> C["二阶矩 / 可选背景参考 / 源数"]
    C --> A["空间角度候选"]
    A --> J["与当前复数 RDM 单元关联"]
    D --> J
```

一个固定距离格上，第 h 个 CPI 提供 `X_h`，形状为 `(Mₛ,K_h)`。拼接后：

\[
X=[X_1,\ldots,X_H],\qquad
\widehat R=\frac{XX^H}{K}
=\frac{\sum_h X_hX_h^H}{\sum_h K_h},\quad K=\sum_h K_h.
\]

每列权重相同；各 CPI 列数不同时，不能直接等权平均它们各自归一化的矩阵。不减样本均值，静止目标也保留在二阶矩中。IQ 为 `sqrt(W)` 时，矩阵单位为 W。

每个 CPI 的共同相位 `exp(jφ_h)` 会在 `X_h X_hᴴ` 中抵消，因此该操作不是跨 CPI 的长时间相干 FFT。通道之间的相对相位、幅度标定和坐标仍须一致。目标方向、距离格内组成或背景随时间变化时，矩阵混合了多个时刻的空间状态。

| mode | 每 CPI 选什么 | H 帧均有效时的列数 K |
|---|---|---|
| `range_pulses` | 固定距离格、指定脉冲的通道向量 | `H × 所选脉冲数` |
| `rdm_cell` | 固定距离格、当前检测的同一 Doppler 索引 | H |
| `rdm_neighborhood` | 同一距离格、当前检测频率附近的实际格点 | `H × 实际邻域格数`，边缘截断 |

例如 8 通道、每 CPI 16 脉冲、最多 4 CPI，`range_pulses` 可从 `(8,16)` 增至 `(8,64)`。**64 是观测列数，不是已证明独立的样本数。** 相邻频率格、相关噪声和重叠历史均可能相关；MDL/AIC 另保留 `historical_stationarity_requires_validation` 警告。

## 2. 配置与 API

下面配置加入已有仿真或回放配置，距离索引须按实际距离轴选择。`[run]` 的 CPI 长度与 `[source]` 的传输块大小是两件事。

```toml
[run]
cpi_pulses = 16

[plugins.snapshots]
kind = "history_snapshots"
mode = "range_pulses"
range_indices = [90, 91, 92, 93, 94, 95, 96, 97]
history_cpis = 4
min_cpis = 2
max_age_s = 0.1
discontinuity = "reset"

[plugins.angle]
kind = "spatial_angle"
algorithm = "music"
n_sources = 1

[plugins.association]
kind = "angle_doppler_association"
```

`n_sources=1` 是用户明确设置的模型假设；需要自动阶数时，使用独立 `source_count` 节点和 `n_sources="auto"`。历史快拍一律标为未与当前 Doppler 目标关联，包括 `history_rdm_cell`。当前检测的赋角由关联节点另外判断。

以下 Python 示例可以直接执行，完整仿真采集 64 脉冲，再按 16 脉冲组成 CPI。显式 ROI 的索引依据本例 PD 参数选取。

```python
from radarforge import (
    AngleDopplerAssociator,
    HistorySnapshotSelector,
    MemorySource,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    Scene,
    SpatialAngleEstimator,
    UniformLinearArray,
)

radar = PulsedLFMRadar(
    10e9,
    2e6,
    8e-6,
    1e-3,
    64,
    8e6,
    160,
    rx_array=UniformLinearArray(8, 299792458 / 10e9 / 2),
)
block = radar.acquire(Scene([PointTarget(600, azimuth_deg=20)])).range_profiles
processor = (
    RadarProcessor.from_config({"max_detections": 4, "group_detections": True})
    .with_step(
        "snapshots",
        HistorySnapshotSelector(
            range_indices=tuple(range(63, 160)),
            history_cpis=4,
            min_cpis=2,
        ),
    )
    .with_step("angle", SpatialAngleEstimator("music", n_sources=1))
    .with_step("association", AngleDopplerAssociator())
)
for result in RadarRun(
    MemorySource(block, block_pulses=7), processor, cpi_pulses=16
).iter_results():
    print(result.rdm.data.shape, [point.azimuth_deg for point in result.detections])
```

`RadarRun` 自动持有会话。独立调用 `processor.process(block)` 每次创建新会话，不会累积历史；自行管理 CPI 时，显式使用 `with processor.session() as session`，并把同一个 `session` 传给连续的 `process`。不能把重复处理同一帧当作新增样本。

## 3. 历史选择、就绪与不连续

| 参数或事件 | 行为 |
|---|---|
| `range_indices` | 必填、递增且不重复；同时包含目标选区及可选背景训练区 |
| `history_cpis` | 保存帧数上限，包含当前帧；默认为 4 |
| `min_cpis` | 当前距离至少需要多少有效帧；默认为 2，不能超过容量 |
| `max_age_s` | 当前帧末时刻减历史帧末时刻的最大值，单位秒；默认为 0.1 |
| `discontinuity` | `reset` 清空旧历史并记录原因；`error` 中止运行 |
| 无检测的 CPI | 仍收集一次观测；同 CPI 有多个检测时也不会重复加入 |
| 无效观测 | 该距离下，某帧任一所选通道/列无效，则整帧不用于该点；不会补零充当快拍 |
| ROI 外检测 / 有效历史不足 | 保留距离、速度、功率和门限，标记空间估计不可用 |

容量与年龄同时约束窗口。只有通过有效性检查的帧计入 `used_cpis`；`retained_cpis` 是窗口实际保存帧数，可能更大。

所选通道及标定、距离坐标、采集约定、时间参考、PRI、相位约定或 Doppler 实现/网格改变时触发 `metadata_changed`；连续时钟出现缺口触发 `time_gap`。相同元数据下时间重复或倒退直接报错。元数据改变并选择 reset 时，新段独立建窗。

本节点在固定距离/频率格上选择历史。需要按用户轨迹先验对齐距离及空间相位时，使用独立的 [MotionAlignedHistorySelector](history-motion.md)，它对目标和背景施加同一复数变换，保留先验及参考时刻。前置运动补偿仍须验证空间平稳性。带 Tx 时间偏移的 TDM 数据不能直接进入历史 `range_pulses`；已同步补偿的 RDM 路径与自定义同步节点有不同的能力条件。

可选 `RangeNoiseReference` 必须使用该检测实际选中的相同 `frame_id` 和列索引。某个训练距离在这些帧/列中存在无效值时，整个训练距离被排除，不能静默缩短成另一套历史。训练元数据保存 `history_selection`；目标与背景处于同处理级，仍不保证背景均匀。

## 4. 生命周期、恢复和文件诊断

历史节点在 `describe()` 中声明 `cpi_observer=True`、`stateful=True` 和 `checkpoint=True`。有阵列几何及载频的处理路径，每个已完成预处理与 Doppler 的 CPI 调用一次 `observe(block,state,context)`，即使没有检测。返回只读 `SpatialHistoryWindow` 后，每个检测的 `process()` 只选择快拍，不追加历史。

用户在项目外可实现相同协议，返回 `SpatialHistoryFrame` 组成的窗口。窗口和帧记录实际通道数据、有效掩码、距离选区、列坐标及时间；不传入真值。常规空间节点无需实现 `observe`。

每次运行独占历史。检查点保存有界 ROI 的实际复数 IQ、掩码、坐标及连续性签名；恢复校验节点配置身份、帧序、容量和尺寸。当前工作区写历史状态 v2（二进制数组），仍读取 v1（实虚数字列表），详见[编码与恢复成本](checkpoint-cost.md)。状态列表必须与有状态节点完全对应，缺少历史状态不能被当作空历史继续。

该节点的恢复不需要重造历史噪声。`RadarRun` 对支持的流式仿真使用[直接采集恢复](direct-checkpoint.md)，文件回放和旧 v1 检查点仍读取/重演输入前缀。历史 IQ 与 JSON 转换费用计入[资源预算](resources.md)，实际工作量随 ROI、通道、列数和历史容量增加。

结果的 `spatial_metadata.snapshots.selection.history` 保存帧与列选择、实际时间/频率、保留/使用/无效/淘汰帧、窗口转换、固定网格与平稳假设。工作台显示“跨 CPI 历史 使用数/保留数”及“速度分辨率不变”。

失败时 `spatial_metadata.snapshots.status` 为 `history_warmup` 或 `outside_history_roi`，方法为 `spatial_unavailable`，候选为空。`n_snapshots=0` 表示本次没有产出可供测角的快拍，不表示接收到了零值信号。标准数据 schema 和默认处理器身份不因启用该可选节点而改变。

## 5. 完整仿真实验与图形

```bash
uv run --extra viz python examples/25_spatial_history.py
uv run pytest tests/integration/test_spatial_history.py tests/theory/test_history_moments.py
```

本机实验 `artifacts/spatial-history/d3f1ad94c915/` 包含四组各 32 次独立采集，共 128 次采集、两分支共 2048 个处理 CPI。载频 10 GHz、带宽 2 MHz、采样率 8 MHz、8 个半波长阵元、周期 1 ms、128 脉冲/Chirp，每 CPI 16 脉冲。PD 脉宽 8 μs、160 个快时间样本；FMCW Chirp 时长 20 μs。输入采用固定归一化功率 1 为参考的 −18 dB SNR。

静止目标位于 600 m、20°。转向例采用三维宽带逐路径前端：局部散射点 `(600,0,0)` 绕原点以 2 rad/s 旋转、初始方向 20°。这是检验平稳假设的等距圆周算例，不代表具体飞行器轨迹。两分支消费同一实际 IQ，分别使用当前 CPI 和最多四个 CPI；后者至少两帧就绪。

完整距离像形状：PD `(8,128,223)`，FMCW `(8,128,80)`；每次 Doppler 处理的脉冲轴均为 16。评分在固定距离/速度门内选择最大观测功率候选，不按接近真角度的程度挑点。真值只用于独立误差计算。

| 场景 | 暖机后双方均赋角的 CPI 数 | 配对 RMSE：当前 / 历史（°） | 全部 CPI 赋角数：当前 / 历史，各以 256 为分母 |
|---|---:|---:|---:|
| PD 静止 | 205 | 0.592 / 0.397 | 233 / 206 |
| FMCW 静止 | 219 | 0.507 / 0.287 | 251 / 219 |
| PD 转向 | 174 | 0.591 / 2.417 | 238 / 175 |
| FMCW 转向 | 203 | 0.486 / 2.477 | 253 / 203 |

表中 RMSE 仅对双方均赋角的相同 CPI 配对，按实际配对数汇总平方误差；覆盖率另含首帧暖机、漏检与关联拒绝。统计独立单位是整个采集，不能把共享历史的 CPI 当作独立试验。图中的每个散点则是一次独立采集内部的配对 RMSE。这里是给定配置下的描述统计，未证明其他参数下的普遍收益。

| 图 | 观察什么与理论预期 | 异常时先检查 |
|---|---|---|
| `history-angle-time.png` | 首次采集的真角、当前估计和历史估计；静止时可更稳定，转向时出现滞后；断点是未赋角 | 历史时刻、目标角变化、当前单元关联和相位约定 |
| `history-window.png` | PD 静止首例的实际历史选择；蓝色为参与矩阵估计，样本最多 16→64；暖机或门内无检测时没有估计 | 是否重复计入 CPI、有效掩码、历史容量和缺口；图中 K=0 不是零观测 |
| `history-error-statistics.png` | 蓝色当前 CPI、橙色历史；配对误差和全分母赋角覆盖率一起看 | 是否删掉失败样本、算法分支是否使用同一观测、历史是否违反平稳假设 |

每组第一份观测按 5 脉冲存储、13 脉冲回放，并在第 4 个 CPI 后保存状态再继续；复数 RDM 和检测记录与直接路径一致。实验目录包含标准观测、可重开配置、检查点、分支结果、逐次 JSON 记录和参数版本。历史只改变空间估计，两分支的 RDM、CFAR 门限和检测掩码完全一致。

显式轨迹先验的运动对齐见[运动历史](history-motion.md)。后续工作包括由观测建立运动假设、自适应历史窗口、背景变化检验和有效独立样本量估计。本节点提供这些方法可替换的观测与状态边界。
