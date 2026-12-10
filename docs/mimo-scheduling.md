# TDM-MIMO 发射调度

RadarForge 的 TDM 解复用现在支持“每个固定循环恰好发射一次每个 Tx，但循环顺序可以任意”，并支持用 `-1` 表示保护空时隙。例如设备可以使用 `[1, 0]`、`[2, 0, 1]` 或带一个空时隙的 `[1, -1, 0]`。Tx 编号表示物理发射机，时隙位置表示它在一个循环中的实际采样时间，两者不能混用。

## 数据通路

```mermaid
flowchart LR
    E[绝对时隙事件表] --> V[固定循环验证]
    V --> D[按 Tx 的物理采样分组]
    D --> A[Tx/Rx 虚拟通道]
    V --> T[每个 Tx 的真实时隙偏移]
    A --> R[慢时间 Doppler]
    T --> C[Doppler 后时间相位补偿]
    R --> C
    C --> DOA[测角与点迹]
```

输入事件位于 `RangeProfileBlock.acquisition["tdm_schedule"]`：

```json
{
  "tx_positions_m": [[0, 0, 0], [0, 0.03, 0]],
  "event_tx_indices": [1, 0, 1, 0, 1, 0],
  "cycle_tx_indices": [1, 0],
  "slot_period_s": 0.00004
}
```

`cycle_tx_indices` 是可选的显式说明；没有空时隙时可省略并使用事件表的前 `Tx` 个时隙。只要循环含有 `-1`，就必须显式提供完整循环。解复用器随后要求整张事件表是这个循环的重复，且每个 Tx 在一个循环中恰好出现一次。缺 Tx、重复 Tx、循环中途开始或 CPI 只包含半个循环都会在处理前报错。

## 输出形状和相位含义

假设 `M` 个物理 Rx、`T` 个 Tx、`C` 个完整循环、每个循环有 `T` 个时隙：

| 数据 | 形状 | 含义 |
|---|---:|---|
| 输入距离像 | `(M, C×T, R)` | 物理 Rx、绝对时隙、距离格 |
| 解复用距离像 | `(T×M, C, R)` | 按 `Tx0/Rx0...Tx0/RxM-1, Tx1/...` 排列 |
| 虚拟通道坐标 | `T×M` 个三维坐标 | `tx_position + rx_position` |
| `channel_time_offsets_s` | `(T×M,)` | 每个虚拟通道相对循环起点的真实时隙偏移；空时隙不生成虚拟通道 |

例如循环 `[1, 0]` 时，`Tx0` 位于第二个时隙，所以它的偏移是 `slot_period_s`；`Tx1` 位于第一个时隙，偏移是零。不能直接用 `Tx` 编号乘周期。对一个近似单 Doppler 单元，补偿因子为

\[
    \exp(-j 2\pi f_D \Delta t_{tx}),
\]

其中 `f_D` 来自观测的 Doppler 频率，`Δt_tx` 来自调度表。这个近似不能解决同一距离格内多个速度、明显距离走动或循环内目标快速变化。

## 可视化和运行

```bash
uv run --extra viz python examples/57_tdm_schedule.py
```

输出目录为 `artifacts/tdm-schedule/`：

- `tdm-schedule.png`：事件时隙、虚拟通道顺序和时间偏移三联图；
- `schedule.json`：图中使用的可复现调度摘要。

观察图时先看循环是否按同一顺序重复，再看每个 Tx 的偏移是否由时隙位置决定。若角度出现固定偏差，优先检查事件表是否从完整循环起点开始、`channel_time_offsets_s` 是否被正确保留，以及相位约定是否与后端一致。

## 当前边界

当前实现支持固定、每循环一次的 TDM 排列，也支持循环内明确标记的 `-1` 保护空时隙。非周期事件现在可以被前端表示和保存，但仍不能直接形成固定规则的虚拟 Tx/Rx 慢时间；需要使用实际时间 Doppler 节点。异步 Tx 时钟、重叠波形和运动目标的精确宽带 Tx/Rx 补偿仍需独立调度/校准节点，不能把这些情况编码成一个看似规则的 `pri_s`。

## 非周期事件时间表

现在几何前端可以同时提供 `event_times_s` 和 `event_tx_indices`：

```python
GeometricRadar(
    radar,
    rx_array,
    tx_positions_m=((0, 0, 0), (0, 0.03, 0)),
    event_times_s=(0.0, 60e-6, 130e-6, 190e-6),
    event_tx_indices=(0, 1, 0, 1),
)
```

前端输出的 `TransmissionPlan.pulse_times_s` 和最终 `RangeProfileBlock.pulse_times_s`
保留这些真实发射时间，传播核用事件时间查找对应 Tx，并在 `tdm_schedule` 中写入
`schedule_kind="nonuniform"` 和完整 `event_times_s`。事件间隔必须不小于波形持续时间，
避免两个发射波形在当前模型中重叠。此路径不会把事件压回平均 PRI。

非周期事件不能直接交给 `TDMDemultiplexer`：该节点需要每个虚拟 Tx/Rx 通道拥有规则的
慢时间采样。应不启用固定循环解复用，并在后端显式配置 `NonuniformDoppler`；它会按每个
物理 Rx 通道实际的 `pulse_times_s` 做复数频率投影。若还要测量虚拟阵列方位，可把
`NonuniformTDMSnapshotSelector` 放在 `snapshots` 步骤：它在被检测的 Doppler 频率上按
Tx 分组，使用同一组真实事件时间投影，输出 `(Tx×Rx, 1)` 的 `SpatialSnapshots`。
把 `mode="rdm_neighborhood"` 与 `doppler_radius` 配合使用时，输出变为
`(Tx×Rx, K)`，可以提供 MVDR/MUSIC 所需的多个频率列；元数据会明确标记这些列来自
相邻 Doppler 格，不能当成独立采集。后面的 `SampleCovariance`、Bartlett/MVDR/MUSIC 仍使用同一接口，虚拟通道坐标为
`tx_position + rx_position`。这相当于窄带、单 Doppler 单元的事件时间补偿；明显距离走动、
宽带 Tx/Rx 精确补偿和多个速度混在一个距离格时，仍需要几何快拍节点。

示例配置：

```python
processor = (
    RadarProcessor()
    .with_step("doppler", NonuniformDoppler(frequency_axis_hz, slow_window="hann"))
    .with_step("snapshots", NonuniformTDMSnapshotSelector())
    .with_step("angle", SpatialAngleEstimator("bartlett"))
)
```

可视化例子：

```bash
uv run --extra viz python examples/60_nonuniform_tdm_schedule.py
```

图中上半部分是事件间隔和 Tx 归属，下半部分是固定循环解复用的拒绝边界与实际时间轴。
非周期虚拟阵列还可运行：

```bash
uv run --extra viz python examples/61_nonuniform_tdm_angle.py
```

异常时先检查事件时间单位、事件顺序、波形持续时间和 `schedule_kind`，再检查后端是否
误配置了普通 FFT、固定循环解复用，或漏配 `NonuniformTDMSnapshotSelector`。
