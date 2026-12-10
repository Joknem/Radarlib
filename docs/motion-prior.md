# 观测驱动运动先验

运动历史对齐需要位置、速度和参考时刻。此前 `MotionAlignedHistorySelector` 只接受用户手工输入的 `LinearTrajectory`；本模块增加一个可复盘的离线两遍流程：第一遍使用实际距离像完成检测和点迹跟踪，第二遍从同一份实际复数 IQ 回放，并把拟合先验交给历史测角节点。

## 数据和公式

单个检测量测为：

```text
(time_s, range_m, azimuth_deg, elevation_deg)
```

距离为斜距，方位从固定坐标系的 +x 朝 +y 为正，俯仰从水平面朝 +z 为正。球坐标转阵列坐标：

```text
x = R cos(el) cos(az)
y = R cos(el) sin(az)
z = R sin(el)
```

在参考时刻 `t_ref` 附近拟合匀速模型：

```text
p(t) = p_ref + v (t - t_ref)
```

实现对每个坐标同时求解 `Aθ≈p`，其中 `A=[1, t−t_ref]`。返回的 `position_rmse_m` 是观测位置到拟合直线的空间均方根，`residual_std_m` 是三个坐标的残差标准差，`condition_number` 是时间设计矩阵条件数。它们用于质量审计，不能解释成概率置信区间。

输入形状如下：

| 数据 | 形状 | 含义 |
|---|---:|---|
| 点迹时间 | `(N,)` | 秒，必须严格递增 |
| 点迹位置 | `(N,3)` | 米，固定阵列坐标系 |
| 第一遍距离像 | `(M,P,R)` | 通道、脉冲、距离格的实际复数 IQ |
| 第二遍空间快拍 | `(M,K)` | 对齐后用于协方差和测角的复数列 |

`N` 至少为 3 更适合估计速度；时间重复、样本不足、矩阵病态或残差超过显式门限都会抛出 `MotionPriorUnavailable`。系统不自动降低门限、不用仿真目标真值补齐，也不把二维航迹的 z 分量伪装成已观测量；`PlanarTracker` 来源会明确标记为 `planar_track`，并把 z、z 速度设为 0。

## API

```python
from radarforge import (
    DetectionObservation,
    MotionAlignedHistorySelector,
    MotionPriorBank,
    estimate_motion_prior,
    estimate_track_prior,
    estimate_track_priors,
)

prior = estimate_motion_prior(
    [
        DetectionObservation(0.10, 300.2, 7.5),
        DetectionObservation(0.20, 300.5, 7.8),
        DetectionObservation(0.30, 300.8, 8.1),
    ],
    min_samples=3,
    max_position_rmse_m=5.0,
)

selector = MotionAlignedHistorySelector.from_estimate(
    prior,
    range_indices=range(200, 450),
    range_gate_m=30.0,
    history_cpis=4,
)
```

`from_estimate()` 会把拟合诊断写入 `motion_prior` 和 `estimated_prior` 元数据。处理链仍只读取 `RangeProfileBlock` 的实际观测；真值只可以在独立评估器中评分，不能进入处理上下文。

## 多目标先验注册表

同一 CPI 可能同时有多个目标，不能把一个运动假设应用到整个距离门。第一遍
点迹跟踪完成后，可以按 `track_id` 拟合多个先验，再交给只读的
`MotionPriorBank`：

```python
priors = estimate_track_priors(confirmed_track_estimates, min_samples=4)
bank = MotionPriorBank.from_estimates(priors)
selector = MotionAlignedHistorySelector.from_bank(
    bank,
    range_indices=range_indices,
    history_cpis=4,
    min_cpis=2,
    range_gate_m=45.0,
)
```

对每一个检测单元，选择器用当前检测距离（以及可选的 Doppler 径向速度）
预测每条航迹的门内误差：

1. 没有先验通过门限时，空间测角标记 `motion_prior_unavailable`；
2. 恰好一个先验通过时，`selected_prior.track_id` 和所有候选误差写入结果；
3. 多个先验同时通过时，显式标记 `motion_prior_ambiguous`，不按注册顺序
   偷选一个目标。

因此 `MotionPriorBank` 只负责“检测单元 → 先验”的证据化选择，不负责航迹
关联、目标数量估计或真值查询。距离门过宽、两个目标距离分辨不足或点迹
交叉时，应由上游关联节点缩小门或分别分支处理；不能把歧义当成测角成功。

双目标完整示例：

```bash
uv run python examples/48_motion_prior_bank.py
```

示例先保存第一遍确认航迹的拟合结果，再用同一实际复数距离像运行两条后端：
`MUSIC + 运动历史` 与 `Bartlett + 同一运动历史`。输出
`motion-prior-bank.png` 的四个区域分别表示：观测航迹与匀速拟合、预测距离与
唯一归属、同一检测单元的两种角度谱，以及每个 `track_id` 被选中的次数。
图中谱的横轴是方位角，纵轴是归一化 dB；MUSIC 的尖峰是伪谱，Bartlett 的
峰宽受阵列孔径和加窗影响。两条分支的被选次数应一致，因为它们共用检测和
历史选择；若不一致，先检查是否误替换了前端或改变了 CPI。

## 在线因果模式

离线两遍适合评估，但连续运行不能让当前 CPI 读取自己刚刚产生的点迹。使用
`MotionAlignedHistorySelector.from_online()` 时，运行器按下面的顺序执行：

```text
当前 CPI 距离像 → 当前检测/单元快拍 → PlanarTracker 更新
                                      ↓
                         after_result 更新先验 bank
                                      ↓
                             下一 CPI 才可选择先验
```

先验尚未达到 `min_samples` 时，选择器退回当前 RDM 单元的 `(M,1)` 启动快拍，
这样跟踪器可以建立第一批观测；这类空间快拍的元数据含
`online_bootstrap=true`，不被误认为历史对齐。先验 bank 覆盖某个检测单元后，
该单元才会出现 `selected_prior` 和 `(M,K)` 历史快拍。bank 不覆盖的新距离单元
仍可用当前快拍启动新航迹；多个先验同时通过门限时仍保留
`motion_prior_ambiguous`，不会用启动分支掩盖关联问题。

在线状态保存在 `MotionAlignedHistorySelector` 的运行 session 中，检查点同时保存
每条航迹最近的时间/位置观测、当前 `MotionPriorBank`、最近更新时间和有界窗口。
恢复时先恢复空间历史、跟踪器和 online bank，再读取后续 CPI；恢复不会重新拟合
未来观测，也不会把检查点之后的点迹写回过去。完整演示：

```bash
uv run python examples/49_online_motion_prior.py
```

`online-motion-prior.png` 的左上图显示启动快拍和前序先验的时间线，右上图显示
先验更新只在 CPI 结束后生效，左下图显示 bank 的唯一选择计数，右下图列出每层
数据形状和恢复一致性。图中的参考角只用于独立评分，绝不进入在线选择器。

在线模式还读取 `TrackEstimate.association_status`。当全局最近邻的候选代价间隔
小于 `PlanarTracker.association_ambiguity_margin`，状态为 `ambiguous`：Kalman
仍完成当前量测更新，但该位置不会写入运动先验历史；检查点的
`ambiguous_updates` 保留时间和航迹 ID，工作台可以区分“没有先验”与“先验被
关联质量门暂缓”。因此交叉目标附近可能暂时退回 `(M,1)` 启动快拍，这是保护
先验不被错误换 ID 污染的有意行为，不是已经解决交叉关联。

本例的诊断报告中，`aligned_count` 可能出现 `[1, 0, 1]` 这类序列；中间的零
对应关联歧义而非静默使用错误轨迹。需要提高连续性时，应先改进量测关联或加入
更强的运动/多假设模型，不能简单把质量门调宽后宣称跟踪正确。

单独的合成交叉量测可用下面的示例观察代价间隔和恢复行为：

```bash
uv run python examples/50_track_association_ambiguity.py
```

`track-association-ambiguity.png` 的左上图画量测与航迹，右上图画每条航迹的
代价间隔，左下图画 `ambiguous` 航迹数；红色圆圈表示交叉附近的风险区。它只
验证关联诊断和状态保存，不把合成量测当成真实设备性能统计。

对交叉风险做独立统计时运行：

```bash
uv run python examples/51_crossing_association_statistics.py
```

该实验每次使用 `(13,2,2)` 的带噪二维量测，真值只进入评估器。报告分别给出
歧义覆盖率、身份切换率、量测覆盖率和 Wilson 95% 区间。当前 128 次试验中，
在每帧随机重排量测顺序的 128 次试验中，代价间隔门 0.0/0.5 的在线身份切换率
均为 53.125%，歧义覆盖率分别为 78.125%/89.0625%；门限只能增加风险标记，
不能替代多假设关联。示例同时调用 `resolve_track_sequence` 做整段离线解析，
本批试验身份切换为 0/128（Wilson 95% 上界约 2.91%）。该解析器使用未来帧，
只适合回放诊断和先验生成，不能冒充在线因果结果。

## 推荐运行方式

```bash
uv run python examples/47_observed_motion_prior.py
uv run pytest tests/theory/test_motion_prior.py
```

示例第一遍使用 `PlanarTracker`，按 `track_id` 收集确认航迹；选择样本最多的航迹拟合先验。第二遍使用完全相同的实际 IQ，只替换 `snapshots` 节点。示例输出：

- `prior.json`：先验参数、来源、样本数、拟合残差和条件数；
- `report.json`：两遍结果的角度、历史窗口和数据形状；
- `observed-motion-prior.png`：航迹拟合、第二遍角度和残差图。

图形写入被 Git 忽略的 `artifacts/observed-motion-prior/observed-motion-prior.png`；发布文档不把实验产物复制进源码包。

图中黑色真值只用于独立评分；橙色曲线来自观测航迹拟合后的历史测角。第一 CPI 的空缺是历史暖机，不是零角度。若第二遍结果大量缺失，先检查点迹关联、距离门和先验残差，再检查一致性窗口；不能直接把 `min_cpis` 调成 1 来掩盖问题。

## 边界和后续扩展

当前仍是离线两遍或在线匀速、固定阵列坐标系的先验建立方法。先验注册表已经能
对分离距离目标做显式唯一选择，并能在关联歧义处暂停写入；它不自动解决多目标
交叉、航迹 ID 切换、平台姿态变化、加速度、非均匀背景或实时因果延迟。后续需要
把航迹选择、距离门、历史窗口和多目标空间分解组合成显式关联节点，并对漏检、
交叉目标和相关噪声做独立统计验收。
