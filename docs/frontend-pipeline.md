# 完整仿真前端：节点、观测与独立评估

默认 `PulsedLFMRadar`、`FMCWRadar` 和 `GeometricRadar` 已经执行同一条前端节点链。`acquire()` 在距离像处结束，`simulate()` 继续调用共用 Doppler 核；旧二维输出和原有导入保留。前端替换项可以通过 Python 或 TOML/JSON 配置提供，本地工作台使用同一个配置装配入口。

## 数据通路与职责

```mermaid
flowchart LR
    C[雷达采集参数] --> W[waveform：发射计划]
    S[场景与物理预算] --> P
    W --> P[propagation：传播 IQ]
    P --> N[noise：实际接收 IQ]
    N --> M[mixing：PD 直通 / FMCW 解调]
    M --> RX[receiver：FIR / 抽取 / ADC]
    RX --> R[range：匹配滤波 / 距离 FFT]
    R --> B[RangeProfileBlock]
    B --> DSP[RadarProcessor]
    N -. 独立分量 .-> E[评估：解析方差、SNR、参考与残差]
    R -. 适用的评估钩子 .-> E
```

| 节点 | 输入 → 输出 | 主要职责 |
|---|---|---|
| `waveform` | 雷达配置 → `TransmissionPlan` | 完整发射评价器、当前绝对脉冲切片、采样表和参考脉冲 |
| `propagation` | 发射计划 → `SampledIQBlock(stage="propagated_iq")` | 径向或三维传播、空间相位、物理幅度 |
| `noise` | 传播 IQ → `NoiseObservation` 或接收 IQ | 生成一次噪声实现，输出实际观测；可另外提供独立评估附件 |
| `mixing` | `receiver_iq` → `processing_iq` | PD 直通；FMCW 采用 `tx * conj(rx)` |
| `receiver` | `processing_iq` → `receiver_samples` | FIR、抽取、通道增益和 ADC；同步更新采样率、有效区及延迟 |
| `range` | 接收样本 → `RangeProfileBlock` | 更新距离轴、增益、单位、相位和有效区 |

所有前端 IQ 块均为 `(channel, pulse, fast_sample)`。单通道也保留首轴。PD 长度为 `N` 的接收窗口与长度为 `L` 的参考做 full 卷积后，距离像为 `(M,P,N+L-1)`；FMCW 输出距离格点数由实际参与距离 FFT 的有效样本数和正频率选择决定。阵列和脉冲轴不会被距离处理隐式求和。

`SampledIQBlock` 拥有只读复数样本、同形有效掩码、快时间、脉冲时刻、通道描述、相位约定、采集和标定信息。快时间以每次发射开始为零点，秒制步长必须等于 `1/fs_hz`。`time_reference` 保留全局时间原点。数组更换尺寸时，必须同步更新坐标和有效掩码。

`TransmissionPlan.evaluate(t)` 接受绝对时间。分块只选择输出脉冲，发射评价器仍使用完整时间表，迟到回波可以来自前一脉冲。PD 的 `reference(fs_hz)` 在当前接收采样率重新评价参考，抽取后不能继续使用原采样率模板。

## Python 替换示例

```python
from radarforge import FrontendPipeline, MatchedFilterStage

front = FrontendPipeline().with_step(
    "range", MatchedFilterStage(window="hann", normalization="unit_response")
)
result = radar.acquire(scene, frontend=front, retain_frontend=True)
received = result.frontend_checkpoints["receiver"]  # (M,P,N)，只读
profiles = result.range_profiles  # (M,P,R)，与所有来源共用
```

`with_step` 返回新的配置。支持的替换点为上表六个名称，执行顺序固定。默认节点由雷达体制确定；显式节点覆盖同位置的默认配置，例如 `MatchedFilterStage(window="hann")` 覆盖 `acquire(range_window=...)` 的距离窗。

自定义纯函数签名是 `fn(value, context)`：

```python
from radarforge import MatchedFilterStage


def user_distance(samples, context):
    # 可自行计算并构造 RangeProfileBlock；这里演示复用标准实现。
    return MatchedFilterStage(normalization="unit_response").process(samples, None, context)


front = FrontendPipeline().with_step("range", user_distance)
```

函数只收到该阶段观测和发射参考。`mixing/receiver/range` 的上下文包含 `mode`、`stage`、当前 `pulse_start/pulse_count` 和 `transmission`，不包含 `Scene`、纯信号、纯噪声或目标数量。传播、噪声节点因为承担物理建模和预算，可以读取场景及接收参数。普通后端仍只接收 `RangeProfileBlock`。

有状态插件实现 `describe/prepare/process/finish`。`describe()` 必须给出 `implementation`、`version`、布尔 `stateful` 和上表对应的 `contract={"input":...,"output":...}`。需要分块运行时声明 `partition_invariant=True`，并通过不同块长的数值验收；需要恢复时声明 `replay_safe=True`，保证重新 prepare 后用同一输入前缀可确定性重建状态。声明是用户实现契约，不是自动正确性证明。

每个 `FrontendPipeline.session(radar, scene, **options)` 独占状态；`prepare` 每会话一次，`process` 每传输块一次，`finish` 按逆序执行。部分准备失败、处理异常和提前关闭都会释放已准备的节点。`StreamingSimulationSource` 在所有块之间保持同一会话。窗口 SNR 的无噪声参考遍历与正式采集使用两份独立状态。

恢复目前通过重新生成、核对已处理输入前缀重建前端状态，不是跳过前缀的常数时间恢复。有限前端记录另支持下游块前状态快照的直接续算，见 [前端记录](frontend-recording.md)；跨窗口模拟接收状态仍属后续工作。

## 增益、距离零点与 SNR

PD 默认滤波核为 `h=conj((s*w)[::-1])`。未归一化输出保留相干增益；`unit_response` 除以 `G=Σ|s|²w`。单位幅度、整点延迟且与参考匹配的孤立目标，峰值幅度因此为 1。改窗会改变主瓣和旁瓣，除以常数本身不会改变谱形。

白噪声方差为 `σ²` 时，脉压后每个位置的方差是输入方差与 `|h|²` 的卷积。除以 `G` 后，信号功率和噪声方差同时除以 `G²`，所以 SNR 不变。完整覆盖以外的卷积边缘有不同方差，并被标准距离像标记为无效检测区域。

FMCW 距离 FFT 的 `unit_response` 除以 `Σw`；噪声方差按 `Σσ²[n]|w[n]|²/G²` 计算。实际裁掉接收启动区后，频率间隔和距离格点数都随剩余样本数改变，`fast_reference_start_s` 记录频谱相位参考时刻。相位仍是共轭接收约定，速度和空间相位符号通过元数据传递。

接收 FIR 的群延迟以秒保存。PD 距离零点扣除已知群延迟；无法确认常数延迟时保持 `None`，默认距离节点报错，用户应提供包含实际接收响应和正确时间参考的距离算法。不会把未知延迟默认为零。

精确分量通过可选 `evaluate_components(part, before, after, context)` 钩子独立传播，正常输出始终先由真实观测生成。纯函数插件默认没有此钩子，后续精确分量和 SNR 不生成；`metadata["unavailable_snr"]` 给出原因。只改输出幅度却不更新解析方差的插件不满足评估契约。

内置接收 FIR 会改变时间噪声相关性。距离节点通过 FastTimeCovariance 保留快时间非对角项；相关噪声节点可另外提供 JointNoiseCovariance，保留通道/慢时间/快时间联合关系，见 [联合统计](joint-noise.md)。未知协方差或不适用条件明确留空。ADC/限幅后保存 `evaluation["receiver"]` 中的实际输出、无噪声参考与两者残差，残差不声称是独立加性噪声。`retain_components=False` 关闭分量附件，不改变实际观测及可计算的 SNR 报告；联合全图评估另有显式查询规模限制。

## 配置、保存和工作台

在已有 PD TOML 中添加：

```toml
[frontend.range]
kind = "matched_filter"
window = "hann"
normalization = "unit_response"
```

接收模型可配置为：

```toml
[frontend.receiver]
kind = "receiver"
taps = [0.25, 0.5, 0.25]
decimation = 2
```

项目外插件可写 `[frontend]` 下的 `range = "my_package.frontend:user_distance"`。内置 `kind` 包含 `waveform/propagation/noise/correlated_noise/mixing/receiver/continuous_receiver/matched_filter/range_fft`。离散 PD 波形通过 `waveform` 的 `samples`、`sample_rate_hz` 和 `interpolation` 配置，复数样本可用 `[实部,虚部]` 表示；插值支持 `linear` 和 `zero_order`。

`radarforge validate` 报告完整前端契约与待实际数据检查项；PD 搭配 Range FFT 等不兼容组合在传播前失败。工作台配置框可编辑同样的字段，结果仍由共同后端显示。标准距离像的 provenance 保存解析后的前端身份，运行和采集清单保留完整配置。回放消费已保存距离像，不重新执行前端；原配置中的前端字段仅用于追踪，因此原前端插件不必安装在回放环境里。

`retain_frontend=True` 保留只读内存检查点和 FrontendCapture。noise/mixing/receiver 三个观测边界现支持文件保存与直接续算，另有 frontend_recorded 来源接入配置及工作台，见 [格式与用法](frontend-recording.md)。生成节点与流式自动分块的文件续算仍待扩展。

## 可视化与验收

```bash
uv run examples/15_frontend_pipeline.py
uv run pytest tests/integration/test_frontend_pipeline.py
```

图形和报告输出至 `artifacts/frontend-pipeline/`：

- 左上：三分支使用完全相同的实际接收值。若不一致，先检查随机种子和前端物理参数。
- 右上：矩形窗归一化前后曲线重合；Hann 旁瓣降低、主瓣变宽。这里展示独立无噪声参考，纵轴不是 SNR。
- 左下：解析噪声方差与无效距离区。改变归一化后应按增益平方缩放；异常先检查窗权重和边缘覆盖。
- 右下：指定通道、脉冲和峰值距离单元的期望 SNR。两个矩形分支相同，Hann 存在加权损失。

报告记录参数、软件/前端版本、各节点 shape、归一化除数和仿真/回放差值。三份标准采集可以通过 RecordedSource 或本地工作台的回放配置读取。回归还覆盖外部函数插件、未知延迟拒绝、ADC 残差、有状态跨块、恢复、失败释放及来源复用。

默认 `ReceiverStage` 仍为每窗口零状态。显式选择 `ContinuousReceiverStage` 与全 PRI 采样，可沿连续时间推进 FIR，并支持径向及三维/刚体的分块生成、保存续算与运行恢复；时钟、固定 FMCW 窗口、评估状态和资源范围见 [连续接收文档](continuous-receiver.md)。全链内存预算和现场持续流吞吐仍需独立验收。
