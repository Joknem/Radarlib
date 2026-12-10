# 前端观测保存、续算与有色噪声统计

前端记录保存已经产生的实际复数 IQ。重新打开文件后只执行保存边界之后的步骤，不重新生成目标或噪声。它与距离像标准记录是两个明确区分的格式；两者最终都交付 `RangeProfileBlock`，进入同一个 `RadarRun` 和 `RadarProcessor`。

## 数据通路与形状

```mermaid
flowchart LR
  A[传播回波] --> N[noise：含噪接收 IQ]
  N --> M[mixing：PD 直通 / FMCW 混频]
  M --> R[receiver：FIR / 抽取 / ADC]
  R --> D[range：脉压 / 距离 FFT]
  N --> S[前端 JSON + NPY 文件]
  M --> S
  R --> S
  S --> L[恢复参考、实际观测与下游起始状态]
  L --> C[执行剩余前端步骤]
  D --> B[统一距离像]
  C --> B
  B --> P[CPI / Doppler / CFAR / 测角]
```

| 保存边界 | 数据阶段 | 续算时执行 |
|---|---|---|
| `noise` | `receiver_iq`，相位为 receive | 混频、接收、距离处理 |
| `mixing` | `processing_iq`；FMCW 为共轭接收相位 | 接收、距离处理 |
| `receiver` | `receiver_samples`，已包含所配置的滤波/抽取/ADC | 距离处理 |

三个边界均为 `(channel,pulse,fast_sample)`；抽取会改变最后一维与采样率。输出距离像为 `(channel,pulse,range_bin)`，单通道续算也保留通道轴。本轮示例接收为 `(4,64,160)`，64 点匹配滤波的 full 卷积输出为 `(4,64,223)`；每 CPI 32 脉冲时，后端输入和 RDM 均为 `(4,32,223)`。FFT 点数未改变时 shape 一样，但第二维已从脉冲变为 Doppler 单元。

## Python API

```python
from radarforge import (
    FrontendPipeline,
    FrontendRecordedSource,
    MatchedFilterStage,
    PointTarget,
    PulsedLFMRadar,
    RadarRun,
    Scene,
    load_frontend_record,
    save_frontend_record,
)

radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 100e-6, 64, 8e6, 160)
result = radar.acquire(Scene([PointTarget(300)]), retain_frontend=True)
save_frontend_record("artifacts/my-receiver", result.frontend_captures["receiver"])

capture = load_frontend_record("artifacts/my-receiver")
frontend = FrontendPipeline().with_step("range", MatchedFilterStage(window="hann"))
continued = frontend.resume(capture)
block = continued.range_profiles  # 可直接交给 RadarProcessor

# 也可通过共同 Source 契约，由运行器组装 CPI。
source = FrontendRecordedSource("artifacts/my-receiver", frontend=frontend, block_pulses=7)
for product in RadarRun(source, cpi_pulses=32).iter_results():
    print(product.rdm.data.shape)
```

保存函数拒绝覆盖已有目录。`retain_frontend=True` 保留内存检查点和 `frontend_captures`；默认保存只包含实际观测。若需独立仿真评估，保存时设置 `include_evaluation=True`，读取时设置 `read_evaluation=True`。正常 `FrontendRecordedSource` 不加载评估附件。删除附件不改变处理结果，也不妨碍读取实际 IQ。

恢复结果中未保存的更早阶段为 `None`，不会伪造原始回波。旧 `simulate()` 的单通道二维输出继续兼容；续算入口始终使用显式通道轴。

## 配置、CLI 与工作台

仿真配置可加入：

```toml
[source]
kind = "simulation"
block_pulses = 11

[source.record_frontend]
receiver = "artifacts/my-receiver"
```

路径相对配置文件所在目录解释。续算使用独立配置，不要求 `radar`、`targets` 或噪声种子：

```toml
[source]
kind = "frontend_recorded"
path = "artifacts/my-receiver"
block_pulses = 7

[frontend.range]
kind = "matched_filter"
window = "hann"

[run]
cpi_pulses = 32
```

使用 `uv run radarforge validate 配置.toml`、`run 配置.toml` 和 `inspect 记录目录`。工作台的数据来源增加“前端观测续算”；加载上述配置或填写保存目录后运行，仍在原有视图查看距离剖面、RDM、相位、角度与检测。

距离像相同的比较继续逐项核对 IQ、坐标和语义。更换距离处理时，距离像可以不同：系统核对保存的前端观测清单摘要及 CPI 时间，摘要涵盖 IQ 文件摘要、坐标、参考和块起始状态；不会只根据文件路径相同判定输入相同。比较结果明确标记 `noise/mixing/receiver` 输入边界。距离或 Doppler 网格不同仍需显式对齐，不能直接逐元素比较。该摘要用于可信实验的来源追踪，不是对用户 Python 插件的安全沙箱。

## 文件格式、参考与状态

容器由 `manifest.json`、`observation.json`、若干 `array_*.npy` 和可选 `evaluation.json` 组成。格式名为 `radarforge-frontend`，schema 为 1；它不是 `RecordedSource` 读取的标准距离像目录。数组保留 complex64/complex128 输入精度；文件使用 SHA-256 和完成标记，写入失败留下 `INCOMPLETE`。不使用 pickle，不从文件中的模块名自动执行插件。

核心记录保存通道、相位、快慢时间、有效区、采样率、标定、阶段历史、发射参考、绝对 `pulse_start` 和下游状态。内置 LFM、FMCW、离散脉冲参考有版本化编码。自定义连续时间波形须显式提供 `reference_encoder(waveform,pulse)`，返回 `{"codec": "自定义版本", "payload": ...}`；读取方通过 `reference_decoders` 映射提供对应解码器。不能把任意连续参考悄悄换成插值波形。

有状态节点通过 `snapshot(state)` 保存**当前块处理前**的状态，以 `restore(snapshot)` 重建资源；恢复时不先调用 `prepare` 再覆盖其资源。已运行过前缀却没有可恢复状态的同一插件会在准备节点之前报错。替换为新身份/参数的有状态节点会从新状态开始，结果记录 `reset_states`。自定义节点需要调用方显式传入兼容实现。恢复与释放上下文保留原始绝对脉冲索引。

本格式保存一个有限观测块。`StreamingSimulationSource.record_frontend` 使用新增的流式容器逐块保存，并在一个连续会话中回放，见[前端流式记录](frontend-stream.md)。波形/传播生成节点的场景与资源直接恢复仍待扩展。

连续接收节点的纯信号/噪声滤波历史独立保存在评估附件的 `state_snapshots` 中，通过 `snapshot_evaluation/restore_evaluation` 钩子保存和恢复。普通 `states` 只包含实际观测状态；默认读取和删除评估附件均不改变输出。旧附件缺少该字段时按空评估状态读取。中途连续 FIR 续算实例见 [连续接收文档](continuous-receiver.md)。

## 有色噪声为什么需要协方差

复噪声协方差定义为 (C_{ij}=E[n_i n_j^*])。独立白噪声仅主对角非零；经过接收 FIR 后，相邻输出共享输入样本，通常出现非对角项。对线性处理矩阵 (A)：

\[
C_{out}=A C_{in} A^H,\qquad
P_{n,k}=(C_{out})_{kk}.
\]

只传播各样本方差，等价于丢掉交叉项。它会误算匹配滤波后的噪声增益，还可能把滤波后实际随频率变化的 FFT 噪声底错误预测为平坦背景。FMCW 的 `tx*conj(rx)` 还要求对输入协方差取共轭，再施加本振权重。

`FastTimeCovariance` 用变换树表达白噪声、复数乘权/共轭、FIR、裁剪/抽取和 FFT。`variance()` 按需计算主对角，`lag(k)` 返回一条相关对角；`matrix()` 仅用于小样本诊断，默认拒绝超过 256 个样本的完整矩阵。正常噪声方差传播无需分配 N×N 阵列。

该对象表达逐通道、逐脉冲的**快时间**相关性。跨通道/跨脉冲关系由可选 `JointNoiseCovariance` 独立表达，随评估附件和连续接收短历史保存，见 [联合统计](joint-noise.md)。Doppler 解析噪声功率仅在声明脉冲间独立时使用 `Σ|w[p]|² σ²[p,r]`；存在联合模型时保留交叉项，未知相关性时不报告该解析 SNR。ADC/限幅继续以实际输出、无噪声参考和残差描述，不把非线性残差当作独立加性噪声。

精确 SNR 仅属于仿真评估：单元 SNR 使用对应单元纯信号功率和解析噪声方差；整数组报告保持其原有统计范围。文件没有评估附件时，不从含噪幅度反推“精确 SNR”。工作台 CFAR 背景比与角度伪谱仍分别标注。

## 图形与验证

```bash
uv run --extra viz python examples/16_frontend_recording.py
```

输出位于 `artifacts/frontend-recording/`：

- `resume-comparison.png`：同一接收 IQ 的两种脉压距离剖面，以及相同脉压保存前后 RDM 差值。前者允许主瓣、旁瓣与增益变化；后者应为零。异常先查记录摘要、参考与状态。
- `colored-noise.png`：FIR 协方差非对角项、PD/FMCW 实测噪声功率和解析预测，以及丢掉相关项的错误对照。异常先查有效区、共轭方向、滤波支持和归一化平方。
- `report.json`：参数、版本、shape、种子、统计范围及误差。4096 个独立脉冲试验中，本轮有效单元最大相对功率误差为 PD 3.35%、FMCW 3.93%；这是有限重复试验误差，非算法固定容差。
- `simulation.json` / `resume-hann.json`：先在工作台执行前者，保存接收 IQ，再加载后者续算并比较。每次生成示例使用新实验目录，原始文件不覆盖。

理论测试用独立构造的稠密矩阵 (A C A^H) 核对所有非对角元素，另以真实噪声重复试验检查实际处理链。集成测试覆盖六种体制/边界组合、删评估附件、损坏记录、complex64、离散与自定义参考、项目外节点显式恢复、块前状态、CPI 传输粒度、配置/HTTP 与历史重开。
