# 前端 IQ 流式保存与连续续算

`StreamingSimulationSource` 现在可以逐块保存 `noise`、`mixing`、`receiver` 三处实际观测。`FrontendRecordedSource` 自动识别单块和流式记录，执行保存边界之后的节点，输出相同的 `RangeProfileBlock`。回放不重新生成场景或噪声。

## 数据通路与三种块大小

```mermaid
flowchart LR
    S[完整连续仿真] --> C[前端 IQ：M×P保存×N]
    C --> W[逐块 NPY + JSONL 索引]
    W --> R[同一个续算会话：保留 FIR 状态]
    R --> D[距离像：M×P交付×R]
    D --> A[CPI 组装：M×PCPI×R]
    A --> B[Doppler / 检测 / 测角]
    C --> H[逐脉冲观测摘要]
    H --> A
```

保存块、交付块和 CPI 是不同概念。本例保存块最多 7 个脉冲，回放交付块最多 3 个脉冲，后端每 32 个脉冲形成一个 CPI。最后一个保存块可以不足 7 个脉冲；不足一个 CPI 的尾部仍由运行器按现有规则丢弃并报告。

示例使用 10 GHz 载频、1 MHz 带宽、4 MHz 采样率、32 μs PRI、96 个脉冲/Chirp、四个半波长间距通道。接收全 PRI，再滤波、二倍抽取并截取前 16 μs：

| 数据 | 整个示例的形状 | 含义 |
|---|---|---|
| mixing 边界 | `(4,96,128)` | 通道、脉冲、全 PRI 快时间采样 |
| receiver 边界 | `(4,96,32)` | 已滤波、抽取、截取捕获窗口 |
| PD 后端每 CPI 输入 | `(4,32,39)` | 32 个接收样本与 8 点模板做 full 卷积，距离格数为 39 |
| FMCW 后端每 CPI 输入 | `(4,32,16)` | 按固定启动裁剪窗做 Range FFT 并保留非负频率 |
| RDM | 与对应 CPI 输入同形 | 第二维已经变为 Doppler 格，保留通道复数相位 |

生产读写只保留常数个保存块、当前续算状态和运行器的 CPI 工作区，不将整条索引或全部 IQ 放进列表。示例为了绘制一个小型完整实验，单独收集了 96 脉冲诊断数组。

## 配置与使用

在已有仿真 TOML 中设置：

```toml
[source]
kind = "simulation"
streaming = true
block_pulses = 7

[source.record_frontend]
mixing = "artifacts/my-stream/mixing"

[run]
cpi_pulses = 32
memory_budget_bytes = 67108864
```

保存路径相对配置文件解释，必须是新目录。读取同一记录并更换 PD 脉压窗：

```toml
[source]
kind = "frontend_recorded"
path = "artifacts/my-stream/mixing"
block_pulses = 3

[frontend.range]
kind = "matched_filter"
window = "hann"
normalization = "unit_response"

[run]
cpi_pulses = 32
```

FMCW 改用 `kind="range_fft"`。其余未覆盖节点从记录的明确版本和参数重建；自定义节点仍需用户显式提供实现。

CLI 的 `validate/run/inspect` 和工作台“前端观测续算”共用这一入口。`inspect` 核对清单、索引摘要和首块，其他块在逐块读取时核对；读取到结束才证明整条记录通过了校验。任意后续损坏会使运行失败，不会显示为完整成功。

Python 的低层入口：

```python
from contextlib import closing
from radarforge import FrontendPipeline, FrontendRecordingWriter, iter_frontend_records

# captures 应是前端会话逐块产生的 FrontendCapture，而不是积攒的整次采集。
with FrontendRecordingWriter("artifacts/new-stream") as writer:
    for capture in captures:
        writer.append(capture)

with closing(iter_frontend_records("artifacts/new-stream")) as records:
    first, identities = next(records)
    with FrontendPipeline().resume_session(first) as session:
        result = session.resume(retain_components=False, retain_frontend=False)
        consume(result.range_profiles)
        for capture, identities in records:
            result = session.resume(capture=capture, retain_components=False, retain_frontend=False)
            consume(result.range_profiles)
```

`iter_frontend_records` 逐项返回 `(capture, pulse_identities)`；读取旧单块格式时第二项为 `None`。普通用户使用 `FrontendRecordedSource` 即可，由 Source 自动管理上述生命周期。

## 为什么不能每块重置接收状态

因果 FIR 为 `y[n] = Σ h[k] x[n-k]`。块首输出仍需要上一块末尾的 `L−1` 个输入，传输分块不能把这些输入改成零。

连续续算只在首块恢复原节点的块前状态，后续块沿用当前会话状态。更换接收机时从采集起点建立新状态，然后连续处理保存的所有输入；不能在每块偷偷恢复旧接收机的状态。

有状态节点必须声明 `partition_invariant`。对从中途开始的记录，原参数且具备块前快照的节点可以恢复；更换有状态节点，或更换其上游节点时，系统拒绝凭空推断缺失前缀。单块 `FrontendPipeline.resume()` 既有的显式新状态行为保持兼容，连续入口采用更严格的前缀检查。

脉冲绝对序号、实际时间、采样网格、时钟、标定、相位约定、参考和节点定义在流内保持一致。缺脉冲、时间跳变、参考变化需要新建实验。自定义参考文件使用显式 codec 与摘要；直接向内存会话提供自定义评价器时，调用方负责保持其参考语义不变。

## 文件、来源证据与内存预算

流式容器格式名为 `radarforge-frontend-stream`，schema 为整数 `1`，包含：

- `manifest.json`：边界、总脉冲数、块数、最大块尺寸、参考与索引摘要。
- `chunks.jsonl`：按序追加的块路径、绝对脉冲起点、长度及观测摘要。
- `chunk_00000000/` 等：复用原 `radarforge-frontend` 单块格式的 JSON/NPY。
- `INCOMPLETE`：正常结束后才删除。提前关闭、异常或空采集不能提交完成记录。

索引、观测 JSON 和 NPY 分层核对 SHA-256，数组保留输入的 complex64/complex128。自定义波形用显式 `reference_encoder/reference_decoders`，不从文件自动导入模块。评估附件默认不写入，显式写入后也可以删除；普通回放不读取纯信号、噪声或场景真值。

逐脉冲观测摘要绑定 IQ、有效区、时间、绝对索引、参考和采集语义，保存在距离像 `provenance.frontend_pulse_records` 中。切块同步切分摘要；拼 CPI 时拼接所有脉冲的证据。不同原始记录仅首块相同，也不能通过工作台的同输入比较。旧的整条观测摘要合并时同样必须覆盖整个 CPI。TDM 解复用后，一个虚拟快拍的摘要覆盖完整 Tx 循环，按 `tdm_cycle_v1` 分组，不只取第一个发射通道的证据。

预算包含保存块的完整读入、解码和剩余前端工作区，再加交付块和 CPI 费用。减小回放 `block_pulses` 只缩小交付，不会缩小原保存块；原块过大应在采集时选用更小的块。内置续算节点提供保守上界，自定义前端需要明确的资源契约。预算不是操作系统 RSS 硬限制。

窗口 SNR 在生成阶段仍使用整次采集的全局参考；保存不改变随机流，回放不重新标定 SNR。没有独立评估附件时，只展示实际观测功率与正常算法统计量。

## 诊断图和验收

```bash
uv run --extra viz python examples/27_frontend_stream.py
```

输出位于 `artifacts/frontend-stream/<实验编号>/`，包含 PD/FMCW 的仿真、原参数回放、Hann 分支配置与运行结果，以及两张图：

1. `continuity.png`：左列为含噪观测相位，20 m/s 远离目标的 PD 接收相位下降、FMCW 共轭混频相位上升；中列回放 RDM 复数差应为零；右列比较连续 FIR 与每块重置的反例。异常先查绝对时间、共轭方向、块前状态和采样钟。
2. `range-windows.png`：同一观测更换矩形/Hann 距离窗，两者均单位响应归一化，只画有效区。观察主瓣宽度、泄漏和背景；图为实际信号加噪声功率，不能当成精确 SNR。异常先查参考模板、归一化、有效区和距离网格。

本机实验 `5df978df8669`：两种体制三次 CPI 回放的最大复数差均为 **0**。更换五抽头接收 FIR 后，与整段 SciPy 滤波基准的最大误差分别为 **6.21×10⁻¹⁷、5.55×10⁻¹⁷**。PD 错误重置每个保存块时，边界误差最大 **0.386**。FMCW 本例的本振在空闲区为零，滤波记忆在边界前衰减为零，因此重置影响也处于舍入量级；这不是任意 FMCW 接收模型的保证。

自动验收另覆盖运动平台/刚体、三个保存边界、3/5 脉冲保存、不同交付粒度、外部状态插件、全局 SNR、complex64、自定义参考、删除评估、损坏/缺失块、提前关闭、HTTP 工作台比较和预算。回放检查点连同后端 MTI 状态通过一致性验证。

`StreamingSimulationSource` 可通过运行检查点直接恢复采集状态，并从完全匹配的未完成记录尾部续写，见[直接恢复](direct-checkpoint.md)。崩溃留下额外后缀时，可建立[恢复分支](recovery.md)，复制确认前缀后继续，原记录全部保留。`FrontendRecordedSource` 的运行恢复仍读取/处理前缀并核对摘要。随机定位读取及现场流吞吐继续推进。
