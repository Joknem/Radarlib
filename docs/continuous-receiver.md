# 连续三维接收、分块与状态恢复

`ContinuousReceiverStage` 将接收 FIR 的记忆沿真实时间推进，支持径向与三维/刚体 PD、FMCW 前端。它和 `WaveformStage(sample_full_period=True)` 配合，先采样整个 PRI，经过混频与接收处理后再截取所需窗口。旧的 `ReceiverStage` 保持逐窗零状态，调用者通过配置明确选择。

## 1. 为什么不能直接拼接接收窗

设采样率为 \(f_s\)，PRI 为 \(T_r\)，每 PRI 有 \(N=T_r f_s\) 个输入样本。第 \(p\) 个 PRI 的第 \(k\) 个样本位于：

\[
t_{p,k}=pT_r+k/f_s,\qquad y[n]=\sum_{\ell=0}^{L-1}h[\ell]g_m x[n-\ell].
\]

这里 \(n=pN+k\) 是连续采样索引；\(g_m\) 为第 \(m\) 个通道的复增益，\(h\) 为离散 FIR。若只保存每 PRI 前半段，后半段仍然影响滤波器状态。把前一窗末尾直接接到下一窗开头，相当于删除了物理时间，运动相位、滤波记忆和噪声统计都会改变。

```mermaid
flowchart LR
  T[绝对时刻与三维运动] --> S[整个 PRI 的信号与噪声]
  S --> M[PD 基带 / FMCW 混频]
  M --> F[连续 FIR：携带前一 PRI 状态]
  F --> D[固定相位抽取 / ADC]
  D --> W[截取捕获窗]
  W --> R[脉压 / 固定窗口距离 FFT]
  R --> C[按固定脉冲数组装 CPI]
  C --> P[共同处理器与回放]
```

实现固定按物理 PRI 推进 FIR，传输块只决定一次交付几个 PRI，不改变求和顺序。迟滞路径求解也按采样点冻结已收敛结果，避免同块其他点的迭代次数改变已收敛点的最后几位相位。

当前 FMCW 本振仍采用发射 Chirp 包络，空闲区本振为零，因此混频后输入在空闲区为零。PD 空闲区仍包含接收噪声。需要持续本振或混频后新增噪声时，应显式替换对应节点；这两种物理模型不能混称。

## 2. API 与配置

```python
from radarforge import ContinuousReceiverStage, FrontendPipeline, ReceiverChain, WaveformStage

frontend = (
    FrontendPipeline()
    .with_step("waveform", WaveformStage(sample_full_period=True))
    .with_step(
        "receiver", ContinuousReceiverStage(ReceiverChain(taps=(0.25, 0.5, 0.25), decimation=2))
    )
)
# radar.acquire(scene, frontend=frontend, ...) 用于有限采集。
# StreamingSimulationSource(radar, scene, frontend=frontend, block_pulses=7, ...)
# 用于按绝对时间生成，再交给同一个 RadarRun。
```

在已有 TOML 配置中增加：

```toml
[frontend.waveform]
kind = "waveform"
sample_full_period = true

[frontend.receiver]
kind = "continuous_receiver"
taps = [0.25, 0.5, 0.25]
decimation = 2
```

`source.streaming=true` 启用分块；`source.block_pulses` 与 `run.cpi_pulses` 独立。该配置由 CLI 和工作台共同的 `build_run()` 装配。示例生成的 `pd/config.json`、`fmcw/config.json` 可以直接载入工作台；重复运行时需为记录和输出选择新的目录，已有实验不会被覆盖。

本阶段时钟约束：PRI 与捕获窗起点必须对齐 ADC 栅格，捕获窗位于一个 PRI 内；每 PRI 样本数须被抽取率整除，抽取相位固定在 PRI 第零样本。非均匀 PRI 和任意连续抽取相位尚未接入。三抽头滤波器用于可解释的诊断，实际抗混叠设计还应按信号带宽与允许混叠误差选择系数。

## 3. 有效性、距离坐标与数据形状

首次零状态启动的前 \(L-1\) 个输入位置标为无效；丢样影响沿 FIR 支持区传播。后续 PRI 继承状态，启动区不重复出现。对称 FIR 的群延迟为 \((L-1)/(2f_s)\)，继续参与距离坐标修正；未知群延迟不补零。

FMCW 必须为每个 Chirp 使用相同快时间 FFT 门。连续接收的 `receiver_startup_samples` 指出首次启动需要裁掉的输出前缀，默认 RangeFFT 在所有 Chirp 上使用同一个门。这样会舍弃后续 Chirp 中本可使用的少量前缀样本，但保持 FFT 长度、频率栅格、增益和相位原点一致；不会因传输块恰好包含首个 Chirp 而改变坐标。固定门内丢样则报错，不静默缩窗。

`examples/18_continuous_receiver.py` 使用 10 GHz 载频、1 MHz 带宽、4 MHz 复采样、32 μs PRI、四阵元、运动平台与旋转双散射点。PD 脉宽 4 μs；FMCW Chirp 16 μs。捕获窗均为 16 μs，连续 FIR 三抽头、二倍抽取，每 CPI 32 脉冲：

| 节点 | shape | 物理含义 |
|---|---|---|
| 全 PRI 接收/混频 | `(4,P,128)` | 32 μs 内全部样本，包括捕获窗之外的时间 |
| 接收滤波、抽取、捕获 | `(4,P,32)` | 2 MHz 输出采样，保留前 16 μs |
| PD 距离像 | `(4,P,39)` | 32 点接收与 8 点匹配模板全卷积，边缘另有有效掩码 |
| FMCW 距离像 | `(4,P,16)` | 固定裁掉首个抽取样本，31 点 FFT 保留非负频率 |
| CPI 复数 RDM | PD `(4,32,39)`；FMCW `(4,32,16)` | 通道、Doppler、距离三轴 |

原始接收保留 `complex128`，本例幅度单位为归一化幅度。SNR 设置是固定参考功率 1 下的输入噪声功率 0.1，不表示所有距离单元或输出 RDM 的 SNR 都为 10 dB。

## 4. 连续噪声和独立评估

白输入通过 FIR 后：

\[
\operatorname{Cov}(y_i,y_j)=|g_m|^2\sum_\ell h_\ell h^*_{\ell+j-i}
\operatorname{Var}(x_{i-\ell}).
\]

评估状态保留前 \(L-1\) 个输入方差，构造当前脉冲的快时间边际协方差，再传播抽取、脉压和 FFT。理论测试使用独立的整段稠密矩阵 \(ACA^H\) 逐项核对，而不是只比较同一实现的两个调用方式。

若两个保留窗口的滤波支持跨脉冲重叠，不能套用独立慢时间噪声增益。缺少联合模型时解析 RDM SNR 标为不可用。可选相关噪声节点现在提供 `JointNoiseCovariance`，连续接收把相同绝对创新对齐后传播联合关系，并压缩短历史；查询范围及规模限制见 [联合统计](joint-noise.md)。ADC 对实际接收输出执行量化与限幅，评估只报告无噪声参考与残差，不把非线性残差称为独立噪声。

仿真源使用 `Philox-pulse-v1` 具名噪声流，通道与绝对脉冲索引决定样本，空间相关变换不依赖分块。窗口 SNR 在整个采集上确定参考功率；启用全 PRI 时，该窗口包含空闲区，不等同于截取后接收窗平均功率。有限采集与流式采集需要逐比特对照时，有限采集也应显式设置 `noise_stream="receiver"`。

## 5. 保存、恢复与状态边界

`snapshot/restore` 仅处理实际观测的 FIR 状态、有效性状态、时钟和通道身份。纯信号、纯噪声及方差历史通过 `snapshot_evaluation/restore_evaluation` 放入独立评估附件；默认读取不会加载这些内容，删除附件不改变正常输出。

中途保存 mixing 边界时，文件包含该块开始前的接收状态，能够不依赖 Scene 继续接收和距离处理。参数保持一致时恢复原状态；更换状态插件参数时按前端协议明确重置并记录，不能把旧滤波状态当作新滤波器状态。

流式仿真运行器可从 v2 检查点[直接恢复采集状态](direct-checkpoint.md)，保留连续 FIR 的实际记忆；记录存在崩溃后缀时可建立[恢复分支](recovery.md)。文件回放及旧 v1 检查点仍读取/重演输入前缀并核对摘要。直接恢复仍有索引校验成本，分支另有文件复制成本，均不等同于任意位置随机跳转。

## 6. 可视化与验收

```bash
uv run --extra viz python examples/18_continuous_receiver.py
uv run pytest tests/integration/test_continuous_receiver.py
```

输出在忽略目录 `artifacts/continuous-receiver/<实验ID>/`，包含配置、标准距离像、CPI 产品、中途混频观测、恢复检查点和 `report.json`。

- `receiver-boundaries.png`：观察第二个窗口开头，PD 连续与零状态 FIR 在前两个原始样本不同；后续样本重合。FMCW 空闲区长于 FIR 支持，本例两曲线重合。异常先检查是否实际计算空闲区、混频门控和状态顺序。
- `chunk-equivalence.png`：左侧为复数相位，中间为观测功率，右侧为分块、恢复、回放和续算差值。弱噪声单元的相位通常分散，不能据此判断目标相位不连续；零值无相位信息标灰。不同体制功率图分别以自身峰值为参考，不用于跨体制绝对功率比较。
- 默认 128 脉冲、每体制 4 个 CPI，比较 1/7/32 脉冲块，恢复时从 7 改为 1；标准回放和中途续算均复用已有观测，不重抽噪声。

前端自身预算包含全 PRI 网格；运行器另可启用覆盖 CPI、DSP、保存和状态的工作集规划，见 [资源预算与规模实验](resources.md)。标准距离像和运行结果已使用分块/紧凑索引；前端 IQ 的流式记录仍需单独扩展。进程 RSS 硬上限、现场持续吞吐和更高效恢复不能由本例短任务等价性代替。
