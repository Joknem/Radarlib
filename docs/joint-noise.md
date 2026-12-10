# 联合噪声统计：通道、脉冲与快时间

`CorrelatedNoiseStage` 生成具有指定空间和慢时间相关性的实际高斯接收背景。`JointNoiseCovariance` 是独立的解析评估模型，记录同一随机创新经过混频、接收 FIR、距离处理和 Doppler 后的相关性。正常检测、协方差估计与测角继续只读取实际观测。

当前模型支持有限 FIR、固定采样网格和 proper 复高斯创新；它用于验证相关背景，并不代表经过实测标定的地杂波或海杂波。

## 1. 为什么逐样本方差不够

令 \(x_{m,p,n}\) 为通道 \(m\)、脉冲 \(p\)、快时间 \(n\) 的复噪声，总 IQ 功率为 \(E|x|^2\)。复协方差定义为：

\[
C_{ij}=E[x_i x_j^*],\qquad C_y=A C_x A^H.
\]

联合索引 \(i,j\) 可以处于不同通道、不同脉冲和不同快时间。对某个距离单元的加窗 Doppler：

\[
Y_k=\sum_p w_p x_p e^{-j2\pi kp/P},\qquad
E|Y_k|^2=\sum_{p,q}w_p w_q^* C_{pq}e^{-j2\pi k(p-q)/P}.
\]

只有 \(C_{pq}=0\;(p\ne q)\) 时，才可简化为 \(\sum_p |w_p|^2\sigma_p^2\)。丢掉非对角项会把有色 Doppler 噪声底误算成平坦背景。连续接收 FIR 也可能让相邻 PRI 的输出共享输入样本。

FMCW 使用 `tx * conj(rx)`。共轭使输入协方差变为 \(C_x^*\)，随后还要传播本振权重；复协方差的虚部符号不能被绝对值图掩盖。PD/FMCW 在自己的相位约定下处理，不能为了让图形一样而修改观测相位。

## 2. 实际相关背景如何生成

创新 \(u_{m,p,n}\) 独立、零均值，\(E|u|^2=\sigma^2\)，I/Q 各占一半。指定单位对角 Hermitian 半正定矩阵 \(R=LL^H\) 和慢时间 FIR \(h\)：

\[
v_{m,p,n}=\sum_{\ell=0}^{H-1}\bar h_\ell u_{m,p-\ell,n},
\quad \bar h=h/\sqrt{\sum_\ell|h_\ell|^2},
\qquad x_{m,p,n}=\sum_jL_{mj}v_{j,p,n}.
\]

因此每个输入通道的总噪声功率仍为 \(\sigma^2\)。`ThermalNoise` 或 `SNRNoise` 决定该功率；相关节点改变二阶结构，不把每次随机实现重新缩放到恰好等于期望功率。复数 FIR 系数可以产生不对称的慢时间功率谱。

噪声在采集前已存在，负绝对脉冲索引提供平稳预历史。算法版本为 `Philox-signed-pulse-v1`，有符号脉冲 \(p\) 映射为非负计数 `2*p`（非负时）或 `-2*p-1`（负时）。种子、具名流、通道和绝对脉冲决定创新；修改传输块大小不重新生成另一份噪声。未指定种子时每个采集会话只取一次熵，结果的 `resolved_noise_seed` 允许随后复现。

噪声的平稳预历史与接收机 FIR 的启动条件分开：接收机可以从零状态启动，首次启动区仍然无效。普通前端会话按所选 `SNRNoise` 参考范围计算功率；跨块 `window` SNR 应使用 `StreamingSimulationSource` 的全局参考遍历，不能逐块重新标定参考。

## 3. Python 与配置入口

```python
from radarforge import (
    ContinuousReceiverStage,
    CorrelatedNoiseStage,
    FrontendPipeline,
    PointTarget,
    PulsedLFMRadar,
    ReceiverChain,
    Scene,
    SNRNoise,
    UniformLinearArray,
    WaveformStage,
)

radar = PulsedLFMRadar(
    10e9,
    0.4e6,
    2e-6,
    8e-6,
    16,
    2e6,
    16,
    rx_array=UniformLinearArray(2, 299792458 / 10e9 / 2),
)
frontend = (
    FrontendPipeline()
    .with_step("waveform", WaveformStage(sample_full_period=True))
    .with_step(
        "noise",
        CorrelatedNoiseStage(
            slow_taps=(0.5, 1, 0.4j),
            channel_correlation=((1, 0.6j), (-0.6j, 1)),
            joint_statistics=True,
        ),
    )
    .with_step(
        "receiver",
        ContinuousReceiverStage(
            ReceiverChain(taps=(0.25, 0.5, 0.25)),
        ),
    )
)
result = radar.simulate(
    Scene([PointTarget(300)]),
    frontend=frontend,
    noise_seed=2026,
    noise=SNRNoise(snr_db=0, reference="fixed", reference_power=1, power_unit="normalized"),
)
model = result.components["rdm"].joint_covariance
# PD 原始接收 (2,16,16)，full 脉压/RDM (2,16,19)。
selected = model.covariance_at([[0, 8, 7], [1, 8, 7]])
variance = model.variance([[0, 8, 7]])
```

此处 `snr_db=0` 与固定参考功率 1 共同指定输入噪声功率 1；它不表示目标、全接收窗或输出检测单元的 SNR 均为 0 dB。

已有 TOML 仿真配置可增加：

```toml
[frontend.noise]
kind = "correlated_noise"
slow_taps = [0.5, 1.0, [0.0, 0.4]]
channel_correlation = [[1.0, [0.0, 0.6]], [[0.0, -0.6], 1.0]]
joint_statistics = false
```

复数以 `[实部,虚部]` 表达。`joint_statistics` 默认关闭，仅控制独立解析模型，开关前后实际 IQ 必须相同。几何配置和噪声节点不能同时指定空间相关矩阵。通道数不一致、非法相关矩阵和非有限系数会报错。

## 4. 查询 API、资源与单位

| 接口 | 输入与输出 |
|---|---|
| `white(variance, shape, origin=..., stream=...)` | 创建独立创新根；总 IQ 方差可广播到 shape |
| `scale(weights, conjugate=False)` | 复乘或共轭复乘，保留相位方向 |
| `fir(taps, axis=...)` | 指定轴的 full 因果卷积 |
| `select(start, stop, step, axis=...)` | 明确裁剪、抽取及阵元选择 |
| `fft(axis=..., shift=...)` | 未归一化 FFT；窗和归一化另用 scale |
| `matrix_transform(matrix, axis=...)` | 通道混合或指定轴线性变换 |
| `covariance_at(indices)` | K 个坐标的 K×K 复协方差 |
| `variance(indices=None)` | 选定单元方差；无索引时返回与观测同 shape 数组 |
| `project(weights)` | 对 `z=qᵀy` 返回输出复协方差；计算常规 `wᴴy` 波束时传 `w.conj()` |
| `concatenate_time(other)` | 二维通道×时间模型按绝对创新索引拼接 |
| `compact()` | 把短历史压成创新因子，裁掉全零时间列 |

模型始终保留通道轴，包括旧单通道二维结果。原始物理 IQ 为 √W 时，协方差单位为 W；归一化 IQ 对应归一化功率。经过未归一化滤波/FFT 的数值含相应增益，不再直接称为接收输入端功率。

查询沿变换树反传权重，得到创新因子 \(F\)，再计算 \(FF^H\)，不创建整个数据立方体的平方尺寸矩阵。查询仍有工作量：默认工作区估算上限 **64 MiB**，全图方差默认最多 **4096 个输出**。选定少量单元也受输入规模影响。直接查询可显式指定 `memory_budget_bytes`、`max_outputs`；预算不足时在查询数组创建前拒绝。

内置前端启用联合评估后会请求阶段全图方差，因此超过这些限制的调用会明确报错，不静默改用独立噪声公式。大规模实际观测可用 `joint_statistics=False` 运行；缺少适用模型的精确 SNR 留空。下一步需要结构化批量查询与独立评估调度，不能把本实现当作任意规模协方差引擎。

## 5. 状态、文件和来源隔离

```mermaid
flowchart LR
    U[具名绝对创新] --> N[实际相关接收 IQ]
    N --> F[混频 / 连续接收 / 距离处理]
    F --> R[RangeProfileBlock]
    R --> P[统一后端检测和测角]
    U -. 模型系数 .-> C[联合变换树]
    C -. 同样的线性变换 .-> E[解析方差 / 复协方差 / 仿真 SNR]
    F -. 实际状态 .-> S[前端观测记录]
    C -. 独立评估附件 .-> S
```

相同创新流、通道和绝对采样索引表示相同随机量；重叠的前后块不能视为独立。连续接收只保存 FIR 所需的短输入历史，并将其统计树压缩为创新因子，避免父节点链随任务时长增长。实际 FIR 状态与信号/噪声统计历史分别保存。

联合模型采用版本 1 的数组/基本类型编码，随 `include_evaluation=True` 写入前端记录；读取评估须显式设置 `read_evaluation=True`。默认不读评估、删除评估附件或更换后端算法，都不改变已经保存的观测。文件不会通过联合模型导入 Python 类或执行回调。

普通 `RangeProfileBlock` 不携带联合真值模型。当前解析 RDM 评估通过完整 `simulate()` 采集实现；运行器跨多个传输块组装 CPI 时，尚未自动拼装可独立保存的 CPI 联合评估附件。前端分块输出方差和文件续算已验证，实际 `RadarRun` 处理不依赖它们。

仅支持 proper 创新经整体线性或共轭线性变换；混合非零 `x` 与 `conj(x)` 分支需要额外伪协方差，当前明确拒绝。ADC/限幅沿用实际输出、无噪声参考和残差，不传播虚假的独立加性高斯模型。

## 6. 可复现实验与读图

```bash
uv run --extra viz python examples/20_joint_noise.py
```

默认 PD/FMCW 各有 **2048 次独立标定采集和 2048 次独立验证采集**，无目标，两个通道、16 脉冲、全 PRI 16 个原始快时间样本。PD 距离像/RDM 为 `(2,16,19)`；FMCW 因接收启动区固定门，距离像/RDM 为 `(2,16,5)`。慢时间 Hann 窗、接收 FIR、空间矩阵及随机种子全部记录在 `artifacts/joint-noise/<实验ID>/report.json`。

| 图 | 观察内容与理论预期 | 异常先查 |
|---|---|---|
| `doppler-noise.png` | 解析曲线与独立平均功率接近；忽略跨脉冲项的平线失配 | 慢时间滤波、窗、共轭方向及 FIR 边界 |
| `complex-covariance.png` | 查询单元的相关幅度、虚部及归一化误差；PD/FMCW 空间虚部符号可相反 | 通道顺序、IQ 共轭、选区与随机独立性 |
| `cfar-background.png` | 独立背景公式及经验标定在固定 CUT 的实测超限率和 Wilson 区间 | 标定/验证流、背景非平坦性、训练单元相关 |

这些图显示噪声功率、相关性和无目标虚警统计，不标作目标 SNR 或角度伪谱。CFAR 使用通道 0，训练窗 `(2,1)`、保护窗 `(1,0)`；CUT 在采集前按声明模型确定，之后保持固定。经验门限从独立标定观测的 CUT/背景比获得，验证集不参与门限选择。其有限样本秩保证及条件 Pfa 的区别见 [统计验收](statistical-validation.md)。固定 CUT 的结果不能推广到整张非平坦 RDM，更不能证明 10⁻⁶ 级别虚警率。

测试另用独立构造的稠密前向矩阵逐项核对联合协方差，覆盖复权重、共轭、跨 PRI FIR、重叠创新和短历史压缩；完整前端测试覆盖分块、种子、保存续算与删除评估。个人学习可重点复核上述双重求和中 `p != q` 项的作用，学习进度不作为产品验收门槛。
