# 第五轮：看清噪声在哪里，SNR 在哪里测量

本轮交付了各阶段分量保留、明确统计范围的 SNR 报告、指定 SNR 实验模式，以及统一参考的对照图。继承 [第四轮功率模型](04_power_noise.md)，数学约定见 [conventions.md](../conventions.md)，设计决策见 [ADR-006](../adr/ADR-006-snr-components.md)。

## 运行与目录职责

```bash
uv sync --locked --all-groups --extra viz
uv run --extra viz python examples/05_snr_components.py
uv run pytest tests/integration/test_snr_components.py tests/theory/test_snr_reference.py
```

- `noise.py`：物理热噪声与指定 SNR 配置，共用复白噪声生成器。
- `propagation.py`：先相干叠加回波，再解析噪声参考并加入一次接收噪声。
- `processing.py`：DSP 与匹配滤波的解析噪声方差。
- `radar.py`：分别处理信号和噪声，组装接收结果、FFT 方差与报告。
- `results.py`：分量、选区统计及兼容字段。
- `plotting.py`：统一参考色标和解析噪声参考图，不估计检测门限。
- `examples/05_snr_components.py`：长期保留的 64 种子验证及教学图；输出位于忽略目录 `artifacts/`。

## 原理：处理的不是一个抽象 SNR 数字

输入为 `x=s+n`。匹配滤波和 FFT 满足可加性，因此可以分别求 `Hs`、`Hn`，再得到 `Hx=Hs+Hn`。FMCW 的 `LO*conj(x)` 对复数是共轭线性，但同样保持可加性。这样一次仿真即可同时看到无噪回波、真实噪声实现和实际接收数据。

白噪声输入方差为 Pn 时，某个输出单元 `y_j=sum_i h_ji*x_i` 的噪声方差为：

```text
V_j = E|n_out,j|² = Pn * sum_i |h_ji|²
```

这里平方权重求和包含窗函数和实际输入支撑范围。因此脉压全卷积边缘的噪声功率更低；慢时间加窗后的增益也不能简单写成脉冲数。每个单元的方差可以直接计算，不必除以该单元本次随机抽到的噪声功率。

## 结果接口与单位

```python
# result 来自 radar.simulate(...)
signal = result.signal
noise = result.noise
received = result.received  # signal + noise；也是原有 rx_baseband
input_times = result.input_fast_times_s

raw = result.components["rx_baseband"]
rdm = result.components["rdm"]
expected_variance = rdm.expected_noise_power
```

| 阶段键 | 数据形状 | 含义与尺度 |
|---|---|---|
| `rx_baseband` | `(n_sweeps, n_fast)` | 原始接收级；物理标定时 IQ 为 √W |
| `range_compressed` | `(n_pulses, n_fast+n_template-1)` | PD 全卷积；含模板增益，未除以 N |
| `dechirped_if` | `(n_chirps, n_fast)` | FMCW IF；单位模本振保持噪声功率 |
| `rdm` | `(n_sweeps, n_range)` | 未归一化 FFT 输出，包含窗及积累增益 |

每个阶段均有 `signal`、`noise`、`received`、`expected_noise_power` 和 `power_unit`。前三项为同形 `complex128`；方差可为标量、一维或二维可广播数组。物理标定下各级平方模仍使用 W 这一功率尺度，但处理后含数字滤波增益，不能不经归一化就解释为接收天线口的功率。归一化实验用 `normalized`，不写成 W。

原 `rx_baseband`、`range_compressed`、`dechirped_if`、`rdm.data` 继续表示接收结果，与对应分量字段共享数组，不额外复制。`retain_components=False` 时分量字典为空、顶层 signal/noise 为 None，接收数据和全数组统计仍可用；目前它降低结果持有的内存，不保证降低运行峰值内存或 DSP 计算量。

## 怎样选择 SNR 的统计范围

`result.snr_reports[stage]` 默认统计完整阶段数组。对每个选区分别计算：

```text
Ps = mean(|signal|²)
Pn_expected = mean(expected_noise_power)
Pn_measured = mean(|noise|²)
expected_snr_db = 10log10(Ps/Pn_expected)
measured_snr_db = 10log10(Ps/Pn_measured)
```

这是平均功率之比，不是逐点 dB 的平均。完整接收窗口包含关断区；完整脉压数组包含全卷积边缘；完整 RDM 包含全部距离与速度。**整张 RDM 的平均功率比不是目标单元的处理增益。**

若需测量目标单元，先根据真值位置或独立预设规则选定 mask，再给出范围说明：

```python
import numpy as np

stage = result.components["range_compressed"]
range_index = int(np.argmin(abs(result.rdm.range_axis_m - target_range_m)))
mask = np.zeros(stage.signal.shape, dtype=bool)
mask[:, range_index] = True
report = stage.snr_report(mask, scope="已知目标距离单元，跨全部脉冲")
```

报告含 stage、scope、sample_count、power_unit、三种功率和两种 SNR。单个元素的选区不返回 `measured_snr_db`，可读取解析 SNR，或像本轮示例一样对多个独立随机种子的同一单元统计噪声功率。`sample_count` 是元素数，经过滤波后不保证独立。空 mask 报错；0/0 为 None，有信号无噪声为 +inf，纯噪声为 -inf。含无穷值的报告如需严格 JSON，应显式转换；本轮示例采用有限噪声场景并以 `allow_nan=False` 导出。

多目标场景中的 signal 是相干总信号。该报告没有把其他目标算作干扰，因此是场景信号/噪声比，不是某目标的 SINR，也不是检测后置信度。

## 物理模式和实验模式

物理模式继续使用：

```python
noise = ThermalNoise(source_temperature_k=290, noise_figure_db=3)
result = radar.simulate(scene, link_budget=budget, noise=noise, noise_seed=42)
```

实验模式由参考功率推算噪声：`Pn=Pref/10^(snr_db/10)`。接收信号本身不缩放；实际随机噪声不被强制归一化为 Pn。

```python
from radarforge import SNRNoise

# 归一化或物理场景均可：包含整个原始窗口及占空比。
noise = SNRNoise(snr_db=-10, reference="window")

# 精确指定原始矩阵中的选区；mask 必须与 rx_baseband 同形。
noise = SNRNoise(snr_db=-10, reference="mask", reference_mask=mask)

# 某个目标的 t=0 开启期预算；需要物理 link_budget 和目标 RCS。
noise = SNRNoise(snr_db=-10, reference="target_t0", target_index=0)

# 固定外部物理参考，适用于距离或 RCS 扫描；归一化实验须改单位。
noise = SNRNoise(
    snr_db=-10,
    reference="fixed",
    reference_power=1e-12,
    power_unit="W",
)
result = radar.simulate(scene, link_budget=budget, noise=noise, noise_seed=42)
```

上面的 `mask` 必须为**原始接收级**选区，不能直接使用前文脉压后的 mask。`reference` 强制显式提供，防止把开启期 SNR 与完整窗口 SNR 混用。window/mask 遇到零参考信号会报错；fixed 可在空场景运行纯噪声实验。

`metadata` 记录噪声模型、所设 SNR、参考阶段与说明、解析参考功率、参考单位、选区样本数/shape 或目标索引，以及期望输入噪声功率。mask 本身不写入 metadata，应随实验脚本保存；已解析的参考功率和噪声功率仍可用于复现本次噪声。

距离扫描时，target_t0/window/mask 都会在每次仿真重新计算参考功率，因此可能维持所设 SNR。fixed 或 ThermalNoise 保持噪声水平，使 R⁻⁴ 衰减体现在 SNR 上。两者服务于不同实验问题，必须在报告中说明。

## 图一：各级 SNR 与固定参考

![各阶段 SNR](../../artifacts/05_snr_stages.png)

运行示例后生成该图。目标位于约 599.585 m，fs=16 MHz，脉宽 8 μs，128 个脉冲，慢时间 Hann 窗。目标开启期输入 SNR 设为 −12 dB。

| 观察 | 理论预期 | 异常时优先检查 |
|---|---|---|
| 输入实部及 ±1σ 噪声带 | 开启区外仍有噪声，I 分量方差为 Pn/2 | 是否只在回波非零处加噪，是否漏掉 I/Q 的 1/2 |
| 跨脉冲平均距离剖面 | 远离目标的接收功率接近解析噪声曲线 | 输出是否统一除以 N²；卷积边缘是否计入 |
| 各级 SNR | 目标单元因相干积累改善，Hann 窗带来权重损失 | mask 是否按真值选取；是否误把整个 RDM 平均作为峰值增益 |
| 距离扫描 | 固定参考距离翻倍下降 12.04 dB；重新标定保持 −12 dB | 噪声配置是否每次重算参考功率 |

本机 64 个独立种子（100～163）的结果：

| 范围 | 解析 SNR | 统计 SNR |
|---|---:|---:|
| 输入开启期样本 | −12.000 dB | −11.995 dB |
| 脉压目标距离单元、跨脉冲 | 9.071 dB | 9.127 dB |
| 已知 RDM 目标单元、跨 64 次实现 | 28.348 dB | 28.789 dB |

误差条是噪声功率样本均值的近似 95% 区间转换到 dB 后的结果，不是单次噪声单元的波动范围。RDM 单单元每次提供一个随机噪声功率，因此统计误差比输入处大。完整矩形脉冲理论脉压增益为 10log10(128)=21.072 dB；采样边界的有限精度带来约 0.001 dB 偏差。Hann 慢时间增益按 `|sum(w)|²/sum(|w|²)` 计算，而非直接取 128。

## 图二、三：统一尺度的 RDM 分量

![PD 分量对照](../../artifacts/05_pd_components.png)

![FMCW 分量对照](../../artifacts/05_fmcw_components.png)

每图三列分别为纯信号、本次噪声、接收结果；白十字是目标真值，不是检测输出。PD 使用指定 SNR 模式，FMCW 使用 ThermalNoise，二者共用同一结果与绘图协议。

上排三幅图使用同一个纯信号峰值作功率参考。下排使用同一个逐单元解析噪声方差作参考，色标固定。下排左图表示场景纯信号/期望噪声；中图显示随机噪声功率的波动；右图是含交叉项的观测功率/期望噪声，不能直接称为纯信号 SNR。

观察目标位置是否一致、纯噪声图有无虚假目标结构，以及加噪后旁瓣是否被遮盖。PD 匹配滤波后距离噪声相关，出现条带并不自动表示错误；慢时间速度单元宽度由 CPI 决定，图中的块状单元也不是插值错误。若噪声图出现固定目标轮廓，优先检查是否把 signal 混入 noise；若每幅图看起来都同样亮，检查是否又分别按自身峰值归一化。

无噪声时下排显示“无定义”；局部零方差单元留空，不用极小分母制造虚高数值。纯噪声功率比在线性域均值为 1，并不意味着对 dB 求平均等于 0。

## 验收与仍需复习的问题

理论与集成测试覆盖分量可加性、旧字段兼容、保留开关、四种 SNR 参考、零信号和非法选区、固定噪声距离扫描、矩形脉冲处理增益、fs 翻倍后的输入/输出 SNR，以及统一色标的数学定义。通过逐个输入基向量经过 DSP 并累加输出能量，独立验证 PD/FMCW 的全部 RDM 单元解析方差，包含窗与边缘。

2026-10-16 本地验收：锁定依赖同步成功，Python 3.11 下 75 项测试通过（本轮新增 28 项）；Ruff 检查/格式检查、Cargo 格式/Clippy 和 2 项 Rust 测试通过。新示例及两个双目标示例运行成功，三张教学图已检查中文、色标、坐标和曲线。未执行远端 CI；未新增 Python 依赖，现有 uv.lock 保持有效。新增测试是长期回归测试，本轮未遗留临时测试脚本。

1. 为什么全窗口输入 SNR 低于开启期 SNR，而同一个目标没有变弱？
2. 两个相反相位目标完全相消时，window 模式为什么不能标定有限 SNR？fixed 模式为什么可以？
3. 为什么给每个目标分别加噪声，会使场景目标越多接收机越吵？
4. 为什么处理后噪声方差必须用平方权重和，而信号峰值可能用权重和的平方？
5. 单次 RDM 单元的随机噪声恰好很小，能否据此声称算法提高了 SNR？

<details>
<summary>答案与复盘</summary>

1. 关断区拉低平均信号功率，而噪声遍布整个窗口。
2. 相消使参考信号功率为零；fixed 的参考来自外部，不依赖当前回波。
3. 同一物理接收机只有一个噪声过程，逐目标加噪会让噪声方差随目标数累加。
4. 独立零均值噪声的交叉期望为零，方差逐项相加；匹配信号的相位一致，幅度先相干相加。
5. 不能，应使用解析期望噪声或独立重复试验；本次实现的能量比不是稳定性能指标。

</details>

模型仍是离散白噪声和线性 DSP；有色噪声、非线性 ADC/AGC、重叠接收窗口的时间相关噪声及目标 SINR 分解尚未实现。
