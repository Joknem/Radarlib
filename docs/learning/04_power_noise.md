# 第四轮：RCS、绝对功率、热噪声与 SNR

本轮完成了从归一化复回波到输入端功率波的标定，并接入 PD/FMCW 全链路。公式与单位的规范定义见 [数学约定](../conventions.md)，模块边界见 [项目结构](../architecture.md)。

## 先预测，再运行

运行前先预测：距离翻倍后 IQ 幅度会变成多少？保持输入端噪声不变、脉宽翻倍，脉压后 SNR 会增加多少？相同 RCS、同一位置、相差 π 的两个散射点，回波能否直接相加功率？

```bash
uv sync --locked --all-groups --extra viz
uv run --extra viz python examples/04_power_noise.py
uv run pytest tests/theory/test_power_noise.py tests/integration/test_physical_radar.py
```

脚本和自动化理论测试长期保留；图像与 JSON 报告写入被 Git 忽略的 `artifacts/`。

## 数据在哪里发生变化

```mermaid
flowchart LR
    Target[目标距离、速度、RCS、散射相位] --> Echo[逐目标解析复回波]
    Wave[单位幅度波形] --> Echo
    Budget[发射功率、天线增益、损耗] --> Power[雷达方程 Pr]
    Target --> Power
    Power --> Echo
    Echo --> Sum[相干复数求和]
    Temp[源温度、噪声系数、采样率、seed] --> Noise[复高斯输入端等效噪声]
    Sum --> Add[相加得到接收 IQ]
    Noise --> Add
    Add --> PD[PD 匹配滤波与 Doppler FFT]
    Add --> FMCW[FMCW Dechirp 与二维 FFT]
    PD --> Result[SimulationResult 与预算 metadata]
    FMCW --> Result
```

## 公共 API 速查

| 入口 | 作用与单位 | 数据与约束 |
|---|---|---|
| `PointTarget(..., rcs_m2=σ)` | 常数 RCS，m² | 标定模式必填，允许零，拒绝负数及非有限值 |
| `rcs_dbsm_to_m2(x)` / `rcs_m2_to_dbsm(x)` | dBsm 与 m² 转换 | 标量或数组，零面积对应 -inf dBsm |
| `RadarEquation(Pt, tx_gain_db, rx_gain_db, system_loss_db)` | 发射开启期 W、天线功率增益 dB、信号损耗 dB | Pt≥0，损耗≥0，参数有限 |
| `budget.received_power_w(R, σ, fc)` | 接收开启期功率 W | R>0、fc>0、σ≥0，支持 NumPy 广播 |
| `ThermalNoise(Tsource, noise_figure_db)` | 源温度 K、接收机噪声系数 dB | 均非负；等效输入温度包含接收机附加噪声 |
| `noise.power_w(B)` | 等效带宽 B 内热噪声 W | B>0；仅预算，不生成带限噪声 |
| `noise.sample(shape, fs_hz, seed)` | 全复采样带宽白噪声 | `complex128`、指定 shape；I/Q 各半功率 |
| `radar.simulate(scene, link_budget=..., noise=..., noise_seed=...)` | PD/FMCW 共用标定参数 | 噪声须与标定模式一起启用；默认行为兼容 |
| `snr_db(Ps,Pn)` | 同级功率比转 dB | 广播数组；拒绝 0/0 |
| `measure_snr_db(clean,noisy,mask=None)` | 已知真值的实测 SNR | 同形有限非空数组；mask 必须是同形布尔数组 |

低层 `simulate_point_target_echo` / `simulate_scene_echo` 也接受 `link_budget`；`simulate_pd_receive` / `simulate_fmcw_receive` 另接受 `noise`、`noise_seed`。非单位波形幅度或非单位散射模长会让发射功率/RCS 被重复计入，因此标定模式明确报错。

`SimulationResult.metadata` 记录 `amplitude_model`、`iq_unit`、`fs_adc_hz`、`link_budget`、`noise`、`noise_seed`、`noise_power_w`、`noise_bandwidth_hz`、`noise_stage`，以及 `target_link_budgets_at_t0`。逐目标列表含初始距离、RCS、开启期接收功率和输入 SNR。预算和实际接收窗口的平均值是不同统计量。

## 图一：功率、距离、RCS 和复噪声

![功率与噪声](../../artifacts/04_power_noise.png)

该图需运行示例后生成。天线收发增益各 20 dB，载频 10 GHz，噪声系数 3 dB。

| 子图 | 观察与理论预期 | 异常时优先检查 |
|---|---|---|
| 左上：距离与 IQ 幅度 | 双对数斜率为 -2；距离翻倍幅度变 1/4 | 是否把 Pr 直接乘到 IQ，是否重复衰减 |
| 右上：距离与接收功率 | 距离翻倍下降 12.04 dB，噪声水平不随目标距离变化 | dB 转换、R 的单位、天线增益是否重复计算 |
| 左下：RCS 与接收功率 | Pr 与 σ 成正比，IQ 与 sqrt(σ) 成正比 | dBsm 是否用了 20log10、相位是否混入 RCS |
| 右下：I/Q 分布 | 除以 sqrt(Pn/2) 后分别为标准正态 | I/Q 是否各自使用完整 Pn、是否强制缩放随机样本 |

图中的橙色点来自实际回波评价；理论线来自功率预算。绝对数值另由独立手算测试验证，避免只比较共享同一公式的两条路径。

## 图二：输入 SNR 与脉压增益

![SNR 与匹配滤波增益](../../artifacts/04_snr_gain.png)

| 子图 | 观察与理论预期 | 异常时优先检查 |
|---|---|---|
| 左上：PD 原始 IQ | 开启期间输入 SNR 为 -8 dB，关断区仍有噪声 | 是否仅给非零回波加噪声、是否把关断区算入开启期 SNR |
| 右上：脉压输出 | 目标在约 599.585 m 形成峰，图中输出除以模板长度 N | 共轭反转、全卷积延迟轴、模板是否匹配 |
| 左下：处理增益 | 脉宽翻倍约增加 3.01 dB，增益为 10log10(fs*T) | 输入带宽选取、是否用峰搜索产生统计偏差 |
| 右下：FMCW 距离 FFT | IF 噪声进入 FFT；图中除以 Hann 窗的权重和 | 本振幅度、FFT 归一化和窗噪声增益 |

FMCW 图的 dBm 是窗相干增益归一化后的单频点功率，噪声带宽受窗和 FFT 长度影响；它不是整个 IF 频带的总噪声功率。该图用于展示噪声传播，不作为自动 SNR 估计器。

实验以 fs=16 MHz、Tsource=290 K、NF=3 dB 设置噪声；通过雷达方程确定 Pt≈0.578086 W，使 σ=1 m²、R≈599.585 m 的开启期理论输入 SNR=-8 dB。每个脉宽使用 1024 个独立脉冲噪声实现，在**同一个已知目标距离单元**统计输出误差，不先寻找最大噪声峰。

| 脉宽 | 实测输入 SNR | 实测输出 SNR | 实测增益 | 理论增益 |
|---|---:|---:|---:|---:|
| 4 μs | -8.023 dB | 9.976 dB | 17.999 dB | 18.062 dB |
| 8 μs | -7.995 dB | 13.205 dB | 21.200 dB | 21.072 dB |
| 16 μs | -8.001 dB | 16.064 dB | 24.065 dB | 24.082 dB |

差异来自有限次数随机试验。噪声功率按概率分布生成，不强制每次等于期望；固定 seed 让差异可复现。本轮还修正了 FMCW 浮点周期边界和采样末端问题，防止有效窗口内本振被错误关断，从而丢失 IF 噪声样本。

## 理论与集成验收

长期测试覆盖独立绝对雷达方程、R⁻²/R⁻⁴、RCS 平方根幅度、运动中幅度与相位、kTBF 与非标准源温度、复噪声均值/方差/相关性、随机种子及全局 RNG 隔离、SNR 边界和占空比、矩形匹配滤波理论增益。集成测试覆盖 PD/FMCW 标定、旧默认行为、空场景噪声、零噪声、零 RCS、相干相消、IF 噪声功率和参数拒绝行为。

新增功能仍在 NumPy 参考后端；本轮没有声称完成 Rust 加速、接收机模拟滤波或 RCS 起伏。保留纯公式与传播层分离，有利于下一轮逐采样移植。

2026-10-16 本地验收：Python 3.11 下 47 项测试通过（新增 30 项）；Ruff 静态检查与格式检查通过；Cargo 格式、Clippy 和 2 项 Rust 测试通过。两张中文科学图已人工检查文字与曲线，复现参数保存在生成的 JSON 报告中。CI 继续使用锁定依赖运行 Python 3.11/3.12/3.13；此记录不代表远端 CI 已执行。

## 复盘与自测

本轮代码已验证“RCS→功率→复幅度→相干叠加→噪声→DSP”的关系；下面的题目用于确认你掌握到哪一步，不把测试通过等同于学习完成。

1. 距离翻倍而 RCS 变成原来的四倍，IQ 幅度和接收功率各变多少？
2. 为什么 `n=sqrt(Pn)*(I+jQ)` 会让实测噪声比预算高 3.01 dB？
3. 源温度为 100 K、NF=10 dB 时，等效总温度是 1000 K 还是 2710 K？
4. 保持物理脉宽、回波功率和噪声谱密度不变，将 fs 翻倍，输入和脉压后 SNR 分别如何变化？
5. 两目标同位置且相差 π 时，metadata 的两个单目标 SNR 都很高，为什么场景中仍可能没有可见目标？

<details>
<summary>推导提示与答案</summary>

1. 幅度比例 sqrt(4)/2²=1/2；功率比例 4/2⁴=1/4。
2. I/Q 的方差各为 Pn，总方差变成 2Pn。
3. 100+290*(10-1)=2710 K。
4. B=fs 的输入 SNR 下降 3.01 dB，采样数翻倍的匹配增益增加 3.01 dB，理想输出 SNR 保持不变。
5. 预算没有包含另一目标的复相位；场景必须先做复数相干求和，再计算功率。

</details>

## 参考

- [MathWorks：雷达方程](https://www.mathworks.com/help/radar/ug/radar-equation.html)：单站功率预算、等效噪声温度和匹配滤波后的能量 SNR。
- [MathWorks：匹配滤波](https://www.mathworks.com/help/phased/ug/matched-filtering.html)：白噪声条件下的匹配滤波与最优 SNR。
