# 第六轮：接收 ULA、空间相位与 Bartlett 测角

## 本轮交付与阅读顺序

本轮把目标方位角接入真实的复数接收数据，并在 PD/FMCW 全处理链中保留接收通道。先运行示例看图，再阅读 `arrays.py` 的几何定义、`propagation.py` 的逐目标空间相位，最后阅读 `doa.py` 的三段短函数。

```bash
uv sync --locked --all-groups --extra viz
uv run --extra viz python examples/06_ula_bartlett.py
```

生成三张中文图和 `artifacts/06_ula_report.json`，均被 Git 忽略。示例和理论测试是长期教学资产，不是临时测试文件。

## 1. 角度如何进入通道相位

单发射机与接收阵元 0 位于原点，第 m 个接收阵元位置为 `(0, md, 0)`。+x 为正前方，方位角从 +x 朝 +y 为正，俯仰固定为 0：

```text
目标位置 = (R cosθ, R sinθ, 0)
接收路径 ≈ R - md sinθ
发射加接收的总路径 L_m ≈ 2R - md sinθ
相对通道 0 的载频响应 a_m(θ) = exp(+j 2π md sinθ/λ)
```

注意空间差分只有接收路径发生变化，因此是 `2π d sinθ/λ`，不能误写成 `4π d sinθ/λ`。双程系数已经出现在公共距离相位 `exp(-j4πR/λ)` 中。

当 `d=λ/2`，相邻通道相位差为 `π sinθ`。0° 时全部同相，+30° 时每通道递增 90°，−30° 时每通道递减 90°。单个复数相位只在模 2π 意义下可见；示例使用 `unwrap` 展开相位以观察斜率。

![原始接收与 FMCW IF 的空间相位](../../artifacts/06_channel_phase.png)

- **观察**：圆点来自仿真 IQ，实线来自上述公式，二者重合。
- **理论预期**：IF 使用 `tx*conj(rx)`，右图相位斜率与原始接收相反。示例相位误差小于 `1e-10` 度。
- **异常排查**：先看通道顺序，再看坐标正向和混频共轭，最后核对是否误乘双程系数。

## 2. 模型适用范围

当前是单 Tx、多 Rx、各阵元同增益的远场窄带模型。孔径 `D=(M-1)d`，应满足 `R≫2D²/λ`，且 `B D/c≪1`。各阵元使用公共包络时延和幅度，只保留路径差导致的载频相位，不生成逐阵元宽带包络时延。仿真不会自动替用户判断这些近似是否充分。

本例 10 GHz、8 阵元、半波长间距，孔径约 0.105 m，`2D²/λ≈0.735 m`；目标约 600 m，8 MHz 波形的 `B D/c≈0.0028`，符合本次近似。

角度固定，目标仍可径向匀速运动；没有引入横向速度或角速度。该一维阵列也不能独立解出一般三维场景中的方位和俯仰。间距超过半波长可能出现栅瓣，例如间距 λ 时 +30° 与 −30° 响应相同；即使半波长间距，±90° 两个端点也存在歧义。

## 3. Bartlett 的计算和归一化

选定同一观测范围，把所有通道的复数样本写成 `X.shape=(M,K)`，每列是一份空间快拍。设扫描角度数为 A：

```text
a(θ) = [1, exp(jΔφ), ..., exp(j(M-1)Δφ)]ᵀ
w(θ) = a(θ)/M
Y(θ,k) = w(θ)ᴴ X[:,k]                  # (A,K)
P(θ) = mean_k |Y(θ,k)|²                # (A,)
R̂ = X Xᴴ/K
P(θ) = a(θ)ᴴ R̂ a(θ)/M²
```

权重里的共轭转置补偿通道相位，`1/M` 保持匹配方向的单位幅度信号为单位幅度。代码不减慢时间均值，否则静止目标会被错误删除。

对于正前方单目标，令 `u=d sinθ/λ`，理论功率方向图为：

```text
P(θ)/Ps = |sin(Mπu)/(M sin(πu))|²
```

零分母处按连续极限取值。测试通过 `sinc` 比值独立验证完整方向图和第一零点。半波长间距时第一零点满足 `sinθ=2/M`。增加阵元数能扩大孔径、收窄主瓣；单纯缩小角度扫描步长不能使两个已合并的主瓣分开。

## 4. 可直接运行的公共 API

```python
import numpy as np
from radarforge import PointTarget, Radar, Scene, UniformLinearArray, bartlett_spectrum

fc = 10e9
array = UniformLinearArray(n_elements=8, spacing_m=299_792_458 / fc / 2)
radar = Radar.pulsed_lfm(
    fc_hz=fc,
    bandwidth_hz=8e6,
    pulse_width_s=8e-6,
    pri_s=32e-6,
    n_pulses=128,
    fs_adc_hz=16e6,
    n_fast_samples=320,
    rx_array=array,
)
result = radar.simulate(Scene([PointTarget(600, azimuth_deg=20)]))

# 教学中用真值预选距离；实际检测链应先检测，再选择候选距离单元。
ri = int(np.argmin(abs(result.rdm.range_axis_m - 600)))
snapshots = result.range_compressed[:, :, ri]  # (8,128)，同一距离、全部脉冲
spectrum = bartlett_spectrum(snapshots, array, fc, np.linspace(-60, 60, 1201))
print(spectrum.scan_angles_deg[np.argmax(spectrum.power)])
# 有目标的这个示例可取最大峰；纯噪声不能这样宣称检测到目标。
```

| 接口 | 输入与返回 | 行为 |
|---|---|---|
| `UniformLinearArray(M, spacing_m)` | 阵元数、米制间距 | M≥1；`positions_m` 返回 `(M,3)` 的独立数组 |
| `array.steering_vector(angle, fc_hz)` | 标量或一维角度 | 返回 `(M,)` 或 `(M,A)` complex128，单位模 |
| `PointTarget(..., azimuth_deg=0)` | 度制方位角 | 有限且在 [-90,90]；旧调用保持 0° |
| `radar` 配置的 `rx_array` | ULA 或 None | None 保留旧二维协议；显式单阵元也保留通道轴 |
| `beamform_bartlett(X, array, fc, angles)` | `(M,K)` → `(A,K)` | 返回各扫描方向的复数波束样本 |
| `bartlett_spectrum(X, array, fc, angles)` | `(M,K)` → `BartlettResult` | `power` 为线性功率，记录快拍数和相位约定 |
| `beamform_bartlett_components(part, array, fc, angles)` | 选区三分量 `(M,K)` | 返回 `(A,K)` 分量，传播独立通道解析噪声方差 |
| `plot_bartlett(spectrum, ...)` | 从 `radarforge.plotting` 导入 | 返回 figure/axis；多条曲线传相同 `reference_power` |

测角不接受隐式的一维快拍，单快拍须写成 `x[:, None]`。通道数不符、空快拍、非有限数据、非法载频或角度抛出 `ValueError`。不会把三维数组自动展平成空间快拍。

FMCW 的原始接收使用 `phase_convention="receive"`；IF 和 RDM 必须使用 `"conjugated"`。可以从 `result.metadata["spatial_phase_conventions"][stage]` 读取约定。

```python
# 已得到 FMCW result，并由检测或真值选好 vi、ri：
x = result.rdm.data[:, vi, ri, None]  # 单帧单个 RDM 单元，K=1
spectrum = bartlett_spectrum(
    x,
    array,
    fc,
    np.linspace(-60, 60, 1201),
    phase_convention=result.metadata["spatial_phase_conventions"]["rdm"],
)
```

## 5. 单目标、双目标与快拍范围

![单目标和双目标角度谱](../../artifacts/06_bartlett_spectra.png)

前三图从 **PD 脉压后同一已知距离单元、全部 128 个脉冲**选取快拍，M=8。三条曲线分别使用纯信号、本次噪声和含噪接收数据，并共用该面板纯信号峰值作为参考；灰色点线是解析期望噪声底。输入 SNR 以单阵元开启期单位信号功率为参考，固定为 −10 dB。相同噪声种子和预算用于所有场景，不按每张图重新设置 SNR。

- **单目标 +20°**：主峰位于 +20°，其余起伏为阵列旁瓣。
- **双目标 −25°/+20°**：显示两个主峰。固定种子下本例含噪峰约为 −25.1°、+20.0°，偏差包含有限噪声、另一目标旁瓣和扫描网格影响。
- **双目标 −2°/+2°**：主瓣合并，峰约在 0°；不能因为真值有两个目标，就把第二高的旁瓣当成第二目标。
- **右下 FMCW 图**：选一个已知距离—速度单元，只有一个空间快拍。正确约定峰在 +20°，错误约定镜像到 −20°。此图两条含噪曲线共用正确约定的接收谱峰值参考。

双目标示例使用相反的约 ±10.979 m/s 径向速度，对应慢时间的相反整数 Doppler 频点，跨整个 CPI 的交叉项接近零。它演示的是**同一距离单元上的多脉冲角度谱**，没有宣称两目标在同一个 Doppler 单元。

如果两个固定散射目标具有完全相同的距离和速度，回波可能完全相干，Bartlett 仍能计算，但必须保留交叉项。两源谱通常不等于两个单源功率谱相加，峰值也可能偏移；本轮理论测试专门验证这一点。以后加入子空间方法时，还要处理相干源造成的秩亏。

**异常排查顺序**：空间相位符号 → 选定距离与快拍范围 → 阵列孔径/间距 → 相干交叉项 → 噪声。把图中每个局部峰都解释成目标，是首先要避免的错误。

## 6. 噪声、功率与阵列 SNR

`link_budget` 的接收功率和 `rx_gain_db` 是**单阵元**输入预算，不包含数字波束成形增益。各阵元噪声独立，功率均为 Pn；没有为每个目标重复加接收机噪声。

对匹配方向的单目标，采用 `w=a/M`：

```text
输出信号功率 = Ps
输出噪声功率 = Σ|w_m|² Pn = Pn/M
输出 SNR = M Ps/Pn
阵列增益 = 10log10(M) dB
```

这一增益来自独立噪声的空间平均。若所有通道复制同一个噪声序列，上述理论就不成立。对各通道功率不同但仍独立的噪声，分量接口使用 `V_out(θ,k)=Σ_m |w_m(θ)|² V_mk`。

![阵元数与阵列增益](../../artifacts/06_array_snr.png)

- **观察**：每翻倍阵元数，解析 SNR 提升约 3.01 dB；单次噪声测量在理论附近波动。
- **理论预期**：M=8 相对同级单通道提升 9.03 dB；本例脉压后空间输入约 11.071 dB，形成 +20° 波束后约 20.102 dB。图中 `max_theory_error_db` 是阵列增益误差，接近浮点舍入量级，不是近场模型误差。
- **异常排查**：先检查是否共用了噪声序列、是否正确使用 `1/M`，再看 SNR 是否在相同处理级和选区比较。

完整窗口 SNR 默认跨通道、慢时间和快时间求平均，包含占空比；它不是波束输出 SNR。`SNRNoise(reference="mask")` 的 mask 必须与完整三维原始 IQ 同形。Bartlett 输出可对单个角度行调用 `snr_report`，注明距离、快拍和角度范围；各扫描波束的噪声彼此相关，不能把 A 个波束当作 A 份独立实验。

## 7. 数据与绘图兼容性

| 阶段 | 无 `rx_array` | 有 `rx_array` |
|---|---|---|
| 原始接收、FMCW IF | `(P,N)` | `(M,P,N)` |
| PD 脉压 | `(P,N+L-1)` | `(M,P,N+L-1)` |
| RDM | `(D,R)` | `(M,D,R)` |
| 三分量 | 与同级数组相同 | 与同级数组相同 |

时间和距离/速度坐标轴仍由所有通道共享。`plot_rdm`、`plot_rdm_components` 对多通道结果要求显式 `channel=0` 等参数。原有二维 CFAR 也应传入 `result.rdm.data[channel]`，不会自动把通道轴当作速度。

## 8. 理论验收与复盘

本轮测试覆盖：独立球面路径与远场符号对照、解析阵列因子和第一零点、快拍功率与协方差表达等价、非相干双源功率和、相干交叉项、正交基噪声的精确 `Pn/M`、栅瓣与单阵元极限、空场景与非法参数，以及 PD/FMCW 各级空间相位、噪声独立性、分量保留和旧接口兼容。

检查命令见 README。验证结果：107 项 Python 测试通过（本轮新增 32 项），Ruff 检查与格式检查通过，Cargo 格式/Clippy 检查和 2 项 Rust 测试通过。三张图已人工检查中文、坐标、参考尺度与理论趋势。

本轮掌握：接收路径差的单程系数、导向矢量与共轭权重、快拍统计范围、孔径分辨率、FMCW 空间符号和独立噪声阵列增益。仍需复习：相干源与协方差秩、空间平滑、宽带阵列时延、阵列校准。

## 9. 五个自测题

1. d=λ/2、θ=30° 时，相邻接收阵元为什么相差 90°，不是 180°？
2. 为什么把角度扫描步长减小 100 倍，仍不能分开 −2°/+2° 的双目标？
3. 相同阵列下，原始 FMCW 接收测角正确，IF 却镜像，应该先检查什么？
4. M=8、输入各通道噪声功率为 Pn，单位响应 Bartlett 的噪声功率是多少？若噪声完全相同呢？
5. 单帧 RDM 的一个单元包含 8 个通道，究竟是 8 个快拍还是 1 个快拍？

<details>
<summary>参考答案</summary>

1. 单 Tx 固定，仅接收路径随阵元位置变化；Δφ=2πd sinθ/λ=π/2。
2. 扫描网格决定曲线采样密度，孔径决定常规波束主瓣宽度。
3. `tx*conj(rx)` 的空间共轭；IF/RDM 要使用 conjugated。
4. 独立噪声为 Pn/8。完全相同的噪声需要空间协方差，正前方同相求和时仍为 Pn，不能套用 9.03 dB 增益。
5. 一个 8 维空间快拍，K=1。若要多快拍，必须另选时间/帧或定义合法的统计集合。

</details>
