# 算法、物理假设与诊断

## 共用处理链

```mermaid
flowchart LR
  Source[实际复数距离像] --> Calibration[通道校准 / TDM 解复用]
  Calibration --> Clutter[去均值 / MTI]
  Clutter --> Motion[距离走动补偿]
  Motion --> FFT[复数 Doppler FFT]
  FFT --> Align[TDM 时间相位补偿]
  Align --> Detection[单通道或显式多通道统计检测]
  Align --> Snapshot[空间快拍 / 协方差]
  Detection --> Points[检测凝聚 / 点迹]
  Snapshot --> DOA[Bartlett / MVDR / 子空间方法]
  DOA --> Points
  Points --> Track[可选平面跟踪]
```

PD 的接收相位为 `exp(-j4πR/λ)`，远离目标 Doppler 为负；FMCW 使用 `tx*conj(rx)`，远离速度映射到正慢时间频率。共用 FFT 返回真实 Hz，速度由元数据换算；空间导向也保留这两个方向。

## 检测与统计范围

CA-CFAR 在 CUT 周围设置中心对称的保护区，训练区取均值。完整外窗必须有效，边缘阈值为 `inf`、检测为假。以训练掩码直接卷积，避免强保护值在“总和减保护和”中的消减误差。

`threshold_scale` 直接指定背景乘数。`pfa` 则在独立背景假设下标定乘数：单次复高斯样本的功率服从指数分布，CA 乘数为 `N(Pfa^(-1/N)-1)`；L 个独立等功率通道求和按 Gamma 统计用 F 分布标定。OS 使用第 k 个训练功率，按其次序统计分布求乘数，当前内置 OS 标定支持单次功率观测。

多通道检测器设置 `sum_channels=True` 时，检测统计量为各有效通道功率和。CA 可在声明
独立等功率通道时使用 Gamma/F 模型；OS 和 Trimmed 的多 look 分布由通道功率和改变，
只能使用同一通道配置下的独立 `threshold_scale`。不能把单通道 OS 的解析 Pfa 或单通道
Trimmed 倍率直接复制到阵列功率和。

`cfar_power_2d` 返回完整检测掩码、门限、背景估计与参考模型。多通道 Pfa 需要输入明确声明 `independent_equal_power`；不同通道增益或相关噪声应重新标定。脉压、加窗及滤波也会引入邻接单元相关性，因此配置里的名义 Pfa 不等于任意背景下实测的虚警率。理论测试在声明的独立模型下统计虚警率；相关噪声的协方差和滤波响应单独验收。

对于训练区含少量强旁瓣或局部杂波的情况，可显式选择 `method="trimmed"`。该方法删除训练功率最高的 `floor(trim_fraction*N)` 个样本，再对剩余样本求均值；它保持功率量纲，但没有解析 Pfa，必须使用独立完整观测通过 `calibrate_threshold()` 标定 `threshold_scale`。它不是默认检测器，也不能处理整个训练区都被污染的情况。实验图和边界测试见[上尾裁剪均值 CFAR](trimmed-cfar.md)。

凝聚使用二维 8 邻域连通分量，选择每簇最高功率单元，同时保留完整掩码。它解决相邻检测单元重复的问题；相连的两个主瓣可能合并，可替换检测/凝聚逻辑研究其他策略。

完整 PD/FMCW 前端的独立试验、CA/OS 成对比较、相关背景经验标定和失败观测保存见 [统计验收](statistical-validation.md)。报告区分固定 CUT 虚警率与全图虚警比例，不把相邻单元当成独立重复。

要快速比较三类 CFAR 在独立、相关、结构化和距离变化背景下的门限行为，可运行
[CFAR 背景统计矩阵](cfar-statistical-matrix.md)。该实验为每个背景/算法单独标定
`threshold_scale`，同时报告固定 CUT 虚警、全图虚警比例和 H1 条件检出率；它不能替代
完整 PD/FMCW 观测或真实杂波验收。

## 杂波与运动

一阶/二阶 MTI 为 `H(z)=(1-z^-1)^q`，幅度响应 `|2sin(πfd·PRI)|^q`。零频及 PRF 整数倍为盲频。首次与时序中断后的启动样本裁去 q 个，跨连续 CPI 保留输入历史。去均值按 CPI 计算，会同时抑制静止目标。

走动补偿把距离包络按显式速度与参考时间做复数分数样本移位；可选择是否补偿载频相位。
实现、数据形状和图形见[距离走动补偿](range-migration.md)。参数来自用户或外部估计，不能从
Scene 自动读取。FFT 插值通过补零限制周期卷绕，边界有效性同步更新。补偿属于所声明的匀速
径向模型，FMCW 的距离—速度耦合也需要单独分析。

## 测角与快拍

一维 Bartlett/MVDR/MUSIC/Root-MUSIC/ESPRIT 对已标定的远场 ULA 验收；二维 Bartlett/MVDR/MUSIC 使用三维阵元坐标，输出成对方位与俯仰，见[二维测角](direction-maps.md)。`estimate_covariance` 使用 `XXᴴ/K`；对角加载通用，现有前后向平均和空间平滑按 ULA 拓扑工作，不能直接套在二维孔径上。快拍数、有效阵元数和源数决定可识别子空间。

| 算法 | 统计量 | 关键条件 |
|---|---|---|
| Bartlett | 常规导向投影功率 | 单个空间快拍即可，分辨力受孔径限制 |
| MVDR/Capon | `1/(aᴴR⁻¹a)` 功率 | 良好的协方差估计；加载用于改善条件数 |
| MUSIC | 噪声子空间投影倒数的伪谱 | 明确源数、有效秩与准确阵列模型 |
| Root-MUSIC | ULA 多项式根对应的角度候选 | 均匀线阵、无歧义间距；不按扫描栅格找峰 |
| ESPRIT | 两个移位子阵的旋转特征值 | 子阵平移不变性和足够信号子空间秩 |

`range_pulses` 使用同一距离单元的慢时间快拍，可能含多个速度目标；多个角度不自动绑定到当前检测点。`rdm_cell` 只有一个空间快拍，多源需要有效空间平滑。相干双目标会降低样本协方差秩，平滑以缩短有效孔径为代价恢复秩。源数可显式配置或通过独立 MDL/AIC 节点从观测估计，不读取真实目标数；相关背景另需有效的参考估计与预白化。

候选方向通过当前复数 RDM 单元关联到点迹；`SpatialCellResolver` 与 `DirectionCellResolver` 可分别输出同单元的一维/二维多方向分量。残差和动态范围判据属于工程门控，尚不能解释为标定后的关联概率或 Pfa。

分量节点可显式使用 `ComponentBackground` 从相同 RDM 级的训练区估计空间权重。它与测角快拍的背景参考独立；两者的采样范围、孔径及噪声增益可以不同。加权拟合与独立门限实验见[加权分量](weighted-components.md)。

## 三维与接收机

世界坐标为 x 前、y 左、z 上。`RigidMotion` 使用单位 `xyzw` 四元数和体坐标角速度，旋转为 `R0 exp([ω]t)`；位置加平移/加速度，散射点速度包含 `R(ω×r)`。

`wideband` 逐 Tx/Rx 路径计算几何时延，`narrowband` 采用公共包络时延与空间相位近似，`retarded` 迭代求散射/发射时刻。实际窄带适用性由孔径、带宽和距离决定。输出距离是半传播路径对应的距离坐标；双站、近场或平台运动时需要按相应几何解释。

接收机对实际 `signal+noise` 运行 FIR、抽取、通道失配及 ADC。非线性结果保存实际输出、无噪声参考输出和残差，残差可与信号相关。默认 FIR 每窗零状态；可选 `ContinuousReceiverStage` 实际处理整个 PRI 后截取窗口，跨窗保存状态，首次启动区标为无效。时钟与噪声相关性限制见 [连续接收文档](continuous-receiver.md)。

平面跟踪器使用匀速 Kalman、Mahalanobis 门控、全局最近邻匹配、连续命中确认与漏检终止。只消费具有明确方位的点迹，不把径向速度直接当作二维速度。每个 `TrackEstimate` 还保留本次匹配的代价、代价间隔和 `association_status`；竞争量测的间隔不足时标记 `ambiguous`，供在线运动先验拒绝可能换 ID 的样本。

## 诊断图的生成与解释

| 命令 | 观察内容 | 异常时优先检查 |
|---|---|---|
| `uv run examples/07_unified_processor.py` | 对称 CFAR 保护区；PD/FMCW 通道相位与同角度峰 | 窗中心、混频共轭、阵元顺序 |
| `uv run examples/08_record_replay.py` | 仿真和回放的逐 CPI 差值应为零 | dtype、坐标、是否重抽噪声 |
| `uv run examples/09_advanced_processing.py` | MTI 响应、各算法归一化谱形、CA/OS 阈值 | 快拍、秩、源数与背景统计模型 |
| `uv run examples/10_geometry_tracking.py` | 刚体微 Doppler、轨迹、噪声 PSD；离线交互动画 | 绝对时间、旋转坐标、滤波和抽取 |
| `uv run examples/11_backend_benchmark.py` | CPU/GPU 幅相差、100 km/1 mm、调用/传输/保存耗时 | 大相位约化、输入一致性、初始化成本 |

图形和参数报告写入 `artifacts/`。旧波形、功率、噪声和 ULA 示例继续保留；其信噪比分量属于独立评估，正常后端走实际观测链。
