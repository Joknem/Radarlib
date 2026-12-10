# 方位／俯仰二维测角与配对点迹

二维测角使用通道的三维坐标，输出方位和俯仰的**成对候选**。完整仿真、标准回放和外部复数距离像仍进入同一个处理器。当前实现 Bartlett、MVDR、MUSIC；Root-MUSIC 和 ESPRIT 保留原有 ULA 接口，不能把其一维算法直接用于任意阵型。

## 坐标、相位和适用模型

坐标采用右手系 x 前、y 左、z 上。方位 az 从 +x 朝 +y 增大，俯仰 el 从 xy 平面朝 +z 增大，单位为度：

\[
u=(\cos(el)\cos(az),\;\cos(el)\sin(az),\;\sin(el)).
\]

`DirectionalArray.positions_m[M,3]` 的单位是 m，方向角属于**这些通道位置所在的坐标系**。几何仿真的阵元位置为平台局部坐标，因此这里输出局部角度；本节点不推断平台姿态，不自动转换成世界坐标。

远场窄带接收导向矢量为：

\[
a_m(az,el)=\exp\left(j\,s\,\frac{2\pi f_c}{c}(r_m-r_0)^T u\right),
\qquad s=+1\;\text{receive},\quad s=-1\;\text{conjugated}.
\]

相位相对于第一个选定通道；空间差分是阵元间的**接收路径差**，不能再乘一个双程因子。PD 接收数据使用正号，当前 FMCW 共轭 IF 使用负号。全体阵元共同平移不改变这个相对响应。

本模型要求孔径 D 相对于距离足够小、带宽 B 满足 `BD/c ≪ 1`，且 CPI/快拍窗口内方向近似稳定。常用远场尺度为 `2D²/λ`，实际误差还需结合目标距离和所需相位精度验证。前端可以按真实几何时延生成宽带回波，后端采用窄带导向时仍是近似；增加角度网格密度不能消除模型误差。

几何边界明确检查：

- 三个以上不共线的阵元才能形成二维孔径；线阵只约束一个方向余弦，二维测角明确拒绝退化孔径。
- 平面阵列存在关于阵面的镜像歧义。配置必须给出 `planar_side=1` 或 `-1`，表示只搜索法向正侧或负侧。法向由阵面确定，并将最大绝对分量取正以固定符号；yz 阵面的法向是 +x。
- 网格全部位于选定的开半空间；跨越阵面或处于切向边界会报错。半空间是用户先验，不能当作观测已经证明目标在该侧。
- 非共面阵列使用 `planar_side=None`。扫描中的等价导向方向会标记为栅瓣歧义；这是离散网格检查，不证明整个可见域无栅瓣。
- 俯仰扫描采用 `(-90°,90°)`，避开极点处方位未定义的问题。完整周期方位网格的峰值邻域会跨越首尾连接，不重复 -180° 与 +180°。

坐标定义参考 [MathWorks 球坐标说明](https://www.mathworks.com/help/phased/ug/spherical-coordinates.html)及[局部与全局坐标系](https://www.mathworks.com/help/phased/ug/global-and-local-coordinate-systems.html)。

## 数据经过哪些步骤

```mermaid
flowchart LR
  RP["RangeProfileBlock<br/>M × P × R"] --> D["Doppler<br/>M × D × R"]
  D --> C["检测单元 d,r"]
  RP --> S["快拍 X<br/>M × K"]
  C --> S
  S --> R["协方差<br/>M × M"]
  R --> A["二维角度谱<br/>E × A"]
  A --> P["成对候选<br/>Kc × 2"]
  D --> F["当前单元复向量<br/>M"]
  P --> F
  F --> O["配对点迹<br/>距离、速度、方位、俯仰"]
```

`M` 为选定通道数，`P` 为 CPI 脉冲数，`R` 为距离单元数，`D` 为 Doppler 格数，`K` 为实际快拍列数，`A/E` 分别为方位/俯仰扫描长度。`Kc` 是候选个数，不等于真实目标数量。

`SnapshotSelector` 保持原有选区协议。`range_pulses` 可以包含同距离不同速度目标，因此其候选不能直接挂到某一个 Doppler 点迹上；`DirectionCellResolver` 使用当前 `rdm[:,d,r]` 对所有成对候选进行联合拟合，再保留通过工程门限的分量。不同方向可以具有相同方位、不同俯仰，二者不能拆开重新配对。

默认拟合使用白背景残差；显式配置 `background` 时，从当前 Doppler 层的观测训练区构造完整孔径参考，同时白化样本与方向导向。它不改变方位/俯仰配对和功率单位；背景不足时保留未赋角父检测。选区、单位及门限边界见[观测加权分量](weighted-components.md)。

未配置关联节点且快拍并非单个 Doppler 单元时，只保存候选，`azimuth_deg/elevation_deg` 均为空。父 CFAR 单元没有触发时，不会凭角度谱额外生成点迹。

## 三种谱及源数

对固定观测协方差 R 和单位阵元响应 a：

| 方法 | 二维统计量 | 解释 |
|---|---|---|
| Bartlett | `aᴴRa/M²` | 常规波束输出功率；白噪声功率随平均降低 |
| MVDR | `1/(aᴴR⁻¹a)` | 自适应功率谱；协方差需正定，加载由独立协方差节点负责 |
| MUSIC | `1/‖Eₙᴴa‖²` | 子空间伪谱；峰高不是接收功率、SNR 或概率 |

MUSIC 可消费已有的 `noise_reference` 背景矩阵，通过广义 Hermitian 特征分解处理空间有色背景。该数值契约见 [SciPy `eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html)。它不能替代背景选区有效性的独立验证。

`n_sources` 是候选上限，MUSIC 同时用它划分子空间；可以显式设置，也可设为 `"auto"` 并配套 `source_count` 节点。算法不读取场景目标数量。自动阶数为 0 或未知时输出空候选。二维局部峰按谱高排序，并用球面角距离 `min_peak_separation_deg` 抑制重复峰；网格边缘峰保留，网格步进不等于估计精度或分辨率。

目前没有内置二维空间平滑。完全相干的多源会导致信号子空间秩下降，不能凭声明 `n_sources=2` 恢复缺失的独立信息。一维平滑和按通道倒序的前后向平均在二维节点前会明确拒绝，避免对错误阵列拓扑执行运算。通用二维子阵构造、相干源恢复和更复杂背景仍属于后续工作。

## 配置和公共接口

可直接运行的完整配置为 [pd_directions.toml](../examples/configs/pd_directions.toml)。它使用 4×4 半波长 yz 平面阵列、10 GHz 载频、64 脉冲及同斜距不同速度的两个目标。主要节点配置是：

```toml
[plugins.snapshots]
kind = "snapshots"
mode = "range_pulses"

[plugins.covariance]
kind = "covariance"
diagonal_loading = 0.001

[plugins.angle]
kind = "direction_angle"
algorithm = "music"
n_sources = 2
planar_side = 1
# 完整文件还显式给出方位/俯仰网格。

[plugins.association]
kind = "direction_components"
min_component_ratio_db = 10.0
max_dynamic_range_db = 30.0
max_residual_fraction = 0.2
max_condition = 30.0
```

运行与科学图：

```bash
uv run radarforge validate examples/configs/pd_directions.toml
uv run radarforge run examples/configs/pd_directions.toml --output artifacts/pd-directions
uv run radarforge serve --output-root artifacts/workbench
uv run --extra viz examples/31_direction_maps.py --trials 32
```

程序接口：`DirectionalArray(positions_m)`、`angle_map_from_covariance(...)`、`DirectionAngleEstimator(...)`、`DirectionCellResolver(...)`。纯函数二维测角插件可用 `FunctionStage(fn, input_kind="spatial_covariance", spatial_dimensions=2)`；二维关联回调用 `FunctionStage(fn, spatial_dimensions=2)`。同一插件可处理内存和标准回放，不需要修改核心源码。

新结果 `AngleMapResult` 保存只读 `power[E,A]`、两个扫描轴以及 `estimated_directions_deg[Kc,2]`。包含二维谱的单 CPI 结果写入 schema 2；当前读取器兼容结果 schema 1/2。保存文件中的二维谱明确标记 `dimensions=2` 和 `axis_order=["elevation","azimuth"]`。旧 `BartlettResult` 和旧一维文件仍按原协议读取。

`Detection` 增加可选的 `elevation_deg` 和 `direction_candidates_deg`；旧方位字段保持兼容。`component_index` 同时索引成对方向及旧方位候选。分量统计使用与 [ULA 分量节点](spatial-components.md)相同的残差自由度和逆 Gram 噪声增益，仍是未经 Pfa 标定的工程判据。多点迹重复保留父单元功率，不能将它们相加当作总接收功率。

固定循环 TDM 可以形成二维虚拟孔径，必须先按每个观测 Doppler 格补偿 Tx 时间差。当前支持每个循环恰好包含每个 Tx 一次的任意固定排列，例如 `[1,0]`，也支持用 `-1` 表示显式保护空时隙；`range_pulses` 的异步 Tx 快拍会拒绝，关闭时间补偿也会拒绝二维测角。规则平面阵列的相干双源可配置 `SnapshotSelector.planar_smoothing_shape`，由平移子阵恢复可辨识秩，详见 [二维相干源与空间平滑](planar-spatial-smoothing.md)。非周期事件仍需独立调度节点，详见 [TDM 调度说明](mimo-scheduling.md)。

平面跟踪器在俯仰已知时使用 `R cos(el)` 投影到 xy 平面；缺俯仰时保留旧的零俯仰假设。它不估计高度，也不自动转换运动平台坐标。跨帧跟踪输入仍需处于同一个固定坐标系。

## 工作台及图形怎么读

- **二维热图**：横轴方位，纵轴俯仰；每个峰是一个方向对。Bartlett/MVDR 显示功率，MUSIC 显示归一化伪谱。点迹表增加俯仰列。
- **非检测单元检查**：点击有效 RDM 单元可查看单快拍 Bartlett 二维响应，标为“二维单元检查”；它不替代保存的多快拍算法结果，也不新增点迹。
- **同输入算法比较**：两张二维谱并列显示，各自相对峰值归一化到 0 dB；比较方向、主瓣和旁瓣，不比较不同统计量的绝对峰高。RDM、检测掩码和门限应保持相同。
- **阵列相位图**：沿 y 轴反映 `cos(el)sin(az)`，沿 z 轴反映 `sin(el)`；二维阵列按通道编号展成一条曲线时不必线性。先核对通道位置、顺序和共轭符号，再检查角度估计。
- **相位残差图**：使用 `angle(actual × conj(theory))`，避免跨 ±π 时直接相减制造 2π 假跳变。误差包括噪声与窄带近似；它不是纯浮点误差。
- **统计图**：分母是独立完整仿真次数；漏检、错配、错误角度和额外赋角点迹都计入失败。纯噪声场景的成功表示没有额外赋角点迹，不表示逐单元 CFAR 虚警率为零。

二维网格的实际 `E×A` 尺寸参与工作集预算，保存多个分量时的重复角度产品也计入。网格太密会增加计算、文件和浏览器开销；预算不包含调用者额外保留的结果或浏览器显存。

## 验收依据

理论测试使用独立平面波公式、已知协方差和几何旋转，覆盖两种相位、绝对功率、相同方位不同俯仰、空间有色背景、平面镜像、离散栅瓣、零输入和退化孔径。完整链路覆盖 PD/FMCW、保存回放、外部插件、分块、自动源数、固定 TDM、300 MHz 代表配置和实际浏览器。

永久实验 [31_direction_maps.py](../examples/31_direction_maps.py)对七种场景使用相同观测比较三种算法，逐试验保存种子、真值评分、点迹和失败记录。报告与 PNG 写入被忽略的 `artifacts/directions/`；最新实测数值与包身份见 [实施记录](implementation.md)。
