# 从海况到船体六自由度运动

Python API 支持单一传播方向的深水线性不规则波。输入谱有效波高 Hs（m）、本征谱峰周期 Tp（s）、波传播去向（°）和随机种子，再给出某一船型在指定航速、相对浪向下的六自由度复位移响应表（RAO）。共享同一个运动对象的散射点可直接传入现有三维雷达采集入口。运行配对示例：

```sh
uv run --extra viz python examples/69_sea_state.py
```

## 场景与单位

- `JonswapSea(1.0, peak_period_s=8, propagation_deg=135, seed=37)` 生成波场。方向从世界 +x 朝 +y 逆时针计，表示波浪**传播去向**。传入同一时间、位置即得到同一相位，`sea.elevation(times_s, x_m, y_m)` 支持广播。
- `sea.sea_state_code` 用输入 Hs 对照 WMO 3700 指导波高档。3 级对应 (0.50, 1.25] m，4 级对应 (1.25, 2.50] m；边界归较低级。Tp、方向及船体响应均需另行指定。[JODC 的 WMO 3700 码表](https://www.jodc.go.jp/data_format/weather-code.html)
- 波场使用 JONSWAP 谱形，默认峰升因子 3.3，可配置；两侧宽度参数为 0.07 和 0.09。默认 128 个对数频格覆盖 0.35/Tp 至 4/Tp Hz，各频格能量按宽度加权并在截取频带内归一化，使 `sum(amplitude_m**2)/2 = (Hs/4)**2`。Hs 是谱参数，有限时间记录的四倍标准差会随时长和相位变化。[谱形与参数定义](https://www.orcina.com/webhelp/OrcaFlex/Content/html/Waves,Wavespectra.htm) · [谱宽参数](https://www.orcina.com/webhelp/OrcaFlex/Content/html/Environment,DataforJONSWAPandISSCspectra.htm)
- 波面相位为 ωt − k·x + φ，深水波数 k = ω²/g。船以恒速 U 沿指定航向运动，在平均航迹上评价同一波场，遭遇角频率为 ω − k·U，顺浪时保留其符号。波场假设均匀深水及单一传播方向，适用于一阶波浪与刚体响应。[线性色散关系](https://www.nab.usace.army.mil/Portals/63/docs/Civil%20Works/Restoration_of_Assateague.pdf)

## 船型响应

`VesselRAO(frequency_hz, response, speed_mps, relative_wave_deg)` 的行是递增的**本征频率 Hz**，列依次为纵荡、横荡、垂荡、横摇、纵摇和艏摇。相对方向为波传播去向减去平均航向，顺浪为 0°，迎浪为 180°。响应表须覆盖全部离散波频，速度用 m/s，同一张表对应一个速度、相对方向和装载工况。

平移单位 m/m，转动单位 rad/m，均相对单位**波幅**。复响应采用幅值乘以 exp(−i × 相位滞后)，插值在复平面上进行。坐标系为前、左、上，按右手定则旋转；正纵摇时船首朝下。波相位参考点与位移参考原点均设在所输入的船体原点。接入已有船型表时应核对速度、频率坐标、角度单位、参考点和相位符号。[位移 RAO 的工程约定](https://www.orcina.com/webhelp/OrcaFlex/Content/html/Vesseltheory,RAOsandphases.htm)

`WaveDrivenMotion(sea, rao, initial_position_m, heading_deg)` 叠加匀速航迹与波致运动。`states(t)` 给出船体系中的三个波致位移和三个转角；`point(local_m, t)` 返回体固定点的世界坐标。所有点共享六自由度与刚体旋转。可运行示例使用自行指定的教学 RAO 表，在相同种子、Tp、浪向、船速和响应表下对比 Hs 1 m 和 2 m。实际船型的运动预测需要替换为相应工况的水动力计算或水池试验数据。海面雷达后向散射和接收噪声仍由各自的雷达场景模型控制。

## TOML 配置和运行

[完整配置示例](../examples/configs/pd_sea_state.toml) 可用于 CLI 和已有的配置装配入口。`geometry.sea` 定义场景共享波场；每个 `geometry.wave_bodies.<名称>` 定义平均航迹与单工况 RAO，`targets[].wave_body` 把局部散射点放到相应刚体上。复数表项可写成实数或 `[实部, 虚部]`。

```sh
uv run radarforge validate examples/configs/pd_sea_state.toml
uv run radarforge run examples/configs/pd_sea_state.toml --output artifacts/sea_state/run
```

## 公开船型和配对海况

用 `VesselRAO.from_preset(preset, speed_mps=..., relative_wave_deg=...)` 选择船型。在 TOML 的 `geometry.wave_bodies.<名称>.rao` 中也可以直接填写这三个参数。数据随 Python 包分发，运行时离线读取。

| 数据集 | 垂线间长 × 型宽 × 吃水 | 航速工况与来源 |
|---|---|---|
| `supply_capytaine` | 82.8 × 19.2 × 6.0 m | 零航速海工补给船。[MSS 数据说明](https://github.com/cybergalactic/MSS/blob/5c11c7eb2fe30f929d5828f59b0b28bbfe08896b/HYDRO/vessels_capytaine/supply/Supply.md) |
| `s175_capytaine` | 175 × 25.4 × 9.5 m | 零航速 S-175 集装箱船。[MSS 数据说明](https://github.com/cybergalactic/MSS/blob/5c11c7eb2fe30f929d5828f59b0b28bbfe08896b/HYDRO/vessels_capytaine/S175/S175.md) |
| `s175_shipx` | 175 × 25.4 × 9.5 m | 同一基准船的另一套求解结果，原表含约 0、2.572、5.144、7.717、10.289 m/s 五档。[MSS 航速表说明](https://github.com/cybergalactic/MSS/blob/5c11c7eb2fe30f929d5828f59b0b28bbfe08896b/mssExamples/data/README.md) |

三套表均相对船体重心。提取 `vessel.motionRAO` 的 36 个有限本征角频率、36 个传播方向和全部实有航速。角频率除以 2π 转 Hz；复响应按 MSS 的 `amp * exp(+i*phase)` 还原；从前/右/下到前/左/上将方向角取负，并将六列分别乘以 (+1, −1, −1, +1, −1, −1)。方向在 360° 拼接，方向、航速和频率均对实虚部插值，表外航速及频率会报错。[上游幅相约定](https://github.com/cybergalactic/MSS/blob/5c11c7eb2fe30f929d5828f59b0b28bbfe08896b/LIBRARY/environment/waveInitialization.m)

配对设计固定 Tp = 8 s、相对波传播方向 135°、γ = 3.3、同一组波浪相位（seed = 37），比较 Hs = 1 和 2 m。跨船型比较统一使用零航速 Capytaine 数据。S-175 的 3.5 m/s 航行工况使用 ShipX 表在 2.572222 与 5.144444 m/s 之间插值；单独研究航速效应时，两个速度应使用同一份 ShipX 表。小幅线性响应的理论标准差按各波分量响应幅值平方和的一半开方。图展示一段 60 s 轨迹，CSV 给出随机相位总体的六个标准差。

```sh
uv run --extra viz python examples/70_vessel_sea_states.py
uv run radarforge run examples/configs/pd_s175_sea.toml --output artifacts/sea_state/s175_run
```

原表来自 Thor I. Fossen 的 Marine Systems Simulator，固定版本 `5c11c7eb2fe30f929d5828f59b0b28bbfe08896b`。包内附原项目 MIT 许可。原始 MAT 的 SHA-256 如下。

| 文件 | SHA-256 |
|---|---|
| supply.mat | `4ac131bcd499ea116080a5e7873e01721c490a293a8e35eb6f0026bebaf69ccf` |
| s175.mat | `e95dac93a70194aa3ff0a11223c2b6d125073638b6d387e65ba299c2a4f003d1` |
| s175_speedDependent.mat | `1d3676c1631f8f699a5390810d717eae7536405a60d00008245a74df711af817` |
