# 第三阶段学习记录：PD/FMCW MVP

## 本轮完成

- PD 匹配滤波：时域模板相关，输出距离压缩数据。
- PD 慢时间 FFT：把传播相位变化映射为 Doppler 和径向速度。
- FMCW Dechirp：采用 `tx * conj(rx)`，先做快时间 Range FFT，再做慢时间 Doppler FFT。
- 统一 `SimulationResult`：保留原始复基带、Dechirp IF、脉冲压缩结果、RDM 和物理坐标轴。
- 基础二维 CA-CFAR：在 RDM 功率上估计训练单元噪声并输出检测掩码。

## 坐标约定

- PD 传播复基带中，远离目标的 Doppler 频率为负，因此 `v=-fd λ/2`。
- FMCW 当前 Dechirp 方向中，慢时间正频率映射为远离速度，因此 `v=fd λ/2`。
- 距离轴始终使用米，速度轴始终使用 m/s，不把 FFT 下标直接暴露给用户。

## 可视化

```bash
uv run --extra viz python examples/01_pd_two_targets.py
uv run --extra viz python examples/02_fmcw_two_targets.py
```

两张图都使用同一个 `Scene`，可观察 PD 与 FMCW 的距离峰、速度峰和坐标轴差异。
