# 非均匀慢时间 Doppler

普通慢时间 FFT 的前提是脉冲时间满足 `t[p] = t0 + p·PRI`。如果实际采集发生
脉冲抖动、保护时隙或明确的事件调度，`RangeProfileBlock.pulse_times_s` 仍然保留
真实时间，但普通 `doppler_fft()` 会拒绝处理，避免把时间误差伪装成速度。

`NonuniformDoppler` 是一个可替换的后端步骤。它使用调用者指定的频率网格，直接计算

```text
X(f) = Σ_p w[p] x[p] exp(-j 2π f t[p])
```

其中 `x` 的输入 shape 是 `(M, P, R)`（通道、脉冲、距离），输出 shape 是
`(M, D, R)`（通道、Doppler 频率 bin、距离）。`D` 可以与 `P` 不同；频率轴保存在
`RDMResult.doppler_axis_hz`，载频存在时按 PD `receive` 约定映射
`v = -f_d c/(2 f_c)`。该计算是复数相干投影，不等同于 Lomb–Scargle 功率图，也不
自动猜测频率分辨率。

配置文件可以显式替换步骤：

```toml
[plugins.doppler]
kind = "nonuniform_doppler"
frequency_axis_hz = [-3000.0, -2990.0, -2980.0]
slow_window = "hann"
```

实际使用时应按任务带宽生成完整递增频率数组。无效样本由 `validity` 掩码置零参与投影，
因此缺失脉冲不会进入普通 FFT；如果需要保持能量标定，应在评估报告中记录有效样本数。

运行可视化例子：

```bash
uv run python examples/59_nonuniform_doppler.py
```

图中上半部分是实际脉冲时间，下半部分比较非均匀投影和错误假设平均 PRI 的 FFT。先看
峰值是否落在理论频率，再检查 `input_shape=(M,P,R)`、`output_shape=(M,D,R)`、时间单位
和 `receive/conjugated` 相位约定；不要通过重新排序脉冲或隐式插值来“修正”峰值。
