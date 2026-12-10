# 完整 PD/FMCW 前端的 CFAR 统计验收

`examples/66_frontend_cfar_matrix.py` 将上一阶段的二维功率背景矩阵接到真实
RadarForge 前端。每次试验都从 `ValidationCase` 生成实际复数距离像：

```text
Scene → 传播 → 接收噪声 → FIR（可选）→ PD 脉压 / FMCW 距离 FFT
     → RangeProfileBlock → RadarProcessor → CFAR
```

算法只接收 `RangeProfileBlock`；目标真值只用于 H1 的独立评估，不参与门限或选峰。

## 数据形状

当前先导配置使用单接收通道、32 个脉冲/Chirp：

| 体制 | `RangeProfileBlock.data` | 含义 |
|---|---|---|
| PD | `(1, 32, 159)` | `(channel, pulse, range_bin)`，脉压后的复数距离像 |
| FMCW | `(1, 32, 64)` | `(channel, chirp, range_bin)`，距离 FFT 后的复数距离像 |

两种体制都经过相同的 CFAR、固定 CUT、全图有效单元和 H1 距离/Doppler 匹配逻辑。
FMCW 的混频相位约定、PD 的 Doppler 符号和距离轴由前端元数据解释，CFAR 不重新生成
噪声，也不读取 `Scene`。

## 统计范围

每个 PD/FMCW 场景包含三个独立部分：

1. **标定流**：无目标真实前端观测，分别为 CA、OS、Trimmed 标定 `threshold_scale`；
2. **H0 验证流**：另一组无目标真实前端观测，报告固定 CUT 虚警和整幅有效图虚警比例；
3. **H1 验证流**：有目标真实前端观测，报告距离/Doppler 门内一对一检测率。

白噪声场景与 `(0.25, 0.5, 0.25)` 快时间 FIR 场景分别标定，不能复用同一个门限倍率。
FIR 会改变距离向相关性和噪声底，因而必须作为新的统计身份。

## 运行

```bash
uv run python examples/66_frontend_cfar_matrix.py

# 快速回归；正式概率保证需要更大的独立样本量
uv run python examples/66_frontend_cfar_matrix.py \
  --calibration-trials 64 --trials 8 \
  --output artifacts/frontend-cfar-matrix/quick
```

输出目录包含：

- `report.json`：四个场景、三种 CFAR、标定倍率、统计区间和前端配置；
- `shapes.json`：PD/FMCW 的实际距离像形状；
- `false-alarm-rates.png`：固定 CUT 虚警率；
- `map-false-alarm-rates.png`：全图平均虚警比例；
- `detection-rates.png`：H1 距离/Doppler 门内检测率。

![完整前端固定 CUT 虚警率](../artifacts/frontend-cfar-matrix/false-alarm-rates.png)

看图时先确认四行场景使用了各自标定流，再比较同一行内的算法。固定 CUT 率接近目标
并不意味着整幅 RDM 的虚警比例也接近目标；如果两者差异很大，先检查距离向相关性、
训练窗非平稳性和有效边缘。H1 检测率是条件任务结果，不是虚警统计。

## 当前边界

这一步已经把 CFAR 统计接入完整 PD/FMCW 距离像，但仍是单通道、固定 CUT 和单目标
先导实验。它尚未覆盖多通道积累、结构化真实杂波、低 SNR 漏检、距离走动、目标聚合
丢失和设备实测背景。后续会把该协议扩展到多通道阵列和标准保存/回放，并保留首次
观测与失败观测，保证仿真与未来实测共用同一个处理器。
