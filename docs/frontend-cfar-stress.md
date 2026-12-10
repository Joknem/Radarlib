# 完整前端 CFAR 压力场景

`examples/67_frontend_cfar_stress.py` 在同一套 PD/FMCW 前端上补充三类容易被简化
实验遗漏的条件：多接收通道功率积累、低 SNR 和强弱目标训练污染。每个场景都执行：

```text
无目标完整前端 H0 标定 → 独立 H0 虚警验证
有目标完整前端 H1 验证 → 标准 JSON+NPY 保存 → RecordedSource 回放
```

三种 CFAR 使用同一份观测，但每个算法独立拥有 `threshold_scale`。多通道 OS/Trimmed
不使用单 look 解析 Pfa；它们在多通道功率和上重新标定。

## 场景和形状

| 场景 | 输入通道形状 | 处理统计量 |
|---|---|---|
| PD / 4ch sum | `(4,32,159)` | 四个通道功率和 |
| PD / 4ch corr、corr+mis | `(4,32,159)` | 通道相关噪声；后者再加入 3 dB/20° 残余失配 |
| FMCW / 4ch sum | `(4,32,64)` | 四个通道功率和 |
| FMCW / 4ch corr、corr+mis | `(4,32,64)` | 通道相关噪声；后者再加入 3 dB/20° 残余失配 |
| PD / −15 dB | `(1,32,159)` | 单通道功率 |
| FMCW / −15 dB | `(1,32,64)` | 单通道功率 |
| PD/FMCW / strong+weak | `(1,32,R)` | 强目标位于 CUT 左侧训练区附近，弱目标位于 1200 m |

最后一类是有目标条件实验，不是 H0 虚警实验。`h1_last_target_detected` 专门记录
最后一个弱目标的门内检测率；如果强目标存在但弱目标漏检，不能用“整幅图有检测”掩盖。

## 运行

```bash
uv run python examples/67_frontend_cfar_stress.py

# 小样本回归
uv run python examples/67_frontend_cfar_stress.py \
  --calibration-trials 64 --trials 8 \
  --output artifacts/frontend-cfar-stress/quick

# 样本量很小时必须放宽目标 Pfa，才能形成有限次序统计门限
uv run python examples/67_frontend_cfar_stress.py \
  --calibration-trials 16 --trials 4 --target-pfa 0.2 \
  --output artifacts/frontend-cfar-stress/quick
```

输出包含：

- `report.json`：每个场景的配置、标定倍率、H0/H1 区间和回放结果；
- `records/<场景>/h0`、`records/<场景>/h1`：第一份实际观测的标准保存目录；
- `false-alarm-rates.png`：固定 CUT H0 虚警率；
- `all-target-detection-rates.png`：H1 全部目标检测率；
- `weak-target-detection-rates.png`：H1 最后一个弱目标检测率。

![多通道和压力场景的固定 CUT 虚警率](../artifacts/frontend-cfar-stress/false-alarm-rates.png)

正式先导结果位于 `artifacts/frontend-cfar-stress/`。在 64 次标定、32 次验证下，
四通道 PD/FMCW 的白噪声、通道相关噪声和通道相关加幅相失配场景，三种 CFAR 均检出
单目标 32/32；FMCW −15 dB 场景三种算法均为 27/32，说明低 SNR 的损失已进入完整
前端，而不是合成功率图的假象。
强弱目标场景中三种分支的弱目标均为 0/32；这项结果应解释为当前距离分辨、训练窗、
功率差和门限配置下的失败证据，不是算法普遍无法检测弱目标的证明。

所有场景的首份 H0/H1 记录都通过 CA、OS、Trimmed 三个处理器的 RDM、门限和点迹回放
逐项比较。记录只用于复现和诊断，真值仍留在独立评估配置中。

## 下一步

接下来增加多通道空间相关噪声、通道幅相失配、距离走动和不同强弱功率差扫描；将压力
场景接入工作台的“保存后回放并替换算法”页面，并把固定 CUT 与全图虚警的统计摘要显示
在同一运行报告中。
