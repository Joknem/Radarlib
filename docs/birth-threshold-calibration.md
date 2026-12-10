# MHT 新生质量门的有限样本标定

`MultiHypothesisPlanarTracker` 可以用检测自带的 `background_ratio_db` 过滤不太可能是目标的未匹配量测。这个字段表示

\[
q=10\log_{10}\frac{P_\mathrm{CUT}}{\widehat P_\mathrm{background}}\quad\text{(dB)}.
\]

当 `q >= birth_ratio_db` 时，量测才进入新航迹候选；低于门限的量测可以在配置了 `clutter_penalty` 时保留为显式
`clutter_count`。门限只影响在线新生分支，不改变已经存在航迹的匹配、Kalman 更新或 CFAR 检测掩码。

## 标定和验证的分工

标定集是无目标、预先固定位置、每个 CPI 只取一个分数的独立样本，形状为 `(N_calibration,)`。调用
`calibrate_birth_ratio_threshold()` 后，得到的 `threshold_db` 是单侧有限样本次序统计量门限：

```python
from radarforge import calibrate_birth_ratio_threshold

report = calibrate_birth_ratio_threshold(
    calibration_ratio_db,
    target_false_birth_rate=0.01,
    confidence=0.95,
    source="pd-no-target-fixed-cut",
)
print(report["threshold_db"])
```

该保证针对声明的同分布未来试验的边际超门限率。它不把同一个 CPI 的许多距离单元当作独立样本，也不自动外推到新的训练窗、接收滤波、噪声相关性、背景位置或真实杂波。

验证集必须是没有参与门限选择的另一组 `(N_validation,)` 样本：

```python
from radarforge import validate_birth_ratio_threshold

validation = validate_birth_ratio_threshold(
    validation_ratio_db,
    report["threshold_db"],
    target_false_birth_rate=0.01,
)
```

返回值同时包含：

- `events/trials/rate`：验证集中 `q >= threshold_db` 的事件数、分母和比例；
- `interval`：95% Wilson 双侧区间，用于看估计精度；
- `upper_bound`：95% 单侧 Clopper–Pearson 上界，用于判断是否有证据支持目标虚警率；
- `meets_target`：仅比较上界是否不超过目标率，不代表所有背景都满足该结论。

验证率不能只看点估计。例如 2048 次验证中出现 11 次超门限，点估计约为 0.54%，Wilson 区间约为 0.30%～0.96%，单侧上界约为 0.89%；这组数据才足以在 95% 单侧口径下支持 1% 目标率。零事件也不能报告成“真实概率为零”，区间仍然有上界。

## 接入 MHT

报告可以直接生成一个空状态的 MHT 副本：

```python
from radarforge import MultiHypothesisPlanarTracker, apply_birth_ratio_calibration

tracker = MultiHypothesisPlanarTracker(
    confirmation_hits=2,
    clutter_penalty=10.0,
)
tracker = apply_birth_ratio_calibration(tracker, report)
assert tracker.birth_ratio_db == report["threshold_db"]
```

也可以把同一个数值写入 TOML：

```toml
[tracking]
kind = "multi_hypothesis"
birth_ratio_db = 7.66
clutter_penalty = 10.0
```

应用函数不会原地修改已有对象；已有路径的 tracker 会被拒绝。标定报告只携带门限和统计摘要，标定分数不进入正常运行的观测、检测或测角接口。

在 CLI 或本地工作台配置中，可以让装配器按摘要加载报告，避免手工复制门限：

```toml
[tracking]
kind = "multi_hypothesis"
clutter_penalty = 10.0
birth_ratio_calibration = {path = "artifacts/birth-threshold-calibration/report.json", sha256 = "报告中的 sha256"}
```

`build_run()` 会校验报告摘要和格式，再把 `threshold_db` 接入 MHT；路径相对配置文件目录解释。修改报告、算法或摘要后会拒绝装配，必须重新生成配置快照。

## 命令行标定

如果已经从完整仿真或设备回放中提取了两个独立的一维 `background_ratio_db` 数组，可以直接运行：

```bash
uv run radarforge calibrate-birth \
  artifacts/no-target/calibration_ratio_db.npy \
  --validation artifacts/no-target/validation_ratio_db.npy \
  --target-false-birth-rate 0.01 \
  --confidence 0.95 \
  --output artifacts/no-target/birth-calibration.json
```

命令会把标定统计和独立验证结果写入同一个带 `sha256` 的 JSON 报告，并在标准输出中回显门限和验证上界。`.npy` 的形状必须是一维 `(N,)`；每个样本对应一个独立 CPI，而不是同一 CPI 的多个距离单元。该报告可以直接填入上面的 `tracking.birth_ratio_calibration`。

如果还没有真实样本，可以先运行完整体制仿真：

```bash
uv run python examples/56_pd_fmcw_birth_calibration.py
```

要复现实轮 300 MHz 宽带基准，使用独立输出目录运行：

```bash
uv run python examples/56_pd_fmcw_birth_calibration.py \
  --wideband --calibration-trials 160 --validation-trials 160 \
  --output artifacts/pd-fmcw-birth-calibration-300mhz
```

该示例分别运行 PD 和 FMCW 的发射、传播、噪声、接收及距离处理，在固定零 Doppler/1200 m CUT 读取比值，输出两份可独立装配的报告。两种体制共用统计接口，但门限不会混用；图中的每个点仍代表一幅独立无目标 CPI。

加入 `--wideband` 后使用 300 MHz 代表性配置：PD 为 600 MHz 复采样、四通道、64 脉冲，FMCW 为 256 MHz IF 采样、四通道、64 Chirp；固定 CUT 改为约 300 m。一次 160/160 的标定/验证运行得到 PD 门限 9.283 dB、FMCW 门限 6.927 dB，验证均为 0/160，单侧上界约 1.855%。对应输入形状为 PD `(4,64,2347)`、FMCW `(4,64,1024)`。这是代表性仿真基准，仍不等于设备参数或实测杂波保证。

## 图形如何读

运行：

```bash
uv run python examples/55_birth_threshold_calibration.py
```

输出目录为 `artifacts/birth-threshold-calibration/`，包括 JSON 报告和四联图：

1. 左上：标定集与验证集的 `background_ratio_db` 分布；两者明显错位时应先检查背景位置、训练窗和接收链，而不是调高门限。
2. 右上：经验生存函数，黑色虚线是门限，红色点线是目标率；门限右侧的纵坐标就是新生虚警事件比例。
3. 左下：独立验证率及 Wilson 区间；区间跨过目标线时，不能把点估计当作已达标。
4. 右下：数据形状、门限、事件数、上界以及接入 MHT 的最终参数，方便把图与 JSON 对照。

示例的指数功率背景只是统计接口的可复现实验替代模型，不是地杂波、海杂波或设备噪声。真实数据到位后，应在完整 PD/FMCW 前端和固定 CFAR 参考区上采集无目标 CPI，再按同一接口重新标定；改变波形、采样率、滤波、训练窗、通道或背景区域都应生成新报告。
