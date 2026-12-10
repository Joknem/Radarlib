"""距离走动补偿的分数单元、相位保留与可视化验收。

本例构造一个带接收载频相位的复数距离像，目标在慢时间内连续移动。
输入和输出都保持 ``(通道, 脉冲, 距离单元)``，不经过检测器，也不读取场景真值。
``RangeMigrationCorrection`` 的速度是用户或独立估计节点提供的处理参数：

* 默认模式只把复数包络移回参考距离，保留 Doppler 相位；
* ``compensate_carrier=True`` 额外去掉由径向距离变化产生的载频相位，便于观察
  相干积累效果，但这会改变慢时间相位，不能和“保留 Doppler”的结果混用。

图中的三列依次为输入、仅距离补偿、距离＋载频相位补偿。第一行观察目标
是否从斜线变成水平线，第二行观察固定参考格的相干功率，第三行观察相位
是否在显式载频补偿后聚集。异常时先检查速度单位、距离单元间隔、相位约定
和补偿是否重复启用。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import ChannelDescriptor, RangeMigrationCorrection, RangeProfileBlock
from radarforge.plotting import _setup_font


def build_block():
    """生成一个可复现的接收相位运动目标，返回块和目标参数。"""
    pulses, bins = 48, 320
    fc_hz = 10e9
    c = 299792458.0
    spacing_m = 0.1
    times = np.arange(pulses, dtype=float) * 3e-3
    velocity_mps = 4.0
    center_bin = 120.0
    ranges = np.arange(bins, dtype=float) * spacing_m
    target_range = ranges[int(center_bin)] + velocity_mps * times
    shifts = velocity_mps * times / spacing_m
    grid = np.arange(bins, dtype=float)[None, :]
    envelope = np.exp(-0.5 * ((grid - (center_bin + shifts[:, None])) / 1.1) ** 2)
    # receive 约定：距离增加时相位为 exp(-j 4πfcR/c)。
    phase = np.exp(-4j * np.pi * fc_hz * target_range / c)
    data = (phase[:, None] * envelope)[None, ...]
    block = RangeProfileBlock(
        data,
        ranges,
        times,
        (ChannelDescriptor("rx0", "rx", (0.0, 0.0, 0.0), True),),
        "receive",
        True,
        True,
        {"fc_hz": fc_hz, "range_method": "external", "motion_demo": True},
        {"iq_unit": "normalized"},
    )
    return block, velocity_mps, center_bin


def db(values):
    """以全图峰值为零点显示幅度，避免 log(0) 污染图形。"""
    values = np.asarray(values)
    return 20 * np.log10(np.maximum(abs(values), 1e-12) / np.max(abs(values)))


def main():
    """运行补偿、保存诊断图和一份可审计的数值摘要。"""
    _setup_font()
    output = Path("artifacts/range-migration")
    output.mkdir(parents=True, exist_ok=True)
    block, velocity_mps, center_bin = build_block()
    migration_only = RangeMigrationCorrection(velocity_mps).process(block, None, {})
    migration_and_carrier = RangeMigrationCorrection(velocity_mps, compensate_carrier=True).process(
        block, None, {}
    )
    results = {
        "输入：未补偿": block.data[0],
        "仅距离走动": migration_only.data[0],
        "距离＋载频相位": migration_and_carrier.data[0],
    }
    extent = [block.range_axis_m[0], block.range_axis_m[-1], 0, block.pulse_times_s[-1] * 1e3]
    figure, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    for column, (name, values) in enumerate(results.items()):
        axes[0, column].imshow(
            db(values),
            extent=extent,
            origin="lower",
            aspect="auto",
            vmin=-45,
            vmax=0,
            cmap="viridis",
        )
        axes[0, column].axvline(
            block.range_axis_m[int(center_bin)], color="white", linestyle="--", linewidth=1
        )
        axes[0, column].set_title(f"{name}\n形状 {values.shape} = (脉冲, 距离)")
        axes[0, column].set_xlabel("距离 / m")
        axes[0, column].set_ylabel("慢时间 / ms")

        # 固定距离格的慢时间相干积累：只在第三列期待高峰。
        coherent = abs(np.sum(values, axis=0)) ** 2
        axes[1, column].plot(block.range_axis_m, 10 * np.log10(np.maximum(coherent, 1e-12)))
        axes[1, column].axvline(
            block.range_axis_m[int(center_bin)], color="tab:red", linestyle="--"
        )
        axes[1, column].set_title("逐脉冲复数求和后的功率")
        axes[1, column].set_xlabel("距离 / m")
        axes[1, column].set_ylabel("功率 / dB（未归一化）")
        axes[1, column].grid(alpha=0.25)

        peak_bins = np.argmax(abs(values), axis=1)
        phase_at_peak = values[np.arange(values.shape[0]), peak_bins]
        unit_phase = phase_at_peak / np.maximum(abs(phase_at_peak), 1e-12)
        relative_phase = np.unwrap(np.angle(unit_phase * unit_phase[0].conj()))
        axes[2, column].plot(
            block.pulse_times_s * 1e3,
            relative_phase,
            marker=".",
            linewidth=1,
        )
        axes[2, column].set_title("逐脉冲峰值相位（相对首脉冲）")
        axes[2, column].set_xlabel("慢时间 / ms")
        axes[2, column].set_ylabel("相位 / rad")
        axes[2, column].grid(alpha=0.25)
    figure.suptitle(
        "距离走动补偿：输入 (1, 48, 320) → 输出 (1, 48, 320)\n"
        "白虚线为参考距离；仅距离补偿保留 Doppler，载频补偿用于相干积累诊断",
        fontsize=14,
    )
    figure.savefig(output / "range-migration-compensation.png", dpi=160)
    plt.close(figure)

    input_peak = np.argmax(abs(block.data[0]), axis=1)
    corrected_peak = np.argmax(abs(migration_only.data[0]), axis=1)
    carrier_phase = migration_and_carrier.data[0, :, int(center_bin)]
    summary = {
        "input_shape": list(block.data.shape),
        "output_shape": list(migration_only.data.shape),
        "range_spacing_m": block.range_axis_m[1] - block.range_axis_m[0],
        "velocity_mps": velocity_mps,
        "input_peak_bin_range": [int(input_peak.min()), int(input_peak.max())],
        "corrected_peak_bin_range": [int(corrected_peak.min()), int(corrected_peak.max())],
        "carrier_compensated_phase_coherence": float(
            abs(np.sum(carrier_phase / np.maximum(abs(carrier_phase), 1e-12))) / len(carrier_phase)
        ),
        "operation": migration_and_carrier.provenance["history"][-1],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(output.resolve())


if __name__ == "__main__":
    main()
