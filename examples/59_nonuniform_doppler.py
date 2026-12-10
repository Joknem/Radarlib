"""实际脉冲时间上的非均匀 Doppler 投影演示。

运行：``uv run python examples/59_nonuniform_doppler.py``。
输出写入被 Git 忽略的 ``artifacts/nonuniform-doppler/``，包括脉冲时间抖动、
显式非均匀 DFT 与“误把时间当作均匀”的 FFT 对照。图中频率轴单位为 Hz，
复数距离像形状为 ``(通道, 脉冲, 距离)``，投影结果为 ``(通道, Doppler bin, 距离)``。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from radarforge import ChannelDescriptor, NonuniformDoppler, RangeProfileBlock
from radarforge.processing import doppler_fft


def build_block():
    """生成带实际时间抖动的单通道单距离单元复数观测。"""
    pulses = np.arange(48)
    pri_s = 100e-6
    times = pulses * pri_s + 3e-6 * np.sin(0.7 * pulses)
    frequency_hz = 1375.0
    values = np.exp(2j * np.pi * frequency_hz * times)[None, :, None]
    block = RangeProfileBlock(
        values.astype(np.complex128),
        np.array([300.0]),
        times,
        (ChannelDescriptor("rx0", "rx", (0.0, 0.0, 0.0), True),),
        "receive",
        True,
        True,
        {"fc_hz": 10e9, "range_method": "external"},
        {"iq_unit": "normalized"},
    )
    return block, frequency_hz


def main():
    """生成中文诊断图和可复现摘要。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "STHeiti",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    block, target_frequency_hz = build_block()
    frequency_axis = np.linspace(-3000.0, 3000.0, 1201)
    nonuniform = NonuniformDoppler(tuple(frequency_axis), slow_window=None).process(block, None, {})
    # 仅用于说明错误后果：把实际数据强行贴到平均 PRI 网格后再 FFT。
    nominal_times = np.arange(block.pulse_times_s.size) * np.mean(np.diff(block.pulse_times_s))
    nominal = doppler_fft(
        block.data,
        nominal_times,
        block.range_axis_m,
        fc_hz=10e9,
        phase_convention="receive",
        slow_window=None,
    )
    nonuniform_power = np.abs(nonuniform.data[0, :, 0]) ** 2
    nominal_power = np.abs(nominal.data[0, :, 0]) ** 2
    output = Path("artifacts/nonuniform-doppler")
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(np.arange(block.pulse_times_s.size), block.pulse_times_s * 1e6, "o-")
    axes[0].set_xlabel("脉冲序号")
    axes[0].set_ylabel("实际脉冲时间 (μs)")
    axes[0].set_title("非均匀慢时间：每个脉冲使用记录的绝对时间")
    axes[0].grid(alpha=0.25)
    axes[1].plot(
        frequency_axis,
        10 * np.log10(nonuniform_power / nonuniform_power.max()),
        label="实际时间非均匀 DFT",
    )
    axes[1].stem(
        nominal.doppler_axis_hz,
        10 * np.log10(nominal_power / nominal_power.max()),
        linefmt="C1-",
        markerfmt="C1.",
        basefmt=" ",
        label="错误假设平均 PRI 的 FFT",
    )
    axes[1].axvline(target_frequency_hz, color="k", linestyle="--", label="理论频率")
    axes[1].set_xlabel("Doppler 频率 (Hz)")
    axes[1].set_ylabel("归一化功率 (dB)")
    axes[1].set_ylim(-45, 1)
    axes[1].set_title("非均匀 DFT 与规则 FFT 的峰值对照")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.text(
        0.01,
        0.005,
        "观察：实际时间投影的峰值应贴近理论频率；若峰偏移，先检查时间单位、相位方向和频率网格。",
        fontsize=9,
    )
    fig.savefig(output / "nonuniform-doppler.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    summary = {
        "input_shape": list(block.data.shape),
        "output_shape": list(nonuniform.data.shape),
        "pulse_time_span_s": [float(block.pulse_times_s[0]), float(block.pulse_times_s[-1])],
        "target_frequency_hz": target_frequency_hz,
        "nonuniform_peak_hz": float(frequency_axis[np.argmax(nonuniform_power)]),
        "nominal_fft_peak_hz": float(nominal.doppler_axis_hz[np.argmax(nominal_power)]),
        "frequency_bin_count": int(frequency_axis.size),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output.resolve()), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
