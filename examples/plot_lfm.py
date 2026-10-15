"""生成 LFM 波形教学图。

运行：`uv run --extra viz python examples/plot_lfm.py`
输出：`artifacts/lfm_waveform.png`
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from radarforge import LFMConfig, LFMWaveform


def configure_chinese_font() -> None:
    """优先使用 macOS 自带中文字体，避免教学图中的中文变成方框。"""
    font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        font_name = font_manager.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.sans-serif"] = [font_name]
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    """绘制实部、虚部、幅度/相位和瞬时频率。"""
    configure_chinese_font()
    config = LFMConfig(
        bandwidth_hz=20e6,
        duration_s=10e-6,
        fs_hz=200e6,
        start_frequency_hz=-10e6,
    )
    waveform = LFMWaveform(config)
    times, values = waveform.sample()
    phase = np.unwrap(np.angle(values))
    frequency = np.gradient(phase, times) / (2.0 * np.pi)
    time_us = times * 1e6

    figure, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    figure.suptitle("RadarForge 第一阶段：理想 LFM 复基带波形", fontsize=15)

    axes[0, 0].plot(time_us, values.real, label="实部")
    axes[0, 0].plot(time_us, values.imag, label="虚部", alpha=0.8)
    axes[0, 0].set_title("复包络的实部与虚部")
    axes[0, 0].set_xlabel("时间 (μs)")
    axes[0, 0].set_ylabel("幅度")
    axes[0, 0].legend()

    axes[0, 1].plot(time_us, np.abs(values), color="tab:green")
    axes[0, 1].set_title("幅度：有效区间应保持恒定")
    axes[0, 1].set_xlabel("时间 (μs)")
    axes[0, 1].set_ylabel("幅度")

    axes[1, 0].plot(time_us, phase, color="tab:purple")
    axes[1, 0].set_title("展开相位：二次曲线")
    axes[1, 0].set_xlabel("时间 (μs)")
    axes[1, 0].set_ylabel("相位 (rad)")

    axes[1, 1].plot(time_us, frequency / 1e6, color="tab:orange", label="数值导数")
    expected = (config.start_frequency_hz + waveform.slope_hz_per_s * times) / 1e6
    axes[1, 1].plot(time_us, expected, "--", label="理论值")
    axes[1, 1].set_title("瞬时频率：线性斜率")
    axes[1, 1].set_xlabel("时间 (μs)")
    axes[1, 1].set_ylabel("频率 (MHz)")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)

    output = Path("artifacts/lfm_waveform.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    print(f"已生成：{output}")


if __name__ == "__main__":
    main()
