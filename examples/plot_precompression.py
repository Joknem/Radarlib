"""生成脉冲压缩前的传播与多目标教学图。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from radarforge import (
    LFMConfig,
    LFMPulseTrain,
    LFMPulseTrainConfig,
    PointTarget,
    Scene,
    simulate_pd_receive,
    simulate_scene_echo,
)
from radarforge.propagation import SPEED_OF_LIGHT_MPS


def configure_chinese_font() -> None:
    """优先加载 macOS 中文字体。"""
    font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=font_path).get_name()]
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    """绘制目标运动、回波延迟、传播相位和相干相消。"""
    configure_chinese_font()
    pulse = LFMConfig(20e6, 10e-6, 100e6)
    train = LFMPulseTrain(LFMPulseTrainConfig(pulse, 100e-6, 8))
    moving_target = PointTarget(300.0, radial_velocity_mps=30.0)
    scene = Scene([moving_target])
    fc_hz = 10e9

    times = np.linspace(0.0, 800e-6, 4000)
    target_ranges = moving_target.range_at(times)

    receive = simulate_pd_receive(
        train,
        scene,
        fc_hz,
        n_fast_samples=1000,
        fs_adc_hz=100e6,
        fast_time_start_s=0.0,
    )
    first_window = receive.rx_baseband[0]
    fast_us = receive.fast_times_s * 1e6

    cancellation_scene = Scene(
        [
            PointTarget(300.0, complex_scattering=1.0 + 0.0j),
            PointTarget(300.0, complex_scattering=-1.0 + 0.0j),
        ]
    )
    cancellation = simulate_scene_echo(train, cancellation_scene, times, fc_hz)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    figure.suptitle("RadarForge：脉冲压缩前的时延、运动与相干叠加", fontsize=15)

    axes[0, 0].plot(times * 1e6, target_ranges)
    axes[0, 0].set_title("目标距离随绝对时间变化")
    axes[0, 0].set_xlabel("时间 (μs)")
    axes[0, 0].set_ylabel("距离 (m)")

    axes[0, 1].plot(fast_us, np.abs(first_window), color="tab:orange")
    axes[0, 1].set_title("第一个 PD 接收窗口：延迟回波包络")
    axes[0, 1].set_xlabel("快时间 (μs)")
    axes[0, 1].set_ylabel("幅度")

    sweep_times = np.arange(train.config.n_pulses, dtype=np.float64) * train.config.pri_s
    # 对匀速目标求解 t_echo - τ(t_echo) = sweep_start，使采样点正好落在
    # 每个脉冲的回波起始位置，而不是因为时延随运动变化而偏离一个极小量。
    echo_sample_times = (sweep_times + 2.0 * moving_target.range_m / SPEED_OF_LIGHT_MPS) / (
        1.0 - 2.0 * moving_target.radial_velocity_mps / SPEED_OF_LIGHT_MPS
    )
    echo_samples = simulate_scene_echo(train, scene, echo_sample_times, fc_hz)
    axes[1, 0].plot(
        sweep_times * 1e6,
        np.unwrap(np.angle(echo_samples)),
        "o-",
        color="tab:purple",
    )
    axes[1, 0].set_title("每个脉冲回波采样点的传播相位")
    axes[1, 0].set_xlabel("脉冲开始时间 (μs)")
    axes[1, 0].set_ylabel("相位 (rad)")

    axes[1, 1].plot(times * 1e6, np.abs(cancellation), color="tab:red")
    axes[1, 1].set_title("相反复散射相位的相干相消")
    axes[1, 1].set_xlabel("时间 (μs)")
    axes[1, 1].set_ylabel("合成幅度")

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)

    output = Path("artifacts/precompression_propagation.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    print(f"已生成：{output}")


if __name__ == "__main__":
    main()
