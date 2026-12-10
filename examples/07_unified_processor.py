"""复现 CFAR 保护窗修正及仿真距离像接入统一后端的诊断图。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    FMCWRadar,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    Scene,
    SNRNoise,
    UniformLinearArray,
)
from radarforge.plotting import _setup_font
from radarforge.processing import ca_cfar_2d


def main():
    """保存可复现科学图，色标引用实际功率而非分别归一化的曲线。"""
    _setup_font()
    output = Path("artifacts/unified")
    output.mkdir(parents=True, exist_ok=True)
    data = np.ones((15, 15), complex)
    data[8, 7] = 10
    fixed = ca_cfar_2d(data, (2, 2), (1, 1), 5)
    layout = np.ones((7, 7))
    layout[2:5, 2:5] = 0
    layout[3, 3] = 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].imshow(layout, origin="lower", cmap="viridis", vmin=0, vmax=2)
    axes[0].set(title="训练区 / 居中保护区 / 检测单元", xlabel="距离单元", ylabel="Doppler 单元")
    axes[1].bar(["旧偏移窗口", "修正窗口", "理论"], [17.375, fixed.threshold_power[7, 7], 5])
    axes[1].set(title="保护区强值不应抬高门限", ylabel="线性功率阈值")
    fig.savefig(output / "cfar_guard.png", dpi=150)
    plt.close(fig)
    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    radars = [
        PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160, rx_array=array),
        FMCWRadar(10e9, 8e6, 20e-6, 25e-6, 32, 8e6, rx_array=array),
    ]
    scene = Scene([PointTarget(300, azimuth_deg=-25)])
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, radar in enumerate(radars):
        frontend = radar.acquire(
            scene,
            noise=SNRNoise(
                snr_db=10, reference="fixed", reference_power=1, power_unit="normalized"
            ),
            noise_seed=8,
        )
        block = frontend.range_profiles
        result = RadarProcessor.from_config({"max_detections": 4}).process(block)
        power = 10 * np.log10(np.maximum(result.detection_power, 1e-16))
        power[:, ~np.all(block.validity[0], axis=0)] = np.nan
        mesh = axes[row, 0].pcolormesh(
            result.rdm.range_axis_m,
            result.rdm.velocity_axis_mps,
            power,
            shading="auto",
            vmin=0,
            vmax=70,
        )
        axes[row, 0].set(
            title=f"{frontend.mode.upper()} 统一后端 RDM（dB，相对单位功率）",
            xlabel="距离 / m",
            ylabel="远离速度 / (m/s)",
        )
        fig.colorbar(mesh, ax=axes[row, 0], label="dB，相对单位功率")
        point = result.detections[0]
        phase = np.unwrap(np.angle(result.rdm.data[:, point.doppler_bin, point.range_bin]))
        phase -= phase[0]
        axes[row, 1].plot(np.arange(4), phase, "o-", label="观测")
        sign = 1 if block.phase_convention == "receive" else -1
        axes[row, 1].plot(
            np.arange(4), sign * np.pi * np.arange(4) * np.sin(np.deg2rad(-25)), "--", label="理论"
        )
        axes[row, 1].set(
            title=f"空间约定：{block.phase_convention}", xlabel="通道", ylabel="相对相位 / rad"
        )
        axes[row, 1].legend()
        spectrum = result.angle_spectra[0]
        axes[row, 2].plot(
            spectrum.scan_angles_deg, 10 * np.log10(np.maximum(spectrum.power, 1e-16))
        )
        axes[row, 2].axvline(-25, ls="--", color="black", label="评估真值 -25°")
        axes[row, 2].set(
            title="由检测单元快拍生成 Bartlett 谱", xlabel="方位角 / °", ylabel="功率 / dB"
        )
        axes[row, 2].legend()
    fig.savefig(output / "unified_pd_fmcw.png", dpi=150)
    plt.close(fig)
    print(output.resolve())


if __name__ == "__main__":
    main()
