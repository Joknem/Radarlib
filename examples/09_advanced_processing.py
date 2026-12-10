"""MTI、CFAR 和测角算法的科学诊断；结果不将 MUSIC 伪谱当作 SNR。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import UniformLinearArray, cfar_power_2d, music_spectrum, mvdr_spectrum
from radarforge.doa import bartlett_spectrum
from radarforge.plotting import _setup_font


def main():
    """保存解析响应、统一输入角度谱和固定背景检测图。"""
    _setup_font()
    output = Path("artifacts/advanced")
    output.mkdir(parents=True, exist_ok=True)
    array = UniformLinearArray(12, 299792458 / 10e9 / 2)
    rng = np.random.default_rng(27)
    signals = rng.normal(size=(2, 256)) + 1j * rng.normal(size=(2, 256))
    samples = array.steering_vector(np.array([-6.0, 6.0]), 10e9) @ signals + 0.2 * (
        rng.normal(size=(12, 256)) + 1j * rng.normal(size=(12, 256))
    )
    scan = np.linspace(-40, 40, 801)
    results = [
        bartlett_spectrum(samples, array, 10e9, scan),
        mvdr_spectrum(samples, array, 10e9, scan),
        music_spectrum(samples, array, 10e9, scan, n_sources=2),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    omega = np.linspace(-np.pi, np.pi, 1001)
    for order in (1, 2):
        axes[0].plot(
            omega / 2 / np.pi,
            20 * np.log10(np.maximum(abs(1 - np.exp(-1j * omega)) ** order, 1e-4)),
            label=f"{order + 1} 脉冲 MTI",
        )
    axes[0].set(
        title="MTI 解析速度频率响应", xlabel="Doppler / PRF", ylabel="幅度增益 / dB", ylim=(-60, 15)
    )
    axes[0].legend()
    for result in results:
        # 只比较形状时使用各自归一化，明确不能据此比较输出 SNR。
        axes[1].plot(
            scan,
            10 * np.log10(np.maximum(result.power / result.power.max(), 1e-8)),
            label=result.method,
        )
    axes[1].set(
        title="相同快拍：归一化谱形比较",
        xlabel="方位角 / °",
        ylabel="各谱相对自身峰值 / dB",
        ylim=(-45, 2),
    )
    axes[1].legend()
    power = rng.exponential(size=(64, 100))
    power[32, 50] = 25
    power[32, 52] = 12
    ca = cfar_power_2d(power, pfa=0.01)
    os = cfar_power_2d(power, pfa=0.01, method="os")
    axes[2].plot(power[32], label="观测功率")
    axes[2].plot(ca.threshold_power[32], label="CA 门限")
    axes[2].plot(os.threshold_power[32], label="OS 门限")
    axes[2].set(
        title="独立指数背景：门限与邻近强值", xlabel="距离单元", ylabel="线性功率", ylim=(0, 30)
    )
    axes[2].legend()
    fig.savefig(output / "algorithms.png", dpi=150)
    plt.close(fig)
    print(output.resolve())


if __name__ == "__main__":
    main()
