"""功率、RCS、热噪声与 SNR 的可复现实验。

运行：uv run --extra viz python examples/04_power_noise.py
所有图像和数值报告保存到 artifacts/；无须修改全局随机种子。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from radarforge import (
    LFMConfig,
    LFMWaveform,
    PointTarget,
    Radar,
    RadarEquation,
    Scene,
    ThermalNoise,
    measure_snr_db,
    simulate_point_target_echo,
    snr_db,
)


def main() -> None:
    """绘制理论曲线与真正仿真采样，并输出 Monte Carlo SNR 报告。"""
    for path in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=path).get_name()]
            break
    plt.rcParams["axes.unicode_minus"] = False
    out = Path(__file__).resolve().parents[1] / "artifacts"
    out.mkdir(exist_ok=True)
    fc, fs, distance = 10e9, 16e6, 599.584916
    noise = ThermalNoise(290, 3)
    noise_power = noise.power_w(fs)
    # 用理论预算选择发射功率，使开启期间输入 SNR=-8 dB；不按实测样本重标定噪声。
    unit = RadarEquation(1, tx_gain_db=20, rx_gain_db=20)
    tx_power = noise_power * 10 ** (-8 / 10) / unit.received_power_w(distance, 1, fc)
    budget = RadarEquation(float(tx_power), tx_gain_db=20, rx_gain_db=20)
    wave = LFMWaveform(LFMConfig(0, 1e-3, fs))

    def sampled_power(r, sigma):
        echo = simulate_point_target_echo(
            wave, PointTarget(float(r), rcs_m2=float(sigma)), 100e-6, fc, link_budget=budget
        )
        return abs(echo) ** 2

    ranges = np.geomspace(150, 2400, 200)
    power = budget.received_power_w(ranges, 1, fc)
    checkpoints = np.array([150, 300, 600, 1200, 2400])
    measured = np.array([sampled_power(r, 1) for r in checkpoints])
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    fig.suptitle("绝对功率标定：10 GHz / 天线各 20 dB / 噪声系数 3 dB")
    ax[0, 0].loglog(ranges, np.sqrt(power), label="理论：幅度 ∝ 1/R²")
    ax[0, 0].loglog(checkpoints, np.sqrt(measured), "o", label="回波仿真采样")
    ax[0, 0].set(xlabel="距离 (m)", ylabel="IQ 幅度 (√W)", title="距离翻倍，幅度变为 1/4")
    ax[0, 1].semilogx(ranges, 10 * np.log10(power / 1e-3), label="理论接收功率")
    ax[0, 1].semilogx(checkpoints, 10 * np.log10(measured / 1e-3), "o", label="回波实测功率")
    ax[0, 1].axhline(10 * np.log10(noise_power / 1e-3), color="gray", ls="--", label="kTeq fs 噪声")
    ax[0, 1].set(xlabel="距离 (m)", ylabel="输入功率 (dBm)", title="距离翻倍，功率下降 12.04 dB")
    sigma = np.geomspace(0.1, 100, 100)
    ax[1, 0].loglog(sigma, budget.received_power_w(distance, sigma, fc), label="理论：功率 ∝ RCS")
    ax[1, 0].loglog(
        [0.1, 1, 10, 100],
        [sampled_power(distance, s) for s in [0.1, 1, 10, 100]],
        "o",
        label="回波实测功率",
    )
    ax[1, 0].set(xlabel="RCS (m²)", ylabel="接收功率 (W)", title="RCS 与散射相位分开")
    draw = noise.sample((100_000,), fs, seed=17) / np.sqrt(noise_power / 2)
    x = np.linspace(-4, 4, 200)
    ax[1, 1].hist(draw.real, bins=80, density=True, alpha=0.5, label="标准化 I")
    ax[1, 1].hist(draw.imag, bins=80, density=True, histtype="step", label="标准化 Q")
    ax[1, 1].plot(x, np.exp(-x * x / 2) / np.sqrt(2 * np.pi), label="标准正态密度")
    ax[1, 1].set(xlabel="分量 / sqrt(Pn/2)", ylabel="概率密度", title="I/Q 各占一半噪声功率")
    for axis in ax.flat:
        axis.legend()
        axis.grid(alpha=0.2)
    fig.savefig(out / "04_power_noise.png", dpi=160)
    plt.close(fig)

    scene = Scene([PointTarget(distance, rcs_m2=1)])
    report = []
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    fig.suptitle("SNR 验证：开启期输入 −8 dB；1024 次独立脉冲噪声试验")
    for pulse_us in [4, 8, 16]:
        radar = Radar.pulsed_lfm(
            fc_hz=fc,
            bandwidth_hz=8e6,
            pulse_width_s=pulse_us * 1e-6,
            pri_s=32e-6,
            n_pulses=1024,
            fs_adc_hz=fs,
            n_fast_samples=384,
        )
        clean = radar.simulate(scene, link_budget=budget)
        noisy = radar.simulate(scene, link_budget=budget, noise=noise, noise_seed=100 + pulse_us)
        active = abs(clean.rx_baseband) > 0
        input_snr = measure_snr_db(clean.rx_baseband, noisy.rx_baseband, active)
        peak = int(np.argmax(abs(clean.range_compressed[0])))
        output_snr = measure_snr_db(
            clean.range_compressed[:, peak], noisy.range_compressed[:, peak]
        )
        n = int(round(pulse_us * 1e-6 * fs))
        theoretical_gain = 10 * np.log10(n)
        report.append(
            {
                "pulse_width_us": pulse_us,
                "input_snr_db": input_snr,
                "output_snr_db": output_snr,
                "measured_gain_db": output_snr - input_snr,
                "theoretical_gain_db": theoretical_gain,
            }
        )
        if pulse_us == 8:
            t = np.arange(noisy.rx_baseband.shape[1]) / fs * 1e6
            ax[0, 0].plot(t, noisy.rx_baseband[0].real * 1e6, alpha=0.6, label="含噪声实部")
            ax[0, 0].plot(t, clean.rx_baseband[0].real * 1e6, label="无噪声实部")
            ax[0, 0].set(xlabel="接收快时间 (μs)", ylabel="IQ 实部 (μ√W)", title="PD 原始复基带")
            delay = clean.fast_times_s * 299_792_458 / 2
            ax[0, 1].plot(delay, abs(noisy.range_compressed[0]) / n * 1e6, label="含噪脉压 / N")
            ax[0, 1].plot(delay, abs(clean.range_compressed[0]) / n * 1e6, label="无噪脉压 / N")
            ax[0, 1].axvline(distance, color="gray", ls="--", label="真实目标距离")
            ax[0, 1].set(
                xlim=(0, 1200),
                xlabel="距离 (m)",
                ylabel="归一化脉压幅度 (μ√W)",
                title="处理增益来自相干积累",
            )
    ax[1, 0].plot(
        [r["pulse_width_us"] for r in report],
        [r["theoretical_gain_db"] for r in report],
        label="理论 10 log10(fs T)",
    )
    ax[1, 0].plot(
        [r["pulse_width_us"] for r in report],
        [r["measured_gain_db"] for r in report],
        "o",
        label="仿真实测 SNR 增益",
    )
    ax[1, 0].set(xlabel="脉宽 (μs)", ylabel="处理增益 (dB)", title="同一距离单元的统计 SNR")
    fmcw = Radar.fmcw(
        fc_hz=fc,
        bandwidth_hz=20e6,
        chirp_duration_s=20e-6,
        chirp_period_s=25e-6,
        n_chirps=64,
        fs_adc_hz=16e6,
    )
    f_clean = fmcw.simulate(scene, link_budget=budget)
    f_noisy = fmcw.simulate(scene, link_budget=budget, noise=noise, noise_seed=77)
    window = np.hanning(f_clean.dechirped_if.shape[1])
    freq = np.fft.fftfreq(len(window), 1 / fmcw.fs_adc_hz)
    good = freq >= 0
    r_axis = freq[good] * 299_792_458 / (2 * fmcw.bandwidth_hz / fmcw.chirp_duration_s)
    for value, label in [(f_noisy, "含噪 IF"), (f_clean, "无噪 IF")]:
        spec = np.fft.fft(value.dechirped_if[0] * window) / window.sum()
        ax[1, 1].plot(
            r_axis, 10 * np.log10(np.maximum(abs(spec[good]) ** 2, 1e-30) / 1e-3), label=label
        )
    ax[1, 1].set(
        xlim=(0, 1200),
        xlabel="距离 (m)",
        ylabel="窗增益归一化 FFT 功率 (dBm)",
        title="FMCW 的 IF 噪声也进入距离 FFT",
    )
    for axis in ax.flat:
        axis.legend()
        axis.grid(alpha=0.2)
    fig.savefig(out / "04_snr_gain.png", dpi=160)
    plt.close(fig)
    summary = {
        "tx_power_w": float(tx_power),
        "noise_power_w": noise_power,
        "noise_seed_pd": [104, 108, 116],
        "noise_seed_fmcw": 77,
        "reference_input_snr_db": float(
            snr_db(budget.received_power_w(distance, 1, fc), noise_power)
        ),
        "matched_filter_trials": report,
    }
    (out / "04_power_noise_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"已生成教学图与报告：{out}")


if __name__ == "__main__":
    main()
