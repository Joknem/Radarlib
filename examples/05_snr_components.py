"""分量、各阶段 SNR 和固定参考实验：uv run --extra viz python examples/05_snr_components.py。

所有报告与科学图写入 artifacts/，不向源码目录写临时测试文件。
"""

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radarforge import PointTarget, Radar, RadarEquation, Scene, SNRNoise, ThermalNoise
from radarforge.plotting import _setup_font, plot_rdm_components


def main() -> None:
    """用已知目标单元观测处理增益，用多种噪声实现检验其统计量。"""
    _setup_font()
    out = Path(__file__).resolve().parents[1] / "artifacts"
    out.mkdir(exist_ok=True)
    fs, width, pulses = 16e6, 8e-6, 128
    distance = 64 / fs * 299792458 / 2
    scene = Scene([PointTarget(distance, rcs_m2=1)])
    budget = RadarEquation(1, tx_gain_db=20, rx_gain_db=20)
    radar = Radar.pulsed_lfm(
        fc_hz=10e9,
        bandwidth_hz=8e6,
        pulse_width_s=width,
        pri_s=32e-6,
        n_pulses=pulses,
        fs_adc_hz=fs,
        n_fast_samples=320,
    )
    calibration = SNRNoise(snr_db=-12, reference="target_t0", target_index=0)
    result = radar.simulate(scene, link_budget=budget, noise=calibration, noise_seed=42)
    raw = result.components["rx_baseband"]
    compressed = result.components["range_compressed"]
    rdm = result.components["rdm"]
    r_index = int(np.argmin(abs(result.rdm.range_axis_m - distance)))
    v_index = int(np.argmin(abs(result.rdm.velocity_axis_mps)))
    active = abs(raw.signal) > 0
    c_mask = np.zeros(compressed.signal.shape, dtype=bool)
    c_mask[:, r_index] = True
    r_mask = np.zeros(rdm.signal.shape, dtype=bool)
    r_mask[v_index, r_index] = True
    reports = [
        raw.snr_report(active, scope="原始输入：仅单目标回波开启样本"),
        compressed.snr_report(c_mask, scope="脉压后：已知目标距离单元，跨全部脉冲"),
        rdm.snr_report(r_mask, scope="RDM：已知静止目标距离/速度单元"),
    ]

    # 同一目标单元使用 64 个独立噪声实现估计噪声功率；不对每次实现取峰。
    trial_powers = []
    for seed in range(100, 164):
        trial = radar.simulate(scene, link_budget=budget, noise=calibration, noise_seed=seed)
        trial_powers.append(
            [
                np.mean(abs(trial.noise[active]) ** 2),
                np.mean(abs(trial.components["range_compressed"].noise[:, r_index]) ** 2),
                abs(trial.components["rdm"].noise[v_index, r_index]) ** 2,
            ]
        )
    trial_powers = np.asarray(trial_powers)
    measured_power = trial_powers.mean(axis=0)
    signal_power = np.array([r.signal_power for r in reports])
    measured_snr = 10 * np.log10(signal_power / measured_power)
    # 对均值噪声功率使用近似正态区间，再转换为 SNR 区间；不是单次单元的区间。
    se = trial_powers.std(axis=0, ddof=1) / np.sqrt(len(trial_powers))
    lower = 10 * np.log10(signal_power / (measured_power + 1.96 * se))
    upper = 10 * np.log10(signal_power / np.maximum(measured_power - 1.96 * se, 1e-300))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("分量与 SNR：每个数值都对应明确的处理阶段和统计范围")
    t = result.input_fast_times_s * 1e6
    axes[0, 0].plot(t, raw.received[0].real * 1e6, alpha=0.7, label="接收实部")
    axes[0, 0].plot(t, raw.signal[0].real * 1e6, label="信号实部")
    sigma = np.sqrt(raw.expected_noise_power / 2) * 1e6
    axes[0, 0].fill_between(t, -sigma, sigma, alpha=0.15, color="gray", label="噪声 I 分量 ±1σ")
    axes[0, 0].set(
        xlabel="输入快时间 (μs)",
        ylabel="实部 (μ√W)",
        title="开启期设定 −12 dB；全窗口 SNR 含占空比",
    )
    n = round(fs * width)
    for data, label in [(compressed.signal, "纯信号"), (compressed.received, "接收结果")]:
        power = np.mean(abs(data) ** 2, axis=0) / n**2
        axes[0, 1].plot(
            result.rdm.range_axis_m, 10 * np.log10(np.maximum(power, 1e-30) / 1e-3), label=label
        )
    expected = compressed.expected_noise_power / n**2
    axes[0, 1].plot(
        result.rdm.range_axis_m, 10 * np.log10(expected / 1e-3), "--", label="解析输出噪声功率"
    )
    axes[0, 1].axvline(distance, color="gray", ls=":", label="目标真值")
    axes[0, 1].set(
        xlim=(0, 1200),
        ylim=(-150, -90),
        xlabel="距离 (m)",
        ylabel="脉压 / N 后功率 (dBm)",
        title="距离剖面：跨脉冲平均，统一绝对尺度",
    )
    x = np.arange(3)
    axes[1, 0].plot(x, [r.expected_snr_db for r in reports], "o-", label="信号真值 / 解析噪声")
    axes[1, 0].errorbar(
        x + 0.06,
        measured_snr,
        yerr=[measured_snr - lower, upper - measured_snr],
        fmt="s",
        capsize=4,
        label="64 个种子实测 / 约 95% 区间",
    )
    axes[1, 0].set(
        xticks=x,
        xticklabels=["输入开启期", "脉压目标距离单元", "RDM 目标单元"],
        ylabel="SNR (dB)",
        title="慢时间 Hann 窗已计入理论噪声增益",
    )

    reference = budget.received_power_w(distance, 1, 10e9)
    fixed = SNRNoise(snr_db=-12, reference="fixed", reference_power=reference, power_unit="W")
    ranges = distance * np.array([0.5, 1, 2])
    fixed_snr, recalibrated = [], []
    for r in ranges:
        target_scene = Scene([PointTarget(float(r), rcs_m2=1)])
        for model, values in [(fixed, fixed_snr), (calibration, recalibrated)]:
            scan = radar.simulate(
                target_scene,
                link_budget=budget,
                noise=model,
                noise_seed=42,
                retain_components=False,
            )
            values.append(scan.metadata["target_link_budgets_at_t0"][0]["input_snr_db_at_t0"])
    axes[1, 1].semilogx(ranges, fixed_snr, "o-", label="固定参考功率 → 噪声保持不变")
    axes[1, 1].semilogx(ranges, recalibrated, "s--", label="每次 target_t0 标定 → SNR 保持不变")
    axes[1, 1].set(
        xlabel="目标距离 (m)",
        ylabel="开启期输入预算 SNR (dB)",
        title="距离扫描必须明确是否重新标定噪声",
    )
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=9)
    fig.savefig(out / "05_snr_stages.png", dpi=160)
    plt.close(fig)

    fig, axes = plot_rdm_components(result, targets=[(distance, 0)])
    for axis in axes.flat:
        axis.set_xlim(0, 1200)
        axis.set_ylim(-15, 15)
    fig.savefig(out / "05_pd_components.png", dpi=160)
    plt.close(fig)
    # FMCW 使用物理热噪声模式，验证两种配置最终共享同一分量/可视化协议。
    fmcw = Radar.fmcw(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        chirp_duration_s=20e-6,
        chirp_period_s=25e-6,
        n_chirps=128,
        fs_adc_hz=fs,
    )
    f_result = fmcw.simulate(scene, link_budget=budget, noise=ThermalNoise(290, 3), noise_seed=42)
    fig, axes = plot_rdm_components(f_result, targets=[(distance, 0)])
    for axis in axes.flat:
        axis.set_xlim(0, 1200)
        axis.set_ylim(-20, 20)
    fig.savefig(out / "05_fmcw_components.png", dpi=160)
    plt.close(fig)
    summary = {
        "pd_reference": result.metadata,
        "pd_selected_reports": [asdict(r) for r in reports],
        "pd_full_array_reports": {name: asdict(r) for name, r in result.snr_reports.items()},
        "monte_carlo_seeds": [100, 163],
        "monte_carlo_snr_db": measured_snr.tolist(),
        "monte_carlo_approx_95_interval_db": [lower.tolist(), upper.tolist()],
        "fixed_reference_scan_snr_db": fixed_snr,
        "recalibrated_scan_snr_db": recalibrated,
        "fmcw_noise_model": f_result.metadata["noise_model"],
    }
    (out / "05_snr_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    )
    print("各阶段解析 SNR (dB)：", [round(r.expected_snr_db, 3) for r in reports])
    print("64 种子统计 SNR (dB)：", np.round(measured_snr, 3).tolist())
    print(f"已保存三张图与报告：{out}")


if __name__ == "__main__":
    main()
