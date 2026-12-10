"""多接收 ULA 与 Bartlett 教学实验。

运行：uv run --extra viz python examples/06_ula_bartlett.py
输出至被 Git 忽略的 artifacts/：通道相位图、角度谱、阵列 SNR 及 JSON 报告。
所有测角都消费仿真 IQ；真值只用于选择教学距离单元和画参考线。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    FMCWRadar,
    PointTarget,
    PulsedLFMRadar,
    Scene,
    SignalComponents,
    SNRNoise,
    UniformLinearArray,
    bartlett_spectrum,
    beamform_bartlett_components,
)
from radarforge.plotting import _setup_font, plot_bartlett

C = 299_792_458.0
FC, FS, PULSES, PRI = 10e9, 16e6, 128, 32e-6
RANGE = 64 / FS * C / 2  # 整数采样时延，排除脉压栅格失配的干扰。
ANGLES = np.linspace(-70, 70, 1401)
OUTPUT = Path(__file__).resolve().parents[1] / "artifacts"


def select_pd_range(result) -> SignalComponents:
    """预选真值距离处的全部通道和脉冲；K=PULSES，保留同级噪声方差。"""
    index = int(np.argmin(abs(result.rdm.range_axis_m - RANGE)))
    part = result.components["range_compressed"]
    variance = np.broadcast_to(part.expected_noise_power, part.signal.shape)[:, :, index]
    return SignalComponents(
        "range_compressed_selected",
        part.signal[:, :, index],
        part.noise[:, :, index],
        part.received[:, :, index],
        variance,
        part.power_unit,
    )


def main() -> None:
    """生成理论与仿真对照，并记录所有角度谱的快拍来源。"""
    OUTPUT.mkdir(exist_ok=True)
    _setup_font()
    array = UniformLinearArray(8, C / FC / 2)
    pd = PulsedLFMRadar(FC, 8e6, 8e-6, PRI, PULSES, FS, 320, rx_array=array)
    fmcw = FMCWRadar(FC, 8e6, 20e-6, 25e-6, PULSES, FS, rx_array=array)
    noise = SNRNoise(snr_db=-10, reference="fixed", reference_power=1, power_unit="normalized")
    report = {
        "array": {"n_elements": 8, "spacing_m": array.spacing_m},
        "scope": "PD 真值距离脉压单元；8 通道、128 脉冲；不减慢时间均值",
        "noise": "各阵元开启期单位信号功率参考，期望输入 SNR=-10 dB",
        "phase_checks": [],
        "scenarios": [],
    }

    # 原始接收相位与 IF 相位均从仿真分量中提取；理论线只用于核验。
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for angle, color in zip([-30, 0, 30], ["#2864b4", "#64748b", "#d05b33"], strict=True):
        result = fmcw.simulate(Scene([PointTarget(RANGE, azimuth_deg=angle)]))
        for axis, stage, sign in zip(axes, ["rx_baseband", "dechirped_if"], [1, -1], strict=True):
            data = result.components[stage].signal[:, 0, 100]
            phase = np.rad2deg(np.unwrap(np.angle(data / data[0])))
            expected = sign * 180 * np.arange(8) * np.sin(np.deg2rad(angle))
            axis.plot(np.arange(8), expected, color=color, alpha=0.65)
            axis.scatter(np.arange(8), phase, color=color, label=f"目标 {angle:+d}°")
            error = float(np.max(abs(phase - expected)))
            report["phase_checks"].append(
                {"angle_deg": angle, "stage": stage, "max_error_deg": error}
            )
    for axis, title in zip(
        axes, ["原始接收：正方位角 → 正相位梯度", "FMCW IF：共轭使相位梯度反向"], strict=True
    ):
        axis.set(
            title=title, xlabel="接收通道索引（沿 +y 排列）", ylabel="相对通道 0 的展开相位 (度)"
        )
        axis.set_xticks(range(8))
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle("8 阵元、间距 λ/2：实线为理论，圆点为实际仿真 IQ", fontsize=15)
    figure.text(
        0.5,
        0.025,
        "观察斜率：±30° 对应相邻阵元 ±90°；若符号反了，先检查通道顺序和 Dechirp 共轭。",
        ha="center",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.94))
    figure.savefig(OUTPUT / "06_channel_phase.png", dpi=160)
    plt.close(figure)

    # 双目标取相反的整数 Doppler 频点，使跨整 CPI 的交叉项接近零。
    # 这是同一距离单元上的多脉冲角度谱，并未在同一 Doppler 单元里混合两种速度。
    velocity = 3 * (C / FC) / (2 * PULSES * PRI)
    scenarios = [
        ("单目标：+20°", [20], [0]),
        ("分离双目标：−25° / +20°", [-25, 20], [-velocity, velocity]),
        ("相邻双目标：−2° / +2°，主瓣合并", [-2, 2], [-velocity, velocity]),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    for axis, (title, angles, velocities) in zip(axes.flat, scenarios, strict=False):
        scene = Scene(
            [
                PointTarget(RANGE, radial_velocity_mps=v, azimuth_deg=a)
                for a, v in zip(angles, velocities, strict=True)
            ]
        )
        selected = select_pd_range(pd.simulate(scene, noise=noise, noise_seed=42))
        pure = bartlett_spectrum(selected.signal, array, FC, ANGLES)
        received = bartlett_spectrum(selected.received, array, FC, ANGLES)
        noise_spectrum = bartlett_spectrum(selected.noise, array, FC, ANGLES)
        reference = float(pure.power.max())
        for spectrum, label in [
            (pure, "纯信号"),
            (received, "含噪接收"),
            (noise_spectrum, "本次噪声"),
        ]:
            plot_bartlett(spectrum, reference_power=reference, label=label, axis=axis)
        variance = float(np.mean(selected.expected_noise_power)) / array.n_elements
        axis.axhline(
            10 * np.log10(variance / reference), color="gray", linestyle=":", label="期望噪声底"
        )
        for angle in angles:
            axis.axvline(angle, color="black", linestyle="--", alpha=0.35)
        axis.set(title=title, ylim=(-45, 3), xlim=(-60, 60))
        axis.legend(fontsize=9)
        local_peaks = (
            np.flatnonzero(
                (received.power[1:-1] > received.power[:-2])
                & (received.power[1:-1] > received.power[2:])
            )
            + 1
        )
        # 仅报告距最高峰 6 dB 内的局部峰，不根据真值数量强行挑出旁瓣。
        visible_peaks = local_peaks[
            received.power[local_peaks] >= received.power.max() * 10 ** (-6 / 10)
        ]
        report["scenarios"].append(
            {
                "title": title,
                "true_angles_deg": angles,
                "velocities_mps": velocities,
                "local_peaks_within_6db_deg": sorted(ANGLES[visible_peaks].tolist()),
                "note": "局部峰只是教学诊断，旁瓣不表示额外目标；近角双目标可能只有一个主瓣",
                "n_snapshots": received.n_snapshots,
            }
        )
    result = fmcw.simulate(Scene([PointTarget(RANGE, azimuth_deg=20)]), noise=noise, noise_seed=42)
    ri = int(np.argmin(abs(result.rdm.range_axis_m - RANGE)))
    vi = int(np.argmin(abs(result.rdm.velocity_axis_mps)))
    # 单个 RDM 单元只有一个空间快拍，明确保留 K=1，不伪装多快拍统计。
    x = result.rdm.data[:, vi, ri, None]
    correct = bartlett_spectrum(x, array, FC, ANGLES, phase_convention="conjugated")
    wrong = bartlett_spectrum(x, array, FC, ANGLES)
    for spectrum, label in [(correct, "正确：conjugated"), (wrong, "错误示范：receive")]:
        plot_bartlett(
            spectrum, reference_power=float(correct.power.max()), label=label, axis=axes[1, 1]
        )
    axes[1, 1].axvline(20, color="black", linestyle="--", alpha=0.4)
    axes[1, 1].set(title="FMCW 单个 RDM 单元：错误约定会镜像角度", ylim=(-45, 3), xlim=(-60, 60))
    axes[1, 1].legend()
    report["fmcw_rdm"] = {
        "n_snapshots": 1,
        "correct_peak_deg": float(ANGLES[np.argmax(correct.power)]),
        "wrong_sign_peak_deg": float(ANGLES[np.argmax(wrong.power)]),
    }
    figure.suptitle("Bartlett 角度谱：前三图比较分量，第四图验证相位符号", fontsize=15)
    figure.text(
        0.5,
        0.018,
        "观察：分离目标有两个主峰，近角目标会合并；扫描更密不能增加孔径。异常时先核对相位，再核对选区和噪声。",
        ha="center",
    )
    figure.tight_layout(rect=(0, 0.045, 1, 0.95))
    figure.savefig(OUTPUT / "06_bartlett_spectra.png", dpi=160)
    plt.close(figure)

    # 同一输入功率预算下改变阵元数，比较匹配角度上的阵列增益。
    counts, expected_snr, measured_snr = [1, 2, 4, 8, 16], [], []
    input_snr = None
    for count in counts:
        current = UniformLinearArray(count, array.spacing_m)
        radar = PulsedLFMRadar(FC, 8e6, 8e-6, PRI, PULSES, FS, 320, rx_array=current)
        part = select_pd_range(
            radar.simulate(Scene([PointTarget(RANGE, azimuth_deg=20)]), noise=noise, noise_seed=42)
        )
        input_snr = part.snr_report(scope="真值距离处所有通道和脉冲，空间处理前").expected_snr_db
        beam = beamform_bartlett_components(part, current, FC, [20])
        stats = beam.snr_report(scope="真值距离处 +20 度波束、128 个脉冲，空间处理后")
        expected_snr.append(stats.expected_snr_db)
        measured_snr.append(stats.measured_snr_db)
    theory = input_snr + 10 * np.log10(counts)
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(counts, theory, "-", label="脉压单元输入 SNR + 10log10(M)")
    axis.plot(counts, expected_snr, "o", label="仿真信号 / 解析噪声方差")
    axis.plot(counts, measured_snr, "x--", label="单次噪声实现测量")
    axis.set(
        title="匹配方向的 Bartlett 阵列增益",
        xlabel="接收阵元数 M",
        ylabel="所选距离与角度的 SNR (dB)",
        xticks=counts,
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.text(
        0.5,
        0.025,
        "观察：阵元数翻倍约提升 3 dB；若不符，先检查噪声独立性、权重归一化和统计范围。",
        ha="center",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(OUTPUT / "06_array_snr.png", dpi=160)
    plt.close(figure)
    report["array_gain"] = {
        "counts": counts,
        "expected_snr_db": expected_snr,
        "measured_snr_db": measured_snr,
        "max_theory_error_db": float(np.max(abs(np.array(expected_snr) - theory))),
    }
    (OUTPUT / "06_ula_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
