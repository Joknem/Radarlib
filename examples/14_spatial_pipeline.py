"""完整 PD 仿真验证独立空间节点；观察选区如何改变可辨识信息。"""

import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    SampleCovariance,
    Scene,
    SnapshotSelector,
    SNRNoise,
    SpatialAngleEstimator,
    UniformLinearArray,
)
from radarforge.plotting import _setup_font


def main():
    """保存可复现实验配置、空间诊断及四幅有物理解释的科学图。"""
    _setup_font()
    output = Path("artifacts/spatial-pipeline")
    output.mkdir(parents=True, exist_ok=True)
    fc, pri, pulses = 10e9, 100e-6, 64
    wavelength = 299792458 / fc
    velocities = np.array([4, -6]) / (pri * pulses) * wavelength / 2
    angles = [-20, 30]
    array = UniformLinearArray(8, wavelength / 2)
    radar = PulsedLFMRadar(fc, 2e6, 8e-6, pri, pulses, 8e6, 160, rx_array=array)
    frontend = radar.acquire(
        Scene(
            [
                PointTarget(300, radial_velocity_mps=v, azimuth_deg=a)
                for v, a in zip(velocities, angles, strict=True)
            ]
        ),
        noise=SNRNoise(snr_db=15, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=2718,
    )
    block = frontend.range_profiles
    base = RadarProcessor.from_config(
        {"slow_window": "rect", "group_detections": True, "max_detections": 8}
    )
    narrow = base.process(block)
    wide = (
        base.with_step("snapshots", SnapshotSelector("range_pulses"))
        .with_step("covariance", SampleCovariance())
        .with_step("angle", SpatialAngleEstimator("music", n_sources=2))
        .process(block)
    )
    range_bin = int(np.argmin(abs(block.range_axis_m - 300)))
    candidates = [(i, d) for i, d in enumerate(narrow.detections) if abs(d.range_m - 300) < 20]
    indices = [
        min(candidates, key=lambda pair: abs(pair[1].velocity_mps - v))[0] for v in velocities
    ]
    wide_index = next(i for i, d in enumerate(wide.detections) if d.range_bin == range_bin)
    full = wide.angle_spectra[wide_index]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    power = narrow.detection_power
    image = axes[0, 0].pcolormesh(
        narrow.rdm.range_axis_m,
        narrow.rdm.velocity_axis_mps,
        10 * np.log10(np.maximum(power / power.max(), 1e-8)),
        cmap="viridis",
        vmin=-45,
        vmax=0,
        shading="auto",
    )
    axes[0, 0].set(
        xlim=(150, 450),
        ylim=(-30, 30),
        xlabel="距离 / m",
        ylabel="远离速度 / (m/s)",
        title="同一距离、两个速度：RDM 保留分离信息",
    )
    fig.colorbar(image, ax=axes[0, 0], label="观测功率相对峰值 / dB")
    for i, angle in zip(indices, angles, strict=True):
        detection, spectrum = narrow.detections[i], narrow.angle_spectra[i]
        sample = narrow.rdm.data[:, detection.doppler_bin, detection.range_bin]
        phase = np.unwrap(np.angle(sample))
        phase -= phase[0]
        axes[0, 1].plot(np.arange(8), phase, "o", label=f"单元测量 {angle}°")
        axes[0, 1].plot(
            np.arange(8),
            np.arange(8) * np.pi * np.sin(np.deg2rad(angle)),
            "--",
            label=f"理论 {angle}°",
        )
        axes[1, 0].plot(
            spectrum.scan_angles_deg,
            10 * np.log10(np.maximum(spectrum.power / spectrum.power.max(), 1e-8)),
            label=f"Bartlett：对应 {detection.velocity_mps:.2f} m/s",
        )
    axes[0, 1].set(
        xlabel="接收通道",
        ylabel="相对通道 0 的相位 / rad",
        title="PD 半波长 ULA：相邻相位差 π sin(θ)",
    )
    axes[0, 1].legend(fontsize=9)
    axes[1, 0].plot(
        full.scan_angles_deg,
        10 * np.log10(np.maximum(full.power / full.power.max(), 1e-8)),
        color="black",
        label="MUSIC：全部脉冲，候选角未关联速度",
    )
    axes[1, 0].set(
        xlim=(-60, 60),
        ylim=(-40, 2),
        xlabel="方位角 / °",
        ylabel="各谱相对自身峰值 / dB（不是 SNR）",
        title="选区决定含有哪些目标；谱形不能代替关联",
    )
    axes[1, 0].legend(fontsize=9)
    for spectrum, label in [
        (narrow.angle_spectra[indices[0]], "单个 RDM 单元：K=1"),
        (full, "同一距离全部脉冲：K=64"),
    ]:
        eigenvalues = np.maximum(spectrum.spatial_metadata["covariance"]["eigenvalues"], 0)[::-1]
        axes[1, 1].plot(
            np.arange(1, 9),
            10 * np.log10(np.maximum(eigenvalues / eigenvalues[0], 1e-14)),
            "o-",
            label=label,
        )
    axes[1, 1].set(
        xlabel="特征值序号（从大到小）",
        ylabel="相对最大特征值 / dB",
        ylim=(-145, 5),
        title="单快拍二阶矩秩一；多脉冲可保留两个信号子空间",
    )
    axes[1, 1].legend(fontsize=9)
    fig.suptitle(
        f"RadarForge {version('radarforge')} · PD 10 GHz / 2 MHz / 8 通道 / 64 脉冲 · seed=2718",
        fontsize=13,
    )
    fig.savefig(output / "snapshot-covariance.png", dpi=150)
    plt.close(fig)
    report = {
        "version": version("radarforge"),
        "pipeline_version": 2,
        "parameters": {
            "fc_hz": fc,
            "pri_s": pri,
            "pulses": pulses,
            "noise_seed": 2718,
            "bandwidth_hz": 2e6,
            "fs_adc_hz": 8e6,
            "input_snr_db": 15,
            "snr_reference": "fixed power=1 normalized",
            "angles_deg": angles,
            "velocities_mps": velocities.tolist(),
            "range_m": 300,
        },
        "range_profile_shape": list(block.data.shape),
        "rdm_shape": list(narrow.rdm.data.shape),
        "cell_angles_deg": [narrow.detections[i].azimuth_deg for i in indices],
        "range_angle_candidates_deg": full.estimated_angles_deg.tolist(),
        "range_angles_associated": wide.detections[wide_index].azimuth_deg,
        "rdm_max_abs_difference": float(np.max(abs(narrow.rdm.data - wide.rdm.data))),
        "cell_diagnostics": narrow.angle_spectra[indices[0]].spatial_metadata,
        "range_diagnostics": full.spatial_metadata,
        "reading": {
            "rdm": "两个目标同距离而速度不同；若只剩一个峰，先查慢时间窗与 CPI 分辨率。",
            "phase": "实测点应贴合理想相位斜率；符号反向先查混频约定和通道顺序。",
            "spectrum": "全脉冲 MUSIC 给两个候选角；不能把两个角分别随意挂到某速度上。",
            "eigenvalues": "K=1 的 XXᴴ 始终秩至多一；对角加载不能凭空创造第二个信号源。",
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "range_profile_shape",
                    "rdm_shape",
                    "cell_angles_deg",
                    "range_angle_candidates_deg",
                    "rdm_max_abs_difference",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
