"""前端观测保存、换脉压续算，以及有色噪声方差的可复现实验。"""

import copy
import json
import uuid
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import convolution_matrix

from radarforge import (
    FastTimeCovariance,
    FMCWRadar,
    FrontendPipeline,
    MatchedFilterStage,
    PointTarget,
    PulsedLFMRadar,
    ReceiverChain,
    ReceiverStage,
    Scene,
    SNRNoise,
    UniformLinearArray,
    load_frontend_record,
    save_frontend_record,
)
from radarforge.config import DEFAULT_CONFIG
from radarforge.plotting import _setup_font


def noise_experiment(mode):
    """4096 个独立脉冲估计逐单元方差，保留解析相关项和错误白噪声近似对照。"""
    count, fs = 4096, 4e6
    radar = (
        PulsedLFMRadar(10e9, 1e6, 2e-6, 32e-6, count, fs, 64)
        if mode == "pd"
        else FMCWRadar(10e9, 2e6, 16e-6, 32e-6, count, fs)
    )
    taps = np.array([0.25, 0.5, 0.25])
    result = radar.acquire(
        Scene([]),
        frontend=FrontendPipeline().with_step(
            "receiver", ReceiverStage(ReceiverChain(tuple(taps)))
        ),
        noise=SNRNoise(snr_db=0, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=314,
        retain_frontend=True,
    )
    part = result.components["range_compressed" if mode == "pd" else "range_fft"]
    predicted = np.broadcast_to(part.expected_noise_power, part.noise.shape).mean(axis=0)
    measured = np.mean(abs(part.noise) ** 2, axis=0)
    receiver = convolution_matrix(taps, 64, mode="full")[:64]
    diagonal = np.sum(abs(receiver) ** 2, axis=1)
    if mode == "pd":
        template = result.frontend_captures["receiver"].transmission.reference(fs)
        mask = np.ones(64)
        mask[:2] = 0
        operator = convolution_matrix(template[::-1].conj(), 64, mode="full") @ np.diag(mask)
        incorrect = abs(operator) ** 2 @ diagonal
    else:
        # 有效区裁掉 FIR 启动的两个样本；只用方差会错误预测平坦的频率噪声底。
        incorrect = np.full_like(predicted, np.sum(diagonal[2:] * np.hanning(62) ** 2))
    valid = result.range_profiles.validity[0].all(axis=0) & (predicted > 1e-10)
    return (
        result.range_profiles.range_axis_m,
        measured,
        predicted,
        incorrect,
        {
            "mode": mode,
            "independent_pulses": count,
            "seed": 314,
            "max_relative_error_valid": float(np.max(abs(measured[valid] / predicted[valid] - 1))),
            "diagonal_only_max_relative_error_valid": float(
                np.max(abs(incorrect[valid] / predicted[valid] - 1))
            ),
        },
    )


def main():
    """输出科学图、报告和可直接载入本地工作台的仿真/续算配置。"""
    _setup_font()
    output = Path("artifacts/frontend-recording")
    root = output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    radar = PulsedLFMRadar(
        10e9,
        2e6,
        8e-6,
        100e-6,
        64,
        8e6,
        160,
        rx_array=UniformLinearArray(4, 299792458 / 10e9 / 2),
    )
    front = FrontendPipeline().with_step(
        "receiver", ReceiverStage(ReceiverChain(taps=(0.25, 0.5, 0.25)))
    )
    observed = radar.simulate(
        Scene([PointTarget(300, radial_velocity_mps=8, azimuth_deg=20)]),
        frontend=front,
        noise=SNRNoise(snr_db=5, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=2026,
        retain_frontend=True,
    )
    path = save_frontend_record(
        root / "receiver", observed.frontend_captures["receiver"], include_evaluation=True
    )
    capture = load_frontend_record(path, read_evaluation=True)
    rect = FrontendPipeline().resume(capture, process_doppler=True)
    hann = (
        FrontendPipeline()
        .with_step("range", MatchedFilterStage("hann"))
        .resume(capture, process_doppler=True)
    )
    difference = abs(rect.rdm.data - observed.rdm.data)
    assert difference.max() == 0
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    reference = max(float(np.max(abs(r.range_compressed) ** 2)) for r in (rect, hann))
    for label, result in (("原始脉压／文件续算", rect), ("同一 IQ 改用 Hann", hann)):
        power = np.mean(abs(result.range_compressed[0]) ** 2, axis=0)
        axes[0].plot(
            result.range_profiles.range_axis_m,
            10 * np.log10(np.maximum(power / reference, 1e-12)),
            label=label,
        )
    axes[0].set(
        xlim=(0, 1000),
        ylim=(-45, 3),
        xlabel="距离 / m",
        ylabel="观测功率 / dB（共同参考）",
        title="换脉压无需重建场景或重抽噪声",
    )
    axes[0].legend()
    axes[1].plot(np.max(difference, axis=(0, 1)), color="#238b8e")
    axes[1].set(
        xlabel="距离单元",
        ylabel="复数差绝对值",
        title="相同脉压：保存前后 RDM 逐样本一致",
        ylim=(-1e-12, 1e-12),
    )
    fig.suptitle(f"RadarForge {version('radarforge')} · PD 10 GHz / 2 MHz / 4×64×160 接收 IQ")
    fig.savefig(output / "resume-comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    model = FastTimeCovariance.white(1, 64).fir([0.25, 0.5, 0.25]).select(0, 64)
    im = axes[0].imshow(abs(model.matrix()[:24, :24]), origin="lower", cmap="magma")
    axes[0].set(xlabel="样本 j", ylabel="样本 i", title="FIR 后 C[i,j] 出现非对角项")
    fig.colorbar(im, ax=axes[0], label="|协方差| / 归一化功率")
    statistics = []
    for ax, mode in zip(axes[1:], ("pd", "fmcw"), strict=True):
        ranges, measured, predicted, incorrect, report = noise_experiment(mode)
        statistics.append(report)
        for values, label, style in (
            (measured, "4096 次实测平均", "."),
            (predicted, "完整快时间协方差", "-"),
            (incorrect, "错误：仅传播对角方差", "--"),
        ):
            ax.plot(ranges, 10 * np.log10(np.maximum(values, 1e-12)), style, label=label)
        ax.set(
            xlabel="距离坐标 / m",
            ylabel="期望／实测噪声功率 / dB",
            title=f"{mode.upper()} 距离处理后的噪声统计",
        )
        ax.legend(fontsize=9)
        if mode == "pd":
            ax.set(ylim=(-10, 15), xlim=(0, ranges[-1]))
    fig.suptitle("输入复噪声功率 1 · FIR=[0.25, 0.5, 0.25] · fs=4 MHz · seed=314")
    fig.savefig(output / "colored-noise.png", dpi=150)
    plt.close(fig)

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 64
    config["array"]["n_elements"] = 4
    config["targets"] = [{"range_m": 300, "radial_velocity_mps": 8, "azimuth_deg": 20}]
    config["source"]["record_frontend"] = {"receiver": str((root / "ui-receiver").resolve())}
    config["frontend"] = {"receiver": {"kind": "receiver", "taps": [0.25, 0.5, 0.25]}}
    (output / "simulation.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    config["source"] = {
        "kind": "frontend_recorded",
        "path": str((root / "ui-receiver").resolve()),
        "block_pulses": 7,
    }
    config["frontend"] = {"range": {"kind": "matched_filter", "window": "hann"}}
    (output / "resume-hann.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    report = {
        "version": version("radarforge"),
        "schema_version": 1,
        "parameters": {
            "fc_hz": 10e9,
            "fs_hz": 8e6,
            "bandwidth_hz": 2e6,
            "pri_s": 100e-6,
            "receiver_taps": [0.25, 0.5, 0.25],
            "seed": 2026,
        },
        "receiver_shape": list(capture.block.data.shape),
        "range_shape": list(rect.range_profiles.data.shape),
        "rdm_max_abs_difference": float(difference.max()),
        "capture": str(path.resolve()),
        "noise_statistics": statistics,
        "reading": [
            "非对角项表示样本相关，不是第二个目标。",
            "滤波后 FFT 噪声底随频率变化，不应强制拟合平坦底。",
            "功率图使用共同参考，既不是逐图峰值归一化，也不是目标 SNR。",
            "相同处理差值应为零；更换窗的差异来自处理，不来自重抽噪声。",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
