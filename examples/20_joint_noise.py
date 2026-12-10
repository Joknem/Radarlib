"""完整 PD/FMCW 相关背景：联合方差、复协方差及独立 CFAR 标定对照。"""

import argparse
import json
import platform
import uuid
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    ContinuousReceiverStage,
    CorrelatedNoiseStage,
    FMCWRadar,
    FrontendPipeline,
    PulsedLFMRadar,
    ReceiverChain,
    Scene,
    SNRNoise,
    UniformLinearArray,
    WaveformStage,
    cfar_power_2d,
    load_frontend_record,
    save_frontend_record,
)
from radarforge.evaluation import binomial_summary, calibrate_threshold, indexed_seed
from radarforge.plotting import _setup_font


def configuration(mode):
    """16 脉冲、两接收通道；输入单通道总噪声功率为 1，无目标。"""
    array = UniformLinearArray(2, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 0.4e6, 2e-6, 8e-6, 16, 2e6, 16, rx_array=array)
        if mode == "pd"
        else FMCWRadar(10e9, 0.4e6, 6e-6, 8e-6, 16, 2e6, rx_array=array)
    )
    noise = SNRNoise(snr_db=0, reference="fixed", reference_power=1, power_unit="normalized")
    frontend = (
        FrontendPipeline()
        .with_step("waveform", WaveformStage(sample_full_period=True))
        .with_step(
            "noise",
            CorrelatedNoiseStage(
                slow_taps=(0.5, 1, 0.4j),
                channel_correlation=((1, 0.6j), (-0.6j, 1)),
                joint_statistics=True,
            ),
        )
        .with_step("receiver", ContinuousReceiverStage(ReceiverChain(taps=(0.25, 0.5, 0.25))))
    )
    return radar, noise, frontend


def verify(mode, root, trials, calibration_trials):
    """解析模型只预测统计量；检测标定、验证均从独立的真实接收观测计算。"""
    radar, noise, frontend = configuration(mode)
    reference = radar.simulate(
        Scene([]), frontend=frontend, noise=noise, noise_seed=2026, retain_frontend=True
    )
    part = reference.components["rdm"]
    prediction = part.expected_noise_power
    actual_front = frontend.with_step(
        "noise", replace(frontend.steps["noise"], joint_statistics=False)
    )
    valid = np.broadcast_to(reference.range_profiles.validity[0].all(axis=0), prediction.shape[1:])
    detector_options = dict(training_cells=(2, 1), guard_cells=(1, 0), validity=valid)
    nominal = cfar_power_2d(np.ones(prediction.shape[1:]), pfa=0.05, **detector_options)
    allowed = np.isfinite(nominal.threshold_power)
    # 事先按声明的模型选一个非平坦噪声底上的 CUT，所有试验沿用同一位置。
    di, ri = np.unravel_index(np.argmax(np.where(allowed, prediction[0], -1)), allowed.shape)
    assert allowed[di, ri]
    cut = (int(di), int(ri))
    indices = np.array([[0, di, ri], [1, di, ri], [0, di - 1, ri], [1, di, ri + 1]])
    covariance = part.joint_covariance.covariance_at(indices)
    label = "range_compressed" if mode == "pd" else "range_fft"
    diagonal_only = np.sum(
        reference.components[label].expected_noise_power[0, :, ri] * np.hanning(16) ** 2
    )
    measured_power = np.zeros(16)
    values, scores, seeds = [], {}, {}
    for stream, count in (("calibration", calibration_trials), ("validation", trials)):
        scores[stream], seeds[stream] = [], []
        for trial in range(count):
            seed = indexed_seed(2026, mode, trial, stream)
            seeds[stream].append(seed)
            result = radar.simulate(
                Scene([]),
                frontend=actual_front,
                noise=noise,
                noise_seed=seed,
                retain_components=False,
            )
            data = result.rdm.data
            detection = cfar_power_2d(abs(data[0]) ** 2, threshold_scale=1, **detector_options)
            scores[stream].append(
                float(abs(data[0, di, ri]) ** 2 / detection.background_power[cut])
            )
            if stream == "validation":
                measured_power += abs(data[0, :, ri]) ** 2 / count
                values.append(data[tuple(indices.T)])
        print(f"{mode}: {stream} {count} 次完整采集完成", flush=True)
    samples = np.asarray(values).T
    measured_covariance = samples @ samples.conj().T / trials
    scale = np.sqrt(np.outer(covariance.diagonal().real, covariance.diagonal().real))
    calibration = calibrate_threshold(scores["calibration"], pfa=0.05)
    nominal_scale = float(nominal.threshold_power[cut])
    rates = {
        name: binomial_summary(
            int(np.count_nonzero(np.asarray(scores["validation"]) > factor)), trials
        )
        for name, factor in (
            ("iid_nominal", nominal_scale),
            ("independently_calibrated", calibration["threshold_scale"]),
        )
    }
    # 相同绝对创新下比较传输块；这里比较距离像，并不把小块当作独立 CPI。
    errors = []
    for size in (1, 3, 16):
        blocks, variances = [], []
        with frontend.session(radar, Scene([]), noise=noise, noise_seed=2026) as session:
            for start in range(0, 16, size):
                current = session.acquire(pulse_start=start, pulse_count=min(size, 16 - start))
                blocks.append(current.range_profiles.data)
                variances.append(current.components[label].expected_noise_power)
        error = float(abs(np.concatenate(blocks, axis=1) - reference.range_profiles.data).max())
        variance_error = float(
            abs(
                np.concatenate(variances, axis=1) - reference.components[label].expected_noise_power
            ).max()
        )
        assert error == 0
        np.testing.assert_allclose(variance_error, 0, atol=1e-12)
        errors.append(
            dict(chunk_pulses=size, max_complex_error=error, max_variance_error=variance_error)
        )
    with frontend.session(radar, Scene([]), noise=noise, noise_seed=2026) as session:
        session.acquire(pulse_count=3)
        middle = session.acquire(pulse_start=3, pulse_count=3, retain_frontend=True)
    path = save_frontend_record(
        root / mode, middle.frontend_captures["mixing"], include_evaluation=True
    )
    resumed = FrontendPipeline().resume(load_frontend_record(path, read_evaluation=True))
    normal = FrontendPipeline().resume(load_frontend_record(path))
    for continued in (resumed, normal):
        np.testing.assert_array_equal(continued.range_profiles.data, middle.range_profiles.data)
    np.testing.assert_allclose(
        resumed.components[label].expected_noise_power,
        middle.components[label].expected_noise_power,
        atol=1e-12,
    )
    report = {
        "mode": mode,
        "frontend": reference.metadata["frontend"],
        "fc_hz": 10e9,
        "fs_hz": 2e6,
        "bandwidth_hz": 0.4e6,
        "pri_s": 8e-6,
        "waveform_duration_s": 2e-6 if mode == "pd" else 6e-6,
        "rx_shape": list(reference.rx_baseband.shape),
        "rdm_shape": list(part.received.shape),
        "trials": trials,
        "calibration_trials": calibration_trials,
        "seeds": seeds,
        "scope": "无目标、单通道固定 CUT、每次独立完整 CPI 为一次试验；输入噪声功率=1 normalized",
        "noise": {
            "model": "snr",
            "reference": "fixed",
            "reference_power": 1,
            "snr_db": 0,
            "power_unit": "normalized",
        },
        "cfar": {
            "method": "ca",
            "training_cells": [2, 1],
            "guard_cells": [1, 0],
            "channel": 0,
            "pfa_requested": 0.05,
            "cut_selection": "采集前按解析模型在有效检测区选最大噪声方差单元",
        },
        "trial_seed_algorithm": "radarforge-trial-seed-v1",
        "cut": list(cut),
        "covariance_indices": indices.tolist(),
        "range_m": float(reference.rdm.range_axis_m[ri]),
        "doppler_hz": reference.rdm.doppler_axis_hz.tolist(),
        "predicted_power": prediction[0, :, ri].tolist(),
        "measured_power": measured_power.tolist(),
        "diagonal_only_power": float(diagonal_only),
        "covariance_normalized_max_error": float(
            np.max(abs(measured_covariance - covariance) / scale)
        ),
        "covariance_predicted_real": covariance.real.tolist(),
        "covariance_predicted_imag": covariance.imag.tolist(),
        "covariance_measured_real": measured_covariance.real.tolist(),
        "covariance_measured_imag": measured_covariance.imag.tolist(),
        "cfar_nominal_scale": nominal_scale,
        "cfar_calibration": calibration,
        "cfar_scores": scores,
        "cfar_rates": rates,
        "chunk_errors": errors,
        "file_resume_equal": True,
        "without_evaluation_equal": True,
        "input_channel_correlation": [[[1, 0], [0, 0.6]], [[0, -0.6], [1, 0]]],
    }
    return report


def figures(reports, root):
    """统一参考尺度，标注噪声功率、协方差和固定 CUT 率，避免称为目标 SNR。"""
    _setup_font()
    stamp = f"RadarForge {version('radarforge')} | 独立验证 {reports[0]['trials']} CPI/体制"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, report in zip(axes, reports, strict=True):
        x = np.asarray(report["doppler_hz"]) / 1e3
        ax.plot(x, report["predicted_power"], label="联合模型解析功率", lw=2)
        ax.plot(x, report["measured_power"], "o", label="独立采集平均功率", ms=4)
        ax.axhline(report["diagonal_only_power"], color="gray", ls="--", label="忽略跨脉冲项")
        ax.set(
            title=f"{report['mode'].upper()} | 距离单元 {report['cut'][1]}",
            xlabel="Doppler 频率 / kHz",
            ylabel="输出噪声功率 / normalized",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
    fig.suptitle("跨脉冲相关性改变 Doppler 噪声底\n" + stamp)
    fig.savefig(root / "doppler-noise.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for row, report in zip(axes, reports, strict=True):
        covariance = np.array(report["covariance_predicted_real"]) + 1j * np.array(
            report["covariance_predicted_imag"]
        )
        measured = np.array(report["covariance_measured_real"]) + 1j * np.array(
            report["covariance_measured_imag"]
        )
        scale = np.sqrt(np.outer(covariance.diagonal().real, covariance.diagonal().real))
        for ax, values, title, cmap, lo, hi in zip(
            row,
            [abs(covariance) / scale, covariance.imag / scale, abs(measured - covariance) / scale],
            ["解析相关幅度", "解析相关虚部（保留相位符号）", "实测与解析归一化绝对误差"],
            ["viridis", "coolwarm", "magma"],
            [0, -1, 0],
            [1, 1, 0.1],
            strict=True,
        ):
            artist = ax.imshow(values, vmin=lo, vmax=hi, cmap=cmap)
            ax.set(
                title=f"{report['mode'].upper()} | {title}",
                xlabel="查询单元 j",
                ylabel="查询单元 i",
                xticks=range(4),
                yticks=range(4),
            )
            fig.colorbar(artist, ax=ax, shrink=0.8)
    fig.suptitle("C[i,j] = E[y[i] conj(y[j])]：通道与频率单元联合统计\n" + stamp)
    fig.savefig(root / "complex-covariance.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for index, report in enumerate(reports):
        for offset, summary in enumerate(report["cfar_rates"].values()):
            rate, (lo, hi) = summary["rate"], summary["interval"]
            ax.errorbar(
                index * 3 + offset, rate, yerr=[[rate - lo], [hi - rate]], fmt="o", capsize=5
            )
    ax.axhline(0.05, ls="--", color="gray", label="名义 Pfa = 0.05")
    ax.set(
        xticks=[0, 1, 3, 4],
        xticklabels=["PD 独立背景公式", "PD 独立标定", "FMCW 独立背景公式", "FMCW 独立标定"],
        ylabel="固定 CUT 超限率与 95% Wilson 区间",
        ylim=(0, 0.2),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    ax.set_title("相关背景下重新检查门限：标定与验证使用不同随机流\n" + stamp)
    fig.savefig(root / "cfar-background.png", dpi=160)
    plt.close(fig)


def main():
    """实验输出写入忽略目录；仅全部采集、恢复检查及图形完成后标记完成。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=2048)
    parser.add_argument("--calibration-trials", type=int, default=2048)
    args = parser.parse_args()
    if min(args.trials, args.calibration_trials) < 128:
        parser.error("统计对照至少需要 128 次独立采集；正式报告使用默认 2048 次")
    root = Path("artifacts/joint-noise") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    manifest = dict(
        complete=False,
        python=platform.python_version(),
        platform=platform.platform(),
        versions={name: version(name) for name in ("radarforge", "numpy", "scipy", "matplotlib")},
    )
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    reports = [verify(mode, root, args.trials, args.calibration_trials) for mode in ("pd", "fmcw")]
    figures(reports, root)
    (root / "report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2))
    manifest["complete"] = True
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(root.resolve(), flush=True)


if __name__ == "__main__":
    main()
