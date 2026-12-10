"""完整 PD 前端的可替换距离处理：同一观测、不同增益/窗、相同保存回放接口。"""

import json
import uuid
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    FrontendPipeline,
    MatchedFilterStage,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RecordedSource,
    Scene,
    SNRNoise,
    UniformLinearArray,
    save_recording,
)
from radarforge.plotting import _setup_font


def main():
    """生成科学图、带版本参数报告和三份可在工作台导入的标准采集。"""
    _setup_font()
    output = Path("artifacts/frontend-pipeline")
    output.mkdir(parents=True, exist_ok=True)
    capture_root = output / uuid.uuid4().hex[:12]
    fc, fs, bandwidth, width = 10e9, 8e6, 2e6, 8e-6
    radar = PulsedLFMRadar(
        fc, bandwidth, width, 32e-6, 32, fs, 160, rx_array=UniformLinearArray(4, 299792458 / fc / 2)
    )
    scene = Scene([PointTarget(16 / fs * 299792458 / 2, azimuth_deg=20)])
    noise = SNRNoise(snr_db=5, reference="fixed", reference_power=1, power_unit="normalized")
    settings = [
        ("rect", "矩形窗，未归一化", MatchedFilterStage()),
        ("unit", "矩形窗，单位响应", MatchedFilterStage(normalization="unit_response")),
        ("hann", "Hann 窗，单位响应", MatchedFilterStage("hann", "unit_response")),
    ]
    results, reports = [], []
    processor = RadarProcessor.from_config({"group_detections": True, "max_detections": 4})
    for name, label, stage in settings:
        result = radar.acquire(
            scene,
            noise=noise,
            noise_seed=2718,
            retain_frontend=True,
            frontend=FrontendPipeline().with_step("range", stage),
        )
        path = capture_root / name
        save_recording(path, [result.range_profiles])
        direct = processor.process(result.range_profiles)
        source = RecordedSource(path)
        source.open()
        try:
            replay = processor.process(source.read())
        finally:
            source.close()
        difference = float(np.max(abs(direct.rdm.data - replay.rdm.data)))
        assert difference == 0
        p = result.components["range_compressed"]
        k = int(np.argmax(abs(p.signal[0, 0])))
        power = float(abs(p.signal[0, 0, k]) ** 2)
        variance = float(np.broadcast_to(p.expected_noise_power, p.signal.shape)[0, 0, k])
        reports.append(
            {
                "name": name,
                "label": label,
                "capture": str(path.resolve()),
                "normalization_divisor": result.range_profiles.calibration[
                    "range_normalization_divisor"
                ],
                "peak_expected_snr_db": 10 * np.log10(power / variance),
                "peak_signal_power": power,
                "peak_expected_noise_power": variance,
                "replay_rdm_max_abs_difference": difference,
                "angle_deg": direct.detections[0].azimuth_deg,
            }
        )
        results.append(result)
    assert all(np.array_equal(results[0].rx_baseband, r.rx_baseband) for r in results[1:])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    first = results[0]
    axes[0, 0].plot(
        first.input_fast_times_s * 1e6, first.rx_baseband[0, 0].real, label="实际观测 I"
    )
    axes[0, 0].plot(
        first.input_fast_times_s * 1e6,
        first.components["rx_baseband"].signal[0, 0].real,
        label="独立无噪声参考 I",
        alpha=0.8,
    )
    axes[0, 0].set(
        xlabel="相对发射起点 / μs", ylabel="归一化 IQ", title="三条分支的原始接收值完全相同"
    )
    axes[0, 0].legend()
    for (_, label, _), result in zip(settings, results, strict=True):
        signal = abs(result.components["range_compressed"].signal[0, 0]) ** 2
        axes[0, 1].plot(
            result.range_profiles.range_axis_m,
            10 * np.log10(np.maximum(signal / signal.max(), 1e-10)),
            label=label,
        )
        variance = result.components["range_compressed"].expected_noise_power
        axes[1, 0].semilogy(
            result.range_profiles.range_axis_m, np.maximum(variance, 1e-10), label=label
        )
    axes[0, 1].set(
        xlim=(0, 700),
        ylim=(-65, 2),
        xlabel="距离 / m",
        ylabel="无噪声参考相对峰值 / dB",
        title="归一化不改谱形；Hann 降旁瓣并展宽主瓣",
    )
    axes[0, 1].legend(fontsize=9)
    ranges = first.range_profiles.range_axis_m
    valid = first.range_profiles.validity[0, 0]
    axes[1, 0].fill_between(
        ranges, 1e-5, 100, where=~valid, color="gray", alpha=0.12, label="不参与检测的距离区"
    )
    axes[1, 0].set(
        xlabel="距离 / m",
        ylabel="解析期望噪声功率（归一化）",
        ylim=(1e-5, 100),
        title="脉压噪声方差随平方滤波权重变化",
    )
    axes[1, 0].legend(fontsize=9)
    axes[1, 1].bar(
        [r[0] for r in settings],
        [r["peak_expected_snr_db"] for r in reports],
        color=["#238b8e", "#238b8e", "#da9e44"],
    )
    for i, r in enumerate(reports):
        axes[1, 1].text(
            i, r["peak_expected_snr_db"] + 0.2, f"{r['peak_expected_snr_db']:.2f} dB", ha="center"
        )
    axes[1, 1].set(
        ylabel="峰值单元期望 SNR / dB",
        ylim=(0, 27),
        title="输入开启期 5 dB；同一矩形滤波器归一化前后 SNR 相同",
    )
    fig.suptitle(
        f"RadarForge {version('radarforge')} · PD 10 GHz / 2 MHz / 4 通道 / 32 脉冲 · seed=2718"
    )
    fig.savefig(output / "range-gain-noise.png", dpi=150)
    plt.close(fig)
    report = {
        "version": version("radarforge"),
        "frontend_version": 1,
        "parameters": {
            "fc_hz": fc,
            "fs_hz": fs,
            "bandwidth_hz": bandwidth,
            "pulse_width_s": width,
            "pri_s": 32e-6,
            "noise_seed": 2718,
            "snr_reference": "fixed normalized power=1, 5 dB",
        },
        "shapes": {
            name: list(value.data.shape) for name, value in first.frontend_checkpoints.items()
        },
        "branches": reports,
        "reading": {
            "iq": "换距离算法不应重抽噪声；不等时先查种子和传播设置。",
            "shape": "单位响应不改主瓣/旁瓣；变宽来自窗权重。",
            "variance": "除以 G 后方差除 G²；边缘覆盖不完整，不能用于检测。",
            "snr": "单目标峰值单元、通道 0、脉冲 0；不是整幅图平均 SNR。",
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
