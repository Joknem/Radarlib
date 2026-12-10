"""从第一遍点迹回放拟合运动先验，再以同一实际 IQ 做第二遍历史测角。"""

import json
from pathlib import Path

import numpy as np

from radarforge import (
    MemorySource,
    MotionAlignedHistorySelector,
    PlanarTracker,
    RadarRun,
    estimate_track_prior,
)
from radarforge.config import DEFAULT_CONFIG, build_run


def configuration():
    """建立一个低参考 SNR、横向运动的单目标 PD 采集。"""
    config = {**DEFAULT_CONFIG}
    config["radar"] = {
        "mode": "pd",
        "fc_hz": 1e9,
        "bandwidth_hz": 20e6,
        "pulse_width_s": 4e-6,
        "pri_s": 1e-3,
        "n_pulses": 512,
        "fs_adc_hz": 40e6,
        "n_fast_samples": 512,
    }
    config["array"] = {"n_elements": 8, "spacing_m": 299792458 / 1e9 / 2}
    config["geometry"] = {"model": "wideband"}
    config["targets"] = [{"trajectory": {"position_m": [600, 0, 0], "velocity_mps": [10, 200, 0]}}]
    config["noise"] = {
        "model": "snr",
        "snr_db": -16,
        "reference": "fixed",
        "reference_power": 1,
        "power_unit": "normalized",
    }
    config["simulation"] = {"noise_seed": 2047}
    config["processor"] = {"max_detections": 4, "group_detections": True}
    config["plugins"] = {
        "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": 1},
        "association": {"kind": "angle_doppler_association"},
    }
    config["run"] = {"cpi_pulses": 64}
    return config


def _point(results, index):
    """取一个 CPI 门内功率最大的有角度点；失败保留为 None。"""
    points = [
        point
        for point in results[index].detections
        if point.azimuth_deg is not None and 250 <= point.range_m <= 950
    ]
    return max(points, key=lambda point: point.power) if points else None


def run_observed_prior(output="artifacts/observed-motion-prior"):
    """完成两遍离线流程并保存先验、结果摘要和三联图。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = configuration()
    base = build_run(config)
    block = base.source.radar.acquire(base.source.scene, **base.source.options).range_profiles

    # 第一遍只使用观测：RDM→检测→点迹→PlanarTracker，结果为
    # (channel,pulse,range_bin)，每个 TrackEstimate 是一个二维 x/y 位置。
    tracker = PlanarTracker(
        measurement_std_m=8.0,
        acceleration_std_mps2=2.0,
        confirmation_hits=2,
        max_misses=3,
    )
    observed = list(
        RadarRun(
            MemorySource(block, block_pulses=11),
            base.processor,
            cpi_pulses=64,
            tracker=tracker,
        ).iter_results()
    )
    by_track = {}
    for result in observed:
        for estimate in result.tracks:
            if estimate.status == "confirmed":
                by_track.setdefault(estimate.track_id, []).append(estimate)
    if not by_track:
        raise RuntimeError("第一遍没有确认航迹；不能用未经确认的点迹生成先验")
    track_id, history = max(by_track.items(), key=lambda item: len(item[1]))
    prior = estimate_track_prior(history, min_samples=4, max_position_rmse_m=30)

    # 第二遍仍读取完全相同的实际复数距离像；只有 snapshots 被替换。
    ranges = np.flatnonzero((block.range_axis_m >= 150) & (block.range_axis_m <= 1150))
    selector = MotionAlignedHistorySelector.from_estimate(
        prior,
        range_indices=tuple(int(value) for value in ranges),
        history_cpis=4,
        min_cpis=2,
        max_age_s=0.3,
        range_gate_m=50,
        interpolation_half_width=12,
        consistency={
            "max_shape_distance": 0.35,
            "max_phase_spread_rad": 0.8,
            "max_power_deviation_db": 8.0,
            "min_cpis": 2,
        },
    )
    estimated_processor = base.processor.with_step("snapshots", selector)
    estimated = list(
        RadarRun(
            MemorySource(block, block_pulses=13), estimated_processor, cpi_pulses=64
        ).iter_results()
    )
    times = np.asarray([float(np.mean(result.range_profiles.pulse_times_s)) for result in observed])
    truth = np.rad2deg(np.arctan2(200 * times, 600 + 10 * times))
    current_angles = [
        None if (point := _point(observed, i)) is None else point.azimuth_deg
        for i in range(len(observed))
    ]
    estimated_angles = [
        None if (point := _point(estimated, i)) is None else point.azimuth_deg
        for i in range(len(estimated))
    ]
    fit_times = np.asarray([item.time_s for item in history])
    fit_positions = np.asarray([(*item.position_m, 0) for item in history])
    fitted = prior.trajectory.position(fit_times - prior.reference_time_s)
    summary = {
        "track_id": track_id,
        "input_shape": list(block.data.shape),
        "first_pass_results": len(observed),
        "second_pass_results": len(estimated),
        "prior": prior.describe(),
        "current_angles_deg": current_angles,
        "estimated_history_angles_deg": estimated_angles,
        "truth_for_evaluation_only_deg": truth.tolist(),
        "history_metadata": [
            (
                result.angle_spectra[0].spatial_metadata["snapshots"]["selection"]["history"]
                if result.angle_spectra
                else None
            )
            for result in estimated
        ],
    }
    (output / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (output / "prior.json").write_text(json.dumps(prior.describe(), ensure_ascii=False, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    axes[0].plot(fit_positions[:, 0], fit_positions[:, 1], "o", label="第一遍确认航迹")
    axes[0].plot(fitted[:, 0], fitted[:, 1], "-", label="匀速拟合")
    axes[0].set(xlabel="x / m", ylabel="y / m", title="观测航迹与拟合先验")
    axes[0].axis("equal")
    axes[0].legend(fontsize=8)
    axes[1].plot(times, truth, "k--", label="独立真值（只评分）")
    axes[1].plot(times, current_angles, ".-", label="当前 CPI")
    axes[1].plot(times, estimated_angles, ".-", label="观测先验 + 历史")
    axes[1].set(xlabel="CPI 中点时间 / s", ylabel="方位角 / °", title="第二遍测角结果")
    axes[1].legend(fontsize=8)
    residual = np.sqrt(np.sum((fit_positions - fitted) ** 2, axis=1))
    axes[2].plot(fit_times, residual, "o-")
    axes[2].axhline(prior.position_rmse_m, color="tab:red", linestyle="--", label="RMSE")
    axes[2].set(xlabel="观测时间 / s", ylabel="位置残差 / m", title="先验拟合诊断")
    axes[2].legend(fontsize=8)
    fig.suptitle("观测驱动运动先验：第一遍点迹 → 匀速拟合 → 第二遍同源 IQ 回放")
    fig.savefig(output / "observed-motion-prior.png", dpi=160)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/observed-motion-prior")
    args = parser.parse_args()
    print(Path(args.output).resolve())
    run_observed_prior(args.output)
