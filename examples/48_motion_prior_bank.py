"""双目标 PD 仿真：观测航迹先验注册表、保存/回放式复用和测角替换对照。

本例刻意分成两遍：第一遍只做正常检测和 `PlanarTracker`，第二遍仍读取
同一份复数距离像，只替换 `snapshots` 与 `angle` 步骤。这样可以验证多目标
运动对齐不会读取 Scene 真值，也不会为每个角度算法复制一套数据入口。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from radarforge import (
    MemorySource,
    MotionAlignedHistorySelector,
    MotionPriorBank,
    PlanarTracker,
    RadarRun,
    SpatialAngleEstimator,
    estimate_track_prior,
)
from radarforge.config import DEFAULT_CONFIG, build_run


def configuration():
    """返回可重复的双目标 PD 配置；目标参数只用于生成仿真观测。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"].update(
        mode="pd",
        fc_hz=1e9,
        bandwidth_hz=20e6,
        pulse_width_s=4e-6,
        pri_s=1e-3,
        n_pulses=256,
        fs_adc_hz=40e6,
        n_fast_samples=512,
    )
    config["array"].update(n_elements=8, spacing_m=299792458.0 / 1e9 / 2)
    config["geometry"] = {"model": "wideband"}
    config["targets"] = [
        {
            "trajectory": {
                "position_m": [600.0, 0.0, 0.0],
                "velocity_mps": [10.0, 200.0, 0.0],
            }
        },
        {
            "trajectory": {
                "position_m": [900.0, -120.0, 0.0],
                "velocity_mps": [-5.0, 80.0, 0.0],
            }
        },
    ]
    # 10 dB 只用于让教学图中的主目标和旁瓣候选容易区分；算法仍只看观测。
    config["noise"].update(snr_db=10)
    config["simulation"] = {"noise_seed": 20261027}
    config["processor"].update(max_detections=4, group_detections=True)
    config["plugins"] = {
        "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": 1},
        "association": {"kind": "angle_doppler_association"},
    }
    config["run"] = {"cpi_pulses": 32}
    return config


def _range_of(track):
    """返回二维航迹的水平距离；这是观测分组用的诊断量。"""
    return float(np.linalg.norm(np.asarray(track.position_m, dtype=float)))


def _cluster_confirmed_tracks(results, *, max_gap_m=80.0):
    """按观测距离把确认航迹分组，避免把旁瓣航迹混进不同目标先验。

    分组只用于离线实验中的先验建立，不改变运行时的检测和关联规则。相邻
    航迹距离小于 `max_gap_m` 时视为同一候选簇，并取样本最多的一条航迹。
    """
    groups = {}
    for result in results:
        for estimate in result.tracks:
            if estimate.status == "confirmed":
                groups.setdefault(estimate.track_id, []).append(estimate)
    candidates = [
        (track_id, history, float(np.median([_range_of(item) for item in history])))
        for track_id, history in groups.items()
        if len(history) >= 4
    ]
    candidates.sort(key=lambda item: item[2])
    clusters = []
    for item in candidates:
        if not clusters or item[2] - clusters[-1][-1][2] > max_gap_m:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    selected = {}
    for cluster in clusters:
        track_id, history, median_range = max(cluster, key=lambda item: len(item[1]))
        selected[track_id] = {
            "history": history,
            "median_range_m": median_range,
            "cluster_track_ids": [item[0] for item in cluster],
        }
    return selected


def _history_metadata(spectrum):
    """从角度谱中取出历史选择证据；没有空间结果时返回空字典。"""
    if spectrum is None:
        return {}
    return spectrum.spatial_metadata.get("snapshots", {}).get("selection", {}).get("history", {})


def _collect_branch(results, bank):
    """整理每个先验的检测距离、角度和被选次数。"""
    rows = {track_id: [] for track_id, _ in bank.estimates}
    selected_counts = {track_id: 0 for track_id, _ in bank.estimates}
    for result in results:
        time_s = float(np.mean(result.range_profiles.pulse_times_s))
        for spectrum, point in zip(result.angle_spectra, result.detections, strict=True):
            history = _history_metadata(spectrum)
            selected = history.get("selected_prior")
            if not selected:
                continue
            track_id = int(selected["track_id"])
            if track_id not in rows:
                continue
            selected_counts[track_id] += 1
            rows[track_id].append(
                {
                    "time_s": time_s,
                    "range_m": float(point.range_m),
                    "angle_deg": None if point.azimuth_deg is None else float(point.azimuth_deg),
                    "track_id": track_id,
                }
            )
    return rows, selected_counts


def run_experiment(output="artifacts/motion-prior-bank"):
    """运行双目标两遍实验，保存 JSON 摘要和中文说明图。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = configuration()
    assembled = build_run(config)
    block = assembled.source.radar.acquire(
        assembled.source.scene, **assembled.source.options
    ).range_profiles

    # 第一遍只使用实际观测：距离像 → 检测点 → 平面跟踪。
    tracker = PlanarTracker(
        measurement_std_m=8.0,
        acceleration_std_mps2=2.0,
        confirmation_hits=2,
        max_misses=3,
    )
    first_pass = list(
        RadarRun(
            MemorySource(block, block_pulses=17),
            assembled.processor,
            cpi_pulses=32,
            tracker=tracker,
        ).iter_results()
    )
    groups = _cluster_confirmed_tracks(first_pass)
    if len(groups) < 2:
        raise RuntimeError("第一遍确认航迹少于两个，无法构造多目标先验注册表")
    priors = {}
    for track_id, item in groups.items():
        priors[track_id] = estimate_track_prior(
            item["history"], min_samples=4, max_position_rmse_m=20.0
        )
    bank = MotionPriorBank(priors)

    range_indices = tuple(
        int(value)
        for value in np.flatnonzero((block.range_axis_m >= 450) & (block.range_axis_m <= 1100))
    )
    selector = MotionAlignedHistorySelector.from_bank(
        bank,
        range_indices=range_indices,
        history_cpis=4,
        min_cpis=2,
        max_age_s=0.3,
        range_gate_m=45.0,
        interpolation_half_width=12,
    )
    history_processor = assembled.processor.with_step("snapshots", selector)
    music_results = list(
        RadarRun(
            MemorySource(block, block_pulses=13), history_processor, cpi_pulses=32
        ).iter_results()
    )
    # 只替换测角步骤；输入块、CPI、历史快拍和检测全部相同。
    bartlett_processor = history_processor.with_step("angle", SpatialAngleEstimator("bartlett"))
    bartlett_results = list(
        RadarRun(
            MemorySource(block, block_pulses=19), bartlett_processor, cpi_pulses=32
        ).iter_results()
    )
    music_rows, music_counts = _collect_branch(music_results, bank)
    bartlett_rows, bartlett_counts = _collect_branch(bartlett_results, bank)

    # 用最后一个有完整历史的 CPI 画同一检测单元的 Bartlett/MUSIC 谱。
    representative = next(
        (
            (result, spectrum, point)
            for result in reversed(music_results)
            for spectrum, point in zip(result.angle_spectra, result.detections, strict=True)
            if _history_metadata(spectrum).get("selected_prior")
        ),
        None,
    )
    representative_b = next(
        (
            (result, spectrum, point)
            for result in reversed(bartlett_results)
            for spectrum, point in zip(result.angle_spectra, result.detections, strict=True)
            if _history_metadata(spectrum).get("selected_prior")
        ),
        None,
    )
    if representative is None or representative_b is None:
        raise RuntimeError("第二遍没有产生可审计的先验选择结果")
    _, music_spectrum, music_point = representative
    _, bartlett_spectrum, _ = representative_b

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for track_id, item in groups.items():
        history = item["history"]
        times = np.asarray([estimate.time_s for estimate in history])
        positions = np.asarray([estimate.position_m for estimate in history])
        prior = priors[track_id]
        fitted = prior.trajectory.position(times - prior.reference_time_s)
        axes[0, 0].plot(positions[:, 0], positions[:, 1], ".", label=f"观测航迹 {track_id}")
        axes[0, 0].plot(fitted[:, 0], fitted[:, 1], "-", label=f"匀速先验 {track_id}")
    axes[0, 0].set(xlabel="x / m", ylabel="y / m", title="第一遍确认航迹与拟合先验")
    axes[0, 0].axis("equal")
    axes[0, 0].legend(fontsize=8)

    for track_id, prior in priors.items():
        time_axis = np.asarray(
            [float(np.mean(result.range_profiles.pulse_times_s)) for result in music_results]
        )
        predicted = [
            np.linalg.norm(prior.trajectory.position(t - prior.reference_time_s)) for t in time_axis
        ]
        axes[0, 1].plot(time_axis, predicted, "--", label=f"先验 {track_id}")
        if music_rows[track_id]:
            observed = music_rows[track_id]
            axes[0, 1].plot(
                [item["time_s"] for item in observed],
                [item["range_m"] for item in observed],
                ".",
                label=f"选中检测 {track_id}",
            )
    axes[0, 1].set(xlabel="CPI 中点时间 / s", ylabel="距离 / m", title="距离门与唯一先验归属")
    axes[0, 1].legend(fontsize=8)

    scan = music_spectrum.scan_angles_deg
    music_db = 10 * np.log10(np.maximum(music_spectrum.power, np.finfo(float).tiny))
    bartlett_db = 10 * np.log10(np.maximum(bartlett_spectrum.power, np.finfo(float).tiny))
    axes[1, 0].plot(scan, music_db - np.max(music_db), label="MUSIC + 运动历史")
    axes[1, 0].plot(scan, bartlett_db - np.max(bartlett_db), label="Bartlett + 同一历史")
    axes[1, 0].axvline(music_point.azimuth_deg, color="k", linestyle="--", label="代表检测角")
    axes[1, 0].set(
        xlabel="方位角 / °",
        ylabel="归一化谱 / dB",
        title=f"同一检测单元的测角替换（range≈{music_point.range_m:.1f} m）",
        ylim=(-45, 3),
    )
    axes[1, 0].legend(fontsize=8)

    track_ids = list(priors)
    x = np.arange(len(track_ids))
    width = 0.36
    axes[1, 1].bar(x - width / 2, [music_counts[i] for i in track_ids], width, label="MUSIC")
    axes[1, 1].bar(x + width / 2, [bartlett_counts[i] for i in track_ids], width, label="Bartlett")
    axes[1, 1].set(
        xticks=x,
        xticklabels=[str(i) for i in track_ids],
        xlabel="观测航迹 ID",
        ylabel="被唯一先验选中的检测数",
        title="多目标先验选择证据",
    )
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("RadarForge：双目标观测先验注册表与可替换测角算法", fontsize=14)
    fig.savefig(output / "motion-prior-bank.png", dpi=160)
    plt.close(fig)

    summary = {
        "input_shape": list(block.data.shape),
        "range_axis_shape": list(block.range_axis_m.shape),
        "first_pass_cpis": len(first_pass),
        "second_pass_cpis": len(music_results),
        "spatial_snapshot_shape": _history_metadata(music_spectrum)
        .get("snapshots", {})
        .get("shape"),
        "prior_bank": bank.describe(),
        "track_clusters": {
            str(track_id): {
                "median_range_m": item["median_range_m"],
                "cluster_track_ids": item["cluster_track_ids"],
                "sample_count": len(item["history"]),
            }
            for track_id, item in groups.items()
        },
        "selection_counts": {
            "music": music_counts,
            "bartlett": bartlett_counts,
        },
        "representative_cell": {
            "range_m": float(music_point.range_m),
            "angle_deg": music_point.azimuth_deg,
            "selected_prior": _history_metadata(music_spectrum).get("selected_prior"),
            "music_spectrum_shape": list(music_spectrum.power.shape),
            "bartlett_spectrum_shape": list(bartlett_spectrum.power.shape),
        },
        "data_semantics": {
            "input": "(channel, pulse, range_bin) 复数距离像",
            "snapshots": "(channel, selected_pulse) 对齐后空间快拍",
            "spectrum": "(scan_angle,) 角度功率/伪谱",
            "selection_rule": "预测距离门内只能有一个先验；多候选显式报告 ambiguous",
        },
    }
    (output / "report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=lambda value: value.item())
    )
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/motion-prior-bank")
    args = parser.parse_args()
    print(Path(args.output).resolve())
    run_experiment(args.output)
