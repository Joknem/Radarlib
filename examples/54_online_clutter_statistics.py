"""在线 MHT 的虚警门控与未知目标数统计。

每一帧包含带质量分数的目标检测和没有真实目标对应的杂波量测。两条分支接收完全
相同的观测：传统分支把所有未匹配点当作新航迹，质量门控分支只允许
``background_ratio_db`` 达到门限的点出生。真值只进入独立评估器，不进入跟踪器。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radarforge import MultiHypothesisPlanarTracker
from radarforge.evaluation import indexed_seed


def _truth_positions(frame: int) -> np.ndarray:
    """返回动态目标位置；第二个目标只在中段出现，单位为米。"""
    points = [[100.0 + 1.5 * frame, -20.0 + 0.8 * frame]]
    if 8 <= frame < 18:
        points.append([165.0 - 1.2 * (frame - 8), 18.0 - 0.7 * (frame - 8)])
    return np.asarray(points, dtype=float)


def _detection(point: np.ndarray, ratio_db: float) -> SimpleNamespace:
    """把二维点转换成带 CFAR 背景比的检测对象。"""
    return SimpleNamespace(
        range_m=float(np.hypot(point[0], point[1])),
        azimuth_deg=float(np.degrees(np.arctan2(point[1], point[0]))),
        background_ratio_db=float(ratio_db),
    )


def _observations(seed: int, frames: int, clutter_mean: float, drop_rate: float):
    """生成带目标漏检和随机杂波的观测，以及仅供评估使用的真值。"""
    rng = np.random.default_rng(seed)
    truths = []
    observations = []
    for frame in range(frames):
        truth = _truth_positions(frame)
        truths.append(truth)
        detections = [
            _detection(point + rng.normal(0.0, 0.8, 2), 12.0)
            for point in truth
            if rng.random() >= drop_rate
        ]
        for _ in range(rng.poisson(clutter_mean)):
            range_m = rng.uniform(65.0, 260.0)
            angle = rng.uniform(-45.0, 45.0)
            point = range_m * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
            detections.append(_detection(point, 2.0))
        rng.shuffle(detections)
        observations.append(detections)
    return truths, observations


def _score_frame(truth: np.ndarray, estimates) -> tuple[float, float, float]:
    """返回覆盖率、错误航迹数和输出航迹数。"""
    positions = np.asarray([estimate.position_m for estimate in estimates], dtype=float).reshape(
        -1, 2
    )
    if not len(positions):
        return 0.0, 0.0, 0.0
    distances = np.linalg.norm(positions[:, None, :] - truth[None, :, :], axis=2)
    matched = np.any(distances <= 10.0, axis=0)
    false_tracks = float(np.count_nonzero(np.min(distances, axis=1) > 10.0))
    return float(np.mean(matched)), false_tracks, float(len(positions))


def _run_branch(truths, observations, tracker) -> dict:
    """运行一个跟踪器分支并保留逐帧诊断。"""
    coverage, false_tracks, track_count = [], [], []
    births, clutter, hypotheses = [], [], []
    for frame, (truth, detections) in enumerate(zip(truths, observations, strict=True)):
        estimates = tracker.update(detections, float(frame))
        metrics = _score_frame(truth, estimates)
        diagnostics = tracker.diagnostics()
        coverage.append(metrics[0])
        false_tracks.append(metrics[1])
        track_count.append(metrics[2])
        births.append(float(diagnostics["birth_count"]))
        clutter.append(float(diagnostics["clutter_count"]))
        hypotheses.append(float(diagnostics["hypothesis_count"]))
    return {
        "coverage": coverage,
        "false_tracks": false_tracks,
        "track_count": track_count,
        "birth_count": births,
        "clutter_count": clutter,
        "hypothesis_count": hypotheses,
    }


def run_experiment(
    output="artifacts/online-clutter-statistics",
    *,
    trials: int = 64,
    frames: int = 24,
    clutter_mean: float = 2.0,
    drop_rate: float = 0.15,
    seed: int = 20261027,
):
    """运行虚警/目标数变化实验，保存 JSON、配置和四联诊断图。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 8:
        raise ValueError("trials 必须是不小于 8 的整数")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 10:
        raise ValueError("frames 必须是不小于 10 的整数")
    if not np.isfinite(clutter_mean) or clutter_mean < 0:
        raise ValueError("clutter_mean 必须为非负有限数")
    if not np.isfinite(drop_rate) or not 0 <= drop_rate < 1:
        raise ValueError("drop_rate 必须在 [0,1) 内")
    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    configs = {
        "legacy_birth": {
            "measurement_std_m": 1.0,
            "acceleration_std_mps2": 0.2,
            "confirmation_hits": 2,
            "tentative_max_misses": 2,
            "max_misses": 3,
            "max_tracks": 6,
            "max_hypotheses": 8,
        },
        "quality_gated": {
            "measurement_std_m": 1.0,
            "acceleration_std_mps2": 0.2,
            "confirmation_hits": 2,
            "tentative_max_misses": 2,
            "max_misses": 3,
            "max_tracks": 6,
            "max_hypotheses": 8,
            "birth_penalty": 2.0,
            "clutter_penalty": 10.0,
            "birth_ratio_db": 6.0,
        },
    }
    frames_data = {name: [] for name in configs}
    for trial in range(trials):
        trial_seed = indexed_seed(seed, "online-clutter-statistics", trial, stream="measurements")
        truths, observations = _observations(trial_seed, frames, clutter_mean, drop_rate)
        for name, config in configs.items():
            frames_data[name].append(
                _run_branch(truths, observations, MultiHypothesisPlanarTracker(**config))
            )

    means = {
        name: {
            key: np.mean(np.asarray([row[key] for row in rows], dtype=float), axis=0).tolist()
            for key in rows[0]
        }
        for name, rows in frames_data.items()
    }
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    frame_axis = np.arange(frames)
    labels = (("legacy_birth", "全部新生", "tab:orange"), ("quality_gated", "质量门控", "tab:blue"))
    plots = (
        ("track_count", "输出航迹数", "输出航迹数量"),
        ("clutter_count", "每帧杂波量测数", "被显式归类为 clutter"),
        ("coverage", "目标覆盖率", "目标位置覆盖"),
        ("false_tracks", "错误航迹数", "距离真值超过 10 m 的输出"),
    )
    for axis, (key, ylabel, title) in zip(axes.flat, plots, strict=True):
        for name, label, color in labels:
            axis.plot(frame_axis, means[name][key], label=label, color=color)
        axis.set(xlabel="帧号", ylabel=ylabel, title=title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[1, 1].text(
        0.02,
        0.03,
        f"试验数：{trials}；每帧杂波均值：{clutter_mean:.1f}\n"
        f"目标漏检率：{drop_rate:.0%}\n质量门：background_ratio_db ≥ 6 dB",
        transform=axes[1, 1].transAxes,
        va="bottom",
        fontsize=9,
    )
    figure.suptitle("RadarForge：未知目标数与虚警量测的在线 MHT 验收", fontsize=14)
    figure.savefig(output / "online-clutter-statistics.png", dpi=160)
    plt.close(figure)

    report = {
        "schema_version": 1,
        "seed": seed,
        "trials": trials,
        "frames": frames,
        "clutter_mean": clutter_mean,
        "drop_rate": drop_rate,
        "configs": configs,
        "means": means,
        "interpretation": "真值只进入覆盖和错误航迹评估；质量门控使用检测自带 background_ratio_db",
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/online-clutter-statistics")
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--clutter-mean", type=float, default=2.0)
    parser.add_argument("--drop-rate", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261027)
    arguments = parser.parse_args()
    print(Path(arguments.output).resolve())
    run_experiment(
        arguments.output,
        trials=arguments.trials,
        frames=arguments.frames,
        clutter_mean=arguments.clutter_mean,
        drop_rate=arguments.drop_rate,
        seed=arguments.seed,
    )
