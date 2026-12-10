"""在线有限多假设关联的交叉目标可视化验收。

图中同时画出普通全局最近邻和有限多假设路径。真值只用于独立评分；跟踪器
实际只接收每一帧无身份的二维检测，MHT 不读取未来帧。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radarforge import MultiHypothesisPlanarTracker, PlanarTracker


def _truth_positions(frame):
    """返回二维匀速交叉真值，单位为米。"""
    return np.asarray(
        [[100.0 + 4.0 * frame, -24.0 + 4.0 * frame], [148.0 - 4.0 * frame, 24.0 - 4.0 * frame]],
        dtype=float,
    )


def _detection(point):
    """把二维位置包装为跟踪器所需的斜距和方位。"""
    return SimpleNamespace(
        range_m=float(np.hypot(point[0], point[1])),
        azimuth_deg=float(np.degrees(np.arctan2(point[1], point[0]))),
    )


def _score_identity(outputs, truth_frames):
    """按第一帧最近真值建立标签，跳过几何完全重合帧统计在线切换。"""
    if not outputs or not outputs[0]:
        return 0
    first = truth_frames[0]
    labels = {
        item.track_id: int(np.argmin(np.linalg.norm(first - item.position_m, axis=1)))
        for item in outputs[0]
    }
    switches = 0
    previous = {}
    for truth, frame in zip(truth_frames, outputs, strict=True):
        if np.linalg.norm(truth[0] - truth[1]) <= 2.0:
            continue
        for item in frame:
            if item.track_id not in labels:
                continue
            current = int(np.argmin(np.linalg.norm(truth - item.position_m, axis=1)))
            old = previous.get(item.track_id)
            switches += int(old is not None and old != current)
            previous[item.track_id] = current
    return switches


def run_experiment(output="artifacts/online-mht-crossing", *, frames=15, seed=20261027):
    """运行一次在线对照，保存 JSON 报告和四联图。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 5:
        raise ValueError("frames 必须是不小于 5 的整数")
    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    truth_frames = [_truth_positions(frame) for frame in range(frames)]
    measurements = []
    nearest = PlanarTracker(
        measurement_std_m=1.0,
        acceleration_std_mps2=0.2,
        confirmation_hits=1,
        max_misses=2,
        association_ambiguity_margin=0.5,
    )
    mht = MultiHypothesisPlanarTracker(
        measurement_std_m=1.0,
        acceleration_std_mps2=0.2,
        confirmation_hits=1,
        max_misses=2,
        association_ambiguity_margin=0.5,
        max_hypotheses=16,
    )
    nearest_outputs = []
    mht_outputs = []
    margins = []
    ambiguous_counts = []
    hypothesis_counts = []
    for frame, truth in enumerate(truth_frames):
        noisy = truth + rng.normal(0.0, 0.8, truth.shape)
        noisy = noisy[rng.permutation(len(noisy))]
        measurements.append(noisy)
        detections = [_detection(point) for point in noisy]
        nearest_outputs.append(nearest.update(detections, float(frame)))
        mht_output = mht.update(detections, float(frame))
        mht_outputs.append(mht_output)
        margins.append(
            np.nan
            if not mht_output or mht_output[0].association_margin is None
            else float(mht_output[0].association_margin)
        )
        ambiguous_counts.append(sum(item.association_status == "ambiguous" for item in mht_output))
        hypothesis_counts.append(len(mht._hypotheses))

    nearest_switches = _score_identity(nearest_outputs, truth_frames)
    mht_switches = _score_identity(mht_outputs, truth_frames)
    report = {
        "schema_version": 1,
        "seed": seed,
        "frames": frames,
        "measurement_shape": [frames, 2, 2],
        "nearest_track_shape": [len(nearest_outputs), 2],
        "mht_track_shape": [len(mht_outputs), 2],
        "nearest_identity_switches": nearest_switches,
        "mht_identity_switches": mht_switches,
        "mht_ambiguous_frames": int(sum(value > 0 for value in ambiguous_counts)),
        "mht_max_hypotheses": int(max(hypothesis_counts)),
        "interpretation": "在线节点只使用当前及过去 CPI；真值只用于独立评分",
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    first_axis = axes[0, 0]
    truth = np.asarray(truth_frames)
    first_axis.plot(truth[:, 0, 0], truth[:, 0, 1], "k--", label="真值 0")
    first_axis.plot(truth[:, 1, 0], truth[:, 1, 1], "k-.", label="真值 1")
    for outputs, label, color in (
        (nearest_outputs, "最近邻", "tab:orange"),
        (mht_outputs, "有限 MHT", "tab:blue"),
    ):
        for track_id in sorted({item.track_id for frame in outputs for item in frame}):
            points = [
                item.position_m for frame in outputs for item in frame if item.track_id == track_id
            ]
            if points:
                points = np.asarray(points)
                first_axis.plot(points[:, 0], points[:, 1], color=color, alpha=0.7, label=label)
                label = "_nolegend_"
    first_axis.set(xlabel="x / m", ylabel="y / m", title="在线轨迹与身份路径")
    first_axis.axis("equal")
    first_axis.grid(alpha=0.25)
    first_axis.legend(fontsize=8)

    axes[0, 1].plot(margins, marker="o", label="MHT 最优/次优代价间隔")
    axes[0, 1].axhline(0.5, color="tab:red", linestyle="--", label="歧义门 0.5")
    axes[0, 1].set(xlabel="帧", ylabel="代价间隔", title="因果路径置信度")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].step(range(frames), ambiguous_counts, where="mid", label="ambiguous 航迹数")
    axes[1, 0].step(range(frames), hypothesis_counts, where="mid", label="保留路径数")
    axes[1, 0].set(xlabel="帧", ylabel="数量", title="有限预算与歧义标记")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.96,
        f"观测形状：{tuple(report['measurement_shape'])}\n"
        f"TrackEstimate：{tuple(report['mht_track_shape'])}\n"
        f"最近邻 ID 切换：{nearest_switches}\n"
        f"有限 MHT ID 切换：{mht_switches}\n"
        f"MHT 歧义帧：{report['mht_ambiguous_frames']}\n"
        f"最大保留路径：{report['mht_max_hypotheses']}\n\n"
        "路径只看当前及过去观测；\n"
        "交叉重合处的 ambiguous 必须保留。",
        transform=axes[1, 1].transAxes,
        va="top",
    )
    figure.suptitle("RadarForge：在线有限多假设关联", fontsize=14)
    figure.savefig(output / "online-mht-crossing.png", dpi=160)
    plt.close(figure)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/online-mht-crossing")
    parser.add_argument("--frames", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261027)
    arguments = parser.parse_args()
    print(Path(arguments.output).resolve())
    run_experiment(arguments.output, frames=arguments.frames, seed=arguments.seed)
