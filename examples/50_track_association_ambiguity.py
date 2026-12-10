"""多目标交叉时的关联歧义诊断与检查点恢复示例。

本例只验证跟踪器这一层，不把几何点迹伪装成雷达真值输出：两条合成量测在
中间时刻相遇，`PlanarTracker` 仍完成 Kalman 更新，但当全局最近邻的代价
间隔不足时写出 `association_status="ambiguous"`。在线运动先验可以据此
暂停写入，避免把交叉附近的身份交换拟合成匀速轨迹。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radarforge import PlanarTracker


def _detection(x, y):
    """把二维位置转换成跟踪器接收的斜距/方位量测。"""
    return SimpleNamespace(
        range_m=float(np.hypot(x, y)),
        azimuth_deg=float(np.degrees(np.arctan2(y, x))),
    )


def _positions(index):
    """生成两条相向匀速直线；index=2 时两目标处在同一位置。"""
    return np.asarray(
        [[100.0 + 2.0 * index, -4.0 + 2.0 * index], [108.0 - 2.0 * index, 4.0 - 2.0 * index]],
        dtype=float,
    )


def run_experiment(output="artifacts/track-association-ambiguity"):
    """运行交叉量测、恢复对照并生成诊断图和 JSON 报告。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tracker = PlanarTracker(
        measurement_std_m=1.0,
        acceleration_std_mps2=0.1,
        confirmation_hits=1,
        max_misses=3,
        association_ambiguity_margin=0.5,
    )
    times = np.arange(9, dtype=float)
    observations = []
    track_rows = []
    checkpoint = None
    restored = None
    restored_equal = True
    for index, time_s in enumerate(times):
        positions = _positions(index)
        measurements = [_detection(*point) for point in positions]
        observations.append(positions)
        current = tracker.update(measurements, time_s)
        track_rows.append(current)
        if index == 2:
            checkpoint = json.loads(json.dumps(tracker.snapshot()))
            restored = PlanarTracker.restore(checkpoint)
        if restored is not None and index >= 3:
            replayed = restored.update(measurements, time_s)
            restored_equal &= replayed == current

    ambiguity_counts = [
        sum(item.association_status == "ambiguous" for item in row) for row in track_rows
    ]
    track_ids = sorted({item.track_id for row in track_rows for item in row})

    def margin_for(row, track_id):
        """取指定航迹本帧的代价间隔；未出现或唯一匹配时显示缺失。"""
        for item in row:
            if item.track_id == track_id:
                return np.nan if item.association_margin is None else item.association_margin
        return np.nan

    margins = {
        track_id: [margin_for(row, track_id) for row in track_rows] for track_id in track_ids
    }
    position_by_track = {
        track_id: [
            next(
                (item.position_m for item in row if item.track_id == track_id),
                (np.nan, np.nan),
            )
            for row in track_rows
        ]
        for track_id in track_ids
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    observations = np.asarray(observations)
    axes[0, 0].plot(observations[:, 0, 0], observations[:, 0, 1], "o--", label="量测 A")
    axes[0, 0].plot(observations[:, 1, 0], observations[:, 1, 1], "s--", label="量测 B")
    for track_id in sorted(position_by_track):
        positions = np.asarray(position_by_track[track_id])
        axes[0, 0].plot(positions[:, 0], positions[:, 1], "-", label=f"track {track_id}")
    for index, count in enumerate(ambiguity_counts):
        if count:
            axes[0, 0].scatter(
                observations[index, :, 0],
                observations[index, :, 1],
                facecolors="none",
                edgecolors="crimson",
                s=120,
                label="歧义时刻"
                if index == next(i for i, value in enumerate(ambiguity_counts) if value)
                else None,
            )
    axes[0, 0].set(xlabel="x / m", ylabel="y / m", title="交叉量测与航迹估计")
    axes[0, 0].axis("equal")
    axes[0, 0].legend(fontsize=8)

    for track_id, values in sorted(margins.items()):
        axes[0, 1].plot(times, values, "o-", label=f"track {track_id}")
    axes[0, 1].axhline(0.5, color="crimson", linestyle="--", label="歧义门限 0.5")
    axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 1].set(xlabel="时间 / s", ylabel="代价间隔 / χ²", title="关联代价间隔")
    axes[0, 1].set_xlim(times[0], times[-1])
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].bar(times, ambiguity_counts, color="crimson", label="ambiguous 航迹数")
    axes[1, 0].set(xlabel="时间 / s", ylabel="航迹数", title="歧义更新计数")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.96,
        "输入量测：(9, 2, 2)\n"
        "航迹输出：每帧最多 2 条 TrackEstimate\n"
        "association_margin = 次优代价 − 已选代价\n"
        "小于 0.5：标记 ambiguous，仍更新 Kalman\n"
        f"检查点恢复后输出一致：{restored_equal}\n\n"
        "在线先验应跳过 ambiguous 样本；\n"
        "不能把交叉处的任意 ID 顺序当作真值。",
        transform=axes[1, 1].transAxes,
        va="top",
    )
    fig.suptitle("RadarForge：多目标交叉的关联歧义保护", fontsize=14)
    fig.savefig(output / "track-association-ambiguity.png", dpi=160)
    plt.close(fig)

    report = {
        "measurement_shape": list(observations.shape),
        "track_count_by_frame": [len(row) for row in track_rows],
        "ambiguity_counts": ambiguity_counts,
        "association_ambiguity_margin": tracker.association_ambiguity_margin,
        "restored_equal": restored_equal,
        "checkpoint_frame": 2,
        "interpretation": "ambiguous 只阻止在线先验写入，不取消当前 Kalman 更新",
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/track-association-ambiguity")
    args = parser.parse_args()
    print(Path(args.output).resolve())
    run_experiment(args.output)
