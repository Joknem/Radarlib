"""交叉目标关联的独立 Monte Carlo 验收。

本例把两条相向运动的二维量测送入 `PlanarTracker`，真实轨迹只在评估器中
使用。报告分别统计关联歧义覆盖率、航迹 ID 发生切换的试验比例以及量测覆盖率，
用来说明“能够发现风险”与“已经解决身份保持”是两个不同指标。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radarforge import PlanarTracker, resolve_track_sequence
from radarforge.evaluation import binomial_summary, indexed_seed, match_points


def _truth_positions(frame):
    """返回固定坐标系中的两条相向直线位置，单位为米。"""
    return np.asarray(
        [[100.0 + 4.0 * frame, -24.0 + 4.0 * frame], [148.0 - 4.0 * frame, 24.0 - 4.0 * frame]],
        dtype=float,
    )


def _measurement(position):
    """把二维位置转成跟踪器使用的斜距和方位量测。"""
    return SimpleNamespace(
        range_m=float(np.hypot(position[0], position[1])),
        azimuth_deg=float(np.degrees(np.arctan2(position[1], position[0]))),
    )


def _trial(seed, *, ambiguity_margin):
    """运行一次有噪交叉试验，返回只供统计汇总的标量指标。"""
    rng = np.random.default_rng(seed)
    tracker = PlanarTracker(
        measurement_std_m=1.0,
        acceleration_std_mps2=0.2,
        confirmation_hits=1,
        max_misses=2,
        association_ambiguity_margin=ambiguity_margin,
    )
    identity = {}
    switches = 0
    matched = 0
    ambiguous_frames = 0
    frames = 13
    observed_frames = []
    for frame in range(frames):
        truth = _truth_positions(frame)
        noisy = truth + rng.normal(0.0, 1.0, truth.shape)
        # 模拟检测列表顺序不稳定；跟踪器不能把列表位置当成目标身份。
        noisy = noisy[rng.permutation(len(noisy))]
        observed_frames.append(noisy)
        output = tracker.update([_measurement(point) for point in noisy], float(frame))
        ambiguous_frames += int(any(item.association_status == "ambiguous" for item in output))
        estimated = np.asarray([item.position_m for item in output], dtype=float).reshape(-1, 2)
        matched_result = match_points(truth, estimated, [8.0, 8.0])
        for pair in matched_result["matches"]:
            matched += 1
            track_id = output[pair["estimate"]].track_id
            truth_id = pair["truth"]
            if truth_id in identity and identity[truth_id] != track_id:
                switches += 1
            identity.setdefault(truth_id, track_id)
    offline = resolve_track_sequence(
        np.asarray(observed_frames),
        times_s=np.arange(frames, dtype=float),
        acceleration_scale_mps2=2.0,
    )
    first_truth = _truth_positions(0)
    logical_truth = {
        track: int(
            np.argmin(
                np.linalg.norm(
                    observed_frames[0][offline.assignments[0, track]] - first_truth, axis=1
                )
            )
        )
        for track in range(offline.positions.shape[1])
    }
    offline_switches = 0
    for frame in range(frames):
        truth = _truth_positions(frame)
        separation = float(np.linalg.norm(truth[0] - truth[1]))
        if separation <= 4.0:
            continue
        for track, truth_id in logical_truth.items():
            distances = np.linalg.norm(offline.positions[frame, track] - truth, axis=1)
            if int(np.argmin(distances)) != truth_id:
                offline_switches += 1
    return {
        "ambiguous_trial": float(ambiguous_frames > 0),
        "ambiguous_frames": float(ambiguous_frames),
        "identity_switch_trial": float(switches > 0),
        "identity_switches": float(switches),
        "measurement_coverage": float(matched / (frames * 2)),
        "offline_identity_switch_trial": float(offline_switches > 0),
        "offline_identity_switches": float(offline_switches),
        "offline_status": offline.status,
        "offline_score_margin": 0.0 if offline.score_margin is None else offline.score_margin,
    }


def _run_branch(*, trials, seed, ambiguity_margin):
    """按稳定的绝对试验索引生成一条关联策略的统计结果。"""
    records = []
    for trial in range(trials):
        trial_seed = indexed_seed(seed, "crossing-association", trial, stream="measurements")
        metrics = _trial(trial_seed, ambiguity_margin=ambiguity_margin)
        records.append({"trial": trial, "seed": trial_seed, "metrics": metrics})
    probability = {}
    for key in ("ambiguous_trial", "identity_switch_trial"):
        probability[key] = binomial_summary(
            sum(record["metrics"][key] == 1 for record in records), trials
        )
    probability["offline_identity_switch_trial"] = binomial_summary(
        sum(record["metrics"]["offline_identity_switch_trial"] == 1 for record in records),
        trials,
    )
    coverage = np.asarray([record["metrics"]["measurement_coverage"] for record in records])
    return {
        "ambiguity_margin": ambiguity_margin,
        "probabilities": probability,
        "mean_ambiguous_frames": float(
            np.mean([record["metrics"]["ambiguous_frames"] for record in records])
        ),
        "mean_identity_switches": float(
            np.mean([record["metrics"]["identity_switches"] for record in records])
        ),
        "mean_offline_identity_switches": float(
            np.mean([record["metrics"]["offline_identity_switches"] for record in records])
        ),
        "measurement_coverage": {
            "mean": float(np.mean(coverage)),
            "min": float(np.min(coverage)),
            "max": float(np.max(coverage)),
        },
        "records": records,
    }


def run_experiment(
    output="artifacts/crossing-association-statistics", *, trials=128, seed=20261027
):
    """运行统计矩阵、保存报告并生成四幅中文诊断图。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 8:
        raise ValueError("trials 必须是不小于 8 的整数")
    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    branches = {
        "report_only_margin_0.0": _run_branch(trials=trials, seed=seed, ambiguity_margin=0.0),
        "guarded_margin_0.5": _run_branch(trials=trials, seed=seed, ambiguity_margin=0.5),
    }

    labels = list(branches)
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for index, key in enumerate(("ambiguous_trial", "identity_switch_trial")):
        values = [branches[label]["probabilities"][key] for label in labels]
        rates = [item["rate"] for item in values]
        lower = [item["rate"] - item["interval"][0] for item in values]
        upper = [item["interval"][1] - item["rate"] for item in values]
        axis = axes[0, index]
        axis.bar(x, rates, yerr=[lower, upper], capsize=5)
        axis.set_xticks(x, ["门限 0.0", "门限 0.5"])
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("试验比例")
        axis.set_title("歧义覆盖率" if index == 0 else "在线/离线身份切换率")
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].text(
        0.02,
        0.95,
        "Wilson 95% 区间；每次试验含 13 帧、2 个目标",
        transform=axes[0, 0].transAxes,
        va="top",
        fontsize=9,
    )
    offline_values = [
        branches[labels[0]]["probabilities"]["offline_identity_switch_trial"],
        branches[labels[1]]["probabilities"]["offline_identity_switch_trial"],
    ]
    axes[0, 1].bar(
        [2],
        [offline_values[0]["rate"]],
        yerr=[
            [offline_values[0]["rate"] - offline_values[0]["interval"][0]],
            [offline_values[0]["interval"][1] - offline_values[0]["rate"]],
        ],
        capsize=5,
        color="tab:green",
        label="离线多假设解析",
    )
    axes[0, 1].set_xticks(x.tolist() + [2], ["在线门限 0.0", "在线门限 0.5", "离线解析"])
    axes[0, 1].legend(fontsize=8)

    for label, color in zip(labels, ("tab:blue", "tab:orange"), strict=True):
        values = [record["metrics"]["ambiguous_frames"] for record in branches[label]["records"]]
        switches = [record["metrics"]["identity_switches"] for record in branches[label]["records"]]
        axes[1, 0].scatter(values, switches, alpha=0.55, s=18, label=label, color=color)
    axes[1, 0].set(xlabel="每次试验的歧义帧数", ylabel="ID 切换次数", title="风险发现与身份保持")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.96,
        "输入量测：(13, 2, 2) / 试验\n"
        "每帧输出：最多 2 条 TrackEstimate\n"
        "真值只用于独立匹配和评分\n\n"
        "歧义率高表示保护门能发现风险；\n"
        "离线解析使用整段未来观测，不能直接用于在线。\n"
        "身份切换率仍高表示在线路径没有完成多假设关联。\n\n"
        f"试验数：{trials}\n随机流：radarforge-trial-seed-v1",
        transform=axes[1, 1].transAxes,
        va="top",
    )
    fig.suptitle("RadarForge：交叉目标关联统计验收", fontsize=14)
    fig.savefig(output / "crossing-association-statistics.png", dpi=160)
    plt.close(fig)

    report = {
        # 离线解析分支加入后，报告字段扩展为 schema 2；旧报告仍可作为历史证据阅读。
        "schema_version": 2,
        "seed": seed,
        "trials": trials,
        "measurement_shape_per_trial": [13, 2, 2],
        "branches": {
            label: {key: value for key, value in branch.items() if key != "records"}
            for label, branch in branches.items()
        },
        "records": {label: branch["records"] for label, branch in branches.items()},
        "interpretation": "关联歧义诊断不能替代多假设身份保持；真值只进入独立评估器",
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/crossing-association-statistics")
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261027)
    args = parser.parse_args()
    print(Path(args.output).resolve())
    run_experiment(args.output, trials=args.trials, seed=args.seed)
