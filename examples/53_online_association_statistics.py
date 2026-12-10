"""噪声、量测乱序和漏检条件下的在线关联 Monte Carlo 验收。

真值只进入独立评分器。每次试验先生成同一组无身份检测，再分别送入全局最近邻
和有限 MHT，保证两个算法比较的是同一观测。报告区分身份切换、位置覆盖、歧义
帧和新航迹数量；这些指标不能互相替代。MHT 分支显式采用“两次命中确认、未确认
航迹漏检阈值 1（首次漏检即淘汰）、确认后漏检阈值 3、漏检代价 2、出生代价 10”的生命周期
配置，报告同时保存该配置，避免把调参结果误读为算法普遍保证。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radarforge import MultiHypothesisPlanarTracker, PlanarTracker
from radarforge.evaluation import binomial_summary, indexed_seed

DROP_RATES = (0.0, 0.2, 0.4)


def _truth_positions(frame):
    """返回二维匀速交叉真值，单位为米。"""
    return np.asarray(
        [[100.0 + 4.0 * frame, -24.0 + 4.0 * frame], [148.0 - 4.0 * frame, 24.0 - 4.0 * frame]],
        dtype=float,
    )


def _detection(point):
    """把二维坐标转换为跟踪器使用的极坐标检测。"""
    return SimpleNamespace(
        range_m=float(np.hypot(point[0], point[1])),
        azimuth_deg=float(np.degrees(np.arctan2(point[1], point[0]))),
    )


def _observations(seed, frames, drop_rate):
    """生成一个试验的带噪、随机乱序和随机漏检量测。"""
    rng = np.random.default_rng(seed)
    truth = [_truth_positions(frame) for frame in range(frames)]
    observed = []
    for positions in truth:
        points = [
            position + rng.normal(0.0, 0.8, 2)
            for position in positions
            if rng.random() >= drop_rate
        ]
        rng.shuffle(points)
        observed.append(np.asarray(points, dtype=float).reshape(-1, 2))
    return truth, observed


def _tracker_outputs(observed, tracker):
    """把同一观测序列送入一个跟踪器，返回逐帧 TrackEstimate。"""
    return [
        tracker.update([_detection(point) for point in points], float(frame))
        for frame, points in enumerate(observed)
    ]


def _score_outputs(truth, observed, outputs):
    """计算独立身份、覆盖和风险指标。"""
    first = next(
        (
            frame
            for frame, estimates in enumerate(outputs)
            if len(estimates) >= 2 and np.linalg.norm(truth[frame][0] - truth[frame][1]) > 10
        ),
        None,
    )
    labels = {}
    if first is not None:
        labels = {
            estimate.track_id: int(
                np.argmin(np.linalg.norm(truth[first] - estimate.position_m, axis=1))
            )
            for estimate in outputs[first]
        }
    previous = {}
    switches = 0
    hits = 0
    expected = 0
    ambiguous_frames = 0
    ids = set()
    for frame, (positions, estimates) in enumerate(zip(truth, outputs, strict=True)):
        ids.update(item.track_id for item in estimates)
        ambiguous_frames += int(any(item.association_status == "ambiguous" for item in estimates))
        if first is None or frame < first or np.linalg.norm(positions[0] - positions[1]) < 6:
            continue
        expected += len(positions)
        for truth_id, position in enumerate(positions):
            if not estimates:
                continue
            index = int(
                np.argmin(
                    [np.linalg.norm(np.asarray(item.position_m) - position) for item in estimates]
                )
            )
            estimate = estimates[index]
            if np.linalg.norm(np.asarray(estimate.position_m) - position) > 8:
                continue
            hits += 1
            if estimate.track_id not in labels:
                continue
            old = previous.get(estimate.track_id)
            switches += int(old is not None and old != truth_id)
            previous[estimate.track_id] = truth_id
    return {
        "identity_switch_trial": float(switches > 0),
        "identity_switches": float(switches),
        "coverage": float(hits / expected) if expected else 0.0,
        "ambiguous_frames": float(ambiguous_frames),
        "track_count": float(len(ids)),
    }


def _run_branch(trials, seed, frames, drop_rate, tracker_factory):
    """在同一独立试验分母上汇总一个算法分支。"""
    records = []
    for trial in range(trials):
        trial_seed = indexed_seed(
            seed,
            f"online-association-statistics-drop-{drop_rate:.3f}",
            trial,
            stream="measurements",
        )
        truth, observed = _observations(trial_seed, frames, drop_rate)
        metrics = _score_outputs(truth, observed, _tracker_outputs(observed, tracker_factory()))
        records.append({"trial": trial, "seed": trial_seed, "metrics": metrics})
    probability = binomial_summary(
        sum(record["metrics"]["identity_switch_trial"] == 1 for record in records), trials
    )
    return {
        "drop_rate": drop_rate,
        "probabilities": {"identity_switch_trial": probability},
        "mean_identity_switches": float(
            np.mean([record["metrics"]["identity_switches"] for record in records])
        ),
        "mean_coverage": float(np.mean([record["metrics"]["coverage"] for record in records])),
        "mean_ambiguous_frames": float(
            np.mean([record["metrics"]["ambiguous_frames"] for record in records])
        ),
        "mean_track_count": float(
            np.mean([record["metrics"]["track_count"] for record in records])
        ),
        "records": records,
    }


def run_experiment(
    output="artifacts/online-association-statistics", *, trials=128, frames=21, seed=20261027
):
    """运行漏检矩阵、保存 JSON 报告并生成四幅诊断图。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 8:
        raise ValueError("trials 必须是不小于 8 的整数")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 5:
        raise ValueError("frames 必须是不小于 5 的整数")
    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    branch_config = {
        "nearest_neighbor": {
            "measurement_std_m": 1.0,
            "acceleration_std_mps2": 0.2,
            "confirmation_hits": 1,
            "max_misses": 3,
            "association_ambiguity_margin": 0.5,
        },
        "finite_mht": {
            "measurement_std_m": 1.0,
            "acceleration_std_mps2": 0.2,
            "confirmation_hits": 2,
            "tentative_max_misses": 1,
            "max_misses": 3,
            "association_ambiguity_margin": 0.5,
            "max_hypotheses": 16,
            "miss_penalty": 2.0,
            "birth_penalty": 10.0,
        },
    }
    branches = {}
    for name, factory in (
        ("nearest_neighbor", lambda: PlanarTracker(**branch_config["nearest_neighbor"])),
        (
            "finite_mht",
            lambda: MultiHypothesisPlanarTracker(**branch_config["finite_mht"]),
        ),
    ):
        branches[name] = {
            str(drop_rate): _run_branch(trials, seed, frames, drop_rate, factory)
            for drop_rate in DROP_RATES
        }

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    x = np.arange(len(DROP_RATES))
    width = 0.36
    for offset, (name, label, color) in enumerate(
        (
            ("nearest_neighbor", "最近邻", "tab:orange"),
            ("finite_mht", "有限 MHT", "tab:blue"),
        )
    ):
        values = [branches[name][str(rate)] for rate in DROP_RATES]
        rates = [item["probabilities"]["identity_switch_trial"]["rate"] for item in values]
        lower = [
            rates[index] - values[index]["probabilities"]["identity_switch_trial"]["interval"][0]
            for index in range(len(values))
        ]
        upper = [
            values[index]["probabilities"]["identity_switch_trial"]["interval"][1] - rates[index]
            for index in range(len(values))
        ]
        axes[0, 0].bar(
            x + (offset - 0.5) * width,
            rates,
            width,
            yerr=[lower, upper],
            capsize=4,
            label=label,
            color=color,
        )
        axes[0, 1].plot(
            DROP_RATES,
            [item["mean_coverage"] for item in values],
            marker="o",
            label=label,
            color=color,
        )
        axes[1, 0].plot(
            DROP_RATES,
            [item["mean_ambiguous_frames"] for item in values],
            marker="o",
            label=label,
            color=color,
        )
        axes[1, 1].plot(
            DROP_RATES,
            [item["mean_track_count"] for item in values],
            marker="o",
            label=label,
            color=color,
        )
    axes[0, 0].set(
        xticks=x,
        xticklabels=[f"{rate:.0%}" for rate in DROP_RATES],
        ylim=(0, 1.05),
        xlabel="漏检率",
        ylabel="身份切换试验比例",
        title="身份保持（Wilson 95%）",
    )
    axes[0, 1].set(xlabel="漏检率", ylabel="位置覆盖率", title="航迹位置覆盖")
    axes[1, 0].set(xlabel="漏检率", ylabel="平均歧义帧数", title="风险暴露")
    axes[1, 1].set(xlabel="漏检率", ylabel="平均航迹 ID 数", title="航迹生命周期代价")
    for axis in axes.flat:
        axis.grid(alpha=0.25)
        if axis is not axes[0, 0]:
            axis.set_xticks(DROP_RATES, [f"{rate:.0%}" for rate in DROP_RATES])
        axis.legend(fontsize=8)
    axes[1, 1].text(
        0.02,
        0.04,
        f"输入：每次 {frames} 帧、最多 2 个目标\n"
        f"试验数：{trials}\n"
        "同一随机观测分别送入两种算法\n"
        "MHT：确认 2、未确认漏检阈值 1、漏检代价 2、出生代价 10\n"
        "真值只进入独立评分器",
        transform=axes[1, 1].transAxes,
        va="bottom",
        fontsize=9,
    )
    figure.suptitle("RadarForge：在线关联在漏检条件下的统计验收", fontsize=14)
    figure.savefig(output / "online-association-statistics.png", dpi=160)
    plt.close(figure)

    report = {
        "schema_version": 2,
        "seed": seed,
        "trials": trials,
        "frames": frames,
        "drop_rates": list(DROP_RATES),
        "branch_config": branch_config,
        "branches": {
            name: {
                rate: {key: value for key, value in row.items() if key != "records"}
                for rate, row in values.items()
            }
            for name, values in branches.items()
        },
        "records": {name: values for name, values in branches.items()},
        "interpretation": "身份切换、位置覆盖、歧义和航迹数量是不同验收指标",
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/online-association-statistics")
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--seed", type=int, default=20261027)
    arguments = parser.parse_args()
    print(Path(arguments.output).resolve())
    run_experiment(
        arguments.output, trials=arguments.trials, frames=arguments.frames, seed=arguments.seed
    )
