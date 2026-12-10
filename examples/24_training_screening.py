"""观测训练区污染的成对实验：完整前端、三种策略、保留不可用与错误计数。"""

import argparse
import copy
import json
import platform
import runpy
import uuid
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    NoiseReferenceUnavailable,
    SampleCovariance,
    estimate_source_count,
    save_recording,
)
from radarforge.config import build_run
from radarforge.evaluation import binomial_summary, indexed_seed
from radarforge.plotting import _setup_font

CASES = {
    "pd-clean": "pd-two",
    "fmcw-clean": "fmcw-two",
    "pd-local-contamination": "pd-contaminated",
    "fmcw-local-contamination": "fmcw-two",
    "pd-broad-contamination": "pd-two",
    "pd-short-training": "pd-short-training",
    "pd-low-snr": "pd-low-snr",
    "pd-slow-noise": "pd-slow-noise",
}
POLICIES = ("unchecked", "reject", "trim")


def configuration(case):
    """复用上一轮已固定的物理参数，增加局部和多距离干扰散射点。"""
    factory = runpy.run_path(str(Path(__file__).with_name("23_spatial_noise_reference.py")))[
        "configuration"
    ]
    cfg = factory(CASES[case])
    ranges = {
        "fmcw-local-contamination": [450],
        "pd-broad-contamination": [525, 675, 825],
    }.get(case, [])
    for r in ranges:
        cfg["targets"].append(
            dict(
                range_m=r,
                azimuth_deg=-20,
                radial_velocity_mps=20,
                complex_scattering={"real": 20, "imag": 0},
            )
        )
    return cfg


def experiment(case, root, trials):
    """同一实际观测上比较策略；固定距离格的评分不以检测成功为前提。"""
    root.mkdir()
    cfg = configuration(case)
    expected = 0 if case == "pd-slow-noise" else 2
    histories = {p: Counter() for p in POLICIES}
    outcomes = {p: Counter() for p in POLICIES}
    records, first_configs = [], {}
    for trial in range(trials):
        cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, trial, "training-screen-v1")
        source = build_run(cfg).source
        block = source.radar.acquire(source.scene, **source.options).range_profiles
        ri = int(np.argmin(abs(block.range_axis_m - 1200)))
        record = dict(trial=trial, seed=cfg["simulation"]["noise_seed"], policies={})
        baseline = None
        if trial == 0:
            saved = save_recording(root / "observations", [block], block_pulses=7)
        for policy in POLICIES:
            branch = copy.deepcopy(cfg)
            if policy != "unchecked":
                branch["plugins"]["noise_reference"]["screening"] = {"policy": policy}
            proc = build_run(branch).processor
            snap = proc.execution_steps()["snapshots"].process(
                block, None, {"range_bin": ri, "doppler_bin": 0}
            )
            cov = SampleCovariance().process(snap, None, {})
            try:
                reference = proc.steps["noise_reference"].process(
                    cov, None, {"block": block, "snapshots": snap, "range_bin": ri}
                )
                estimate = estimate_source_count(reference).describe()
                count = estimate["n_sources"]
                info = dict(status="estimated", estimate=estimate, reference=reference.describe())
            except NoiseReferenceUnavailable as error:
                count = None
                info = dict(status=error.status, message=str(error), diagnostics=error.metadata)
            histories[policy][str(count)] += 1
            outcome = (
                "unavailable" if count is None else "correct" if count == expected else "wrong"
            )
            outcomes[policy][outcome] += 1
            result = proc.process(block)
            if baseline is None:
                baseline = result
            else:
                np.testing.assert_array_equal(result.rdm.data, baseline.rdm.data)
                np.testing.assert_array_equal(
                    result.cfar.threshold_power, baseline.cfar.threshold_power
                )
                np.testing.assert_array_equal(result.cfar.detections, baseline.cfar.detections)
            info["detection_count"] = len(result.detections)
            info["assigned_angle_count"] = sum(p.azimuth_deg is not None for p in result.detections)
            info["spatial_unavailable_count"] = sum(
                a.method == "spatial_unavailable" for a in result.angle_spectra
            )
            record["policies"][policy] = info
            if trial == 0:
                first_configs[policy] = copy.deepcopy(branch)
                branch["source"] = {
                    "kind": "recorded",
                    "path": str(saved.resolve()),
                    "block_pulses": 11,
                }
                (root / f"replay-{policy}.json").write_text(
                    json.dumps(branch, ensure_ascii=False, indent=2)
                )
                repeated = next(build_run(branch, output=root / policy).iter_results())
                assert repeated.detections == result.detections
                np.testing.assert_array_equal(repeated.rdm.data, result.rdm.data)
        records.append(record)
    report = dict(
        case=case,
        trials=trials,
        physical_targets_at_evaluation_range=expected,
        shape=list(block.data.shape),
        configurations=first_configs,
        counts={k: dict(v) for k, v in histories.items()},
        outcomes={k: dict(v) for k, v in outcomes.items()},
        outcome_intervals={
            policy: {
                outcome: binomial_summary(outcomes[policy][outcome], trials)
                for outcome in ("correct", "wrong", "unavailable")
            }
            for policy in POLICIES
        },
        records=records,
        first_replay_equal=True,
    )
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"case": case, "outcomes": report["outcomes"]}), flush=True)
    return report


def figures(reports, root):
    """分别显示计数正确、错误和不可用；不把拒绝估计当作任务成功。"""
    _setup_font()
    stamp = f"RadarForge {version('radarforge')} · 10 GHz / 2 MHz / 8 通道 / 64 脉冲"
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
    labels = [
        "PD 干净",
        "FMCW 干净",
        "PD 局部污染",
        "FMCW 局部污染",
        "PD 多处污染",
        "少量训练",
        "低 SNR",
        "慢时间相关纯噪声",
    ]
    for ax, policy in zip(axes, POLICIES, strict=True):
        bottom = np.zeros(len(CASES))
        for outcome, color, label in [
            ("correct", "#238b45", "计数正确"),
            ("wrong", "#d94801", "计数错误"),
            ("unavailable", "#bdbdbd", "不可估计"),
        ]:
            rates = [
                reports[c]["outcomes"][policy].get(outcome, 0) / reports[c]["trials"] for c in CASES
            ]
            ax.barh(np.arange(len(CASES)), rates, left=bottom, color=color, label=label)
            bottom += rates
        ax.set(
            yticks=np.arange(len(CASES)),
            yticklabels=labels,
            xlim=(0, 1),
            xlabel="独立 CPI 比例（全部试验为分母）",
            title=policy,
        )
        ax.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.suptitle(stamp + f"\n每组 {reports['pd-clean']['trials']} 次；拒绝估计与正确计数分开报告")
    fig.savefig(root / "training-screen-outcomes.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for col, case in enumerate(("pd-local-contamination", "pd-broad-contamination")):
        item = reports[case]["records"][0]["policies"]["trim"]
        meta = item.get("diagnostics") or item["reference"]["noise_reference"]["metadata"]
        screen = meta["screening"]
        indices = screen["candidate_indices"]
        for row, key, threshold, unit in [
            (0, "power_deviation_db", "max_power_deviation_db", "相对中位功率 / dB"),
            (1, "shape_distance", "max_shape_distance", "单位迹矩阵距离 / 无量纲"),
        ]:
            values = [np.nan if x is None else x for x in screen[key]]
            colors = ["#d94801" if i in screen["rejected_indices"] else "#238b45" for i in indices]
            axes[row, col].scatter(indices, values, c=colors)
            axes[row, col].axhline(screen[threshold], color="black", ls="--", lw=1)
            if row == 0:
                axes[row, col].axhline(-screen[threshold], color="black", ls="--", lw=1)
            axes[row, col].set(
                xlabel="训练距离格索引",
                ylabel=unit,
                title=("PD 局部污染" if col == 0 else "PD 多处污染") + f"\n{screen['status']}",
                xticks=indices,
                xlim=(min(indices) - 2, max(indices) + 2),
            )
    fig.suptitle(stamp + "\n首个 CPI：绿色保留候选、橙色剔除候选；缺点表示功率筛选后未再检查形状")
    fig.savefig(root / "training-cell-diagnostics.png", dpi=140)
    plt.close(fig)


def main():
    """保存完整参数、同观测分支与逐试验结果，结束时才写完成标记。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    root = Path("artifacts/training-screen") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    manifest = dict(
        complete=False,
        python=platform.python_version(),
        version=version("radarforge"),
        numpy=np.__version__,
        scipy=version("scipy"),
        cases=list(CASES),
        trials=args.trials,
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    reports = {c: experiment(c, root / c, args.trials) for c in CASES}
    figures(reports, root)
    manifest["complete"] = True
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(root.resolve(), flush=True)


if __name__ == "__main__":
    main()
