"""完整 PD/FMCW 的未知源数实验：同观测 MDL/AIC、相干/相关失败与标准回放。"""

import argparse
import copy
import json
import platform
import uuid
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import SampleCovariance, SnapshotSelector, estimate_source_count, save_recording
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.evaluation import binomial_summary, indexed_seed
from radarforge.plotting import _setup_font

CASES = {
    "pd-zero": (0, False),
    "pd-one": (1, False),
    "pd-two": (2, False),
    "fmcw-two": (2, False),
    "pd-coherent": (2, False),
    "pd-smoothed": (2, True),
    "pd-low-snr": (2, False),
    "pd-colored-noise": (0, False),
}


def configuration(case):
    """所有分支使用固定 1200 m 评估格；真实目标数仅用于生成和最终评分。"""
    count, smooth = CASES[case]
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["radar"]["n_pulses"] = 64
    if case.startswith("fmcw"):
        cfg["radar"] = dict(
            mode="fmcw",
            fc_hz=10e9,
            bandwidth_hz=2e6,
            fs_adc_hz=8e6,
            chirp_duration_s=20e-6,
            chirp_period_s=100e-6,
            n_chirps=64,
        )
    cfg["run"] = {"cpi_pulses": 64}
    same = case in {"pd-coherent", "pd-smoothed"}
    speeds = np.array([4, 4 if same else -6]) * 299792458 / 10e9 / (2 * 64 * 100e-6)
    cfg["targets"] = [
        dict(range_m=1200, azimuth_deg=a, radial_velocity_mps=float(v))
        for a, v in zip([-20, 30][:count], speeds[:count], strict=True)
    ]
    cfg["noise"]["snr_db"] = -35 if case == "pd-low-snr" else 10
    cfg["processor"]["max_detections"] = 8
    cfg["plugins"] = {
        "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
        "covariance": {"kind": "covariance", **({"smoothing_elements": 6} if smooth else {})},
        "source_count": {"kind": "source_count", "method": "mdl"},
        "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": "auto"},
        "association": {"kind": "angle_doppler_association"},
    }
    if case == "pd-colored-noise":
        correlation = 0.1 * np.eye(8) + 0.9 * np.ones((8, 8))
        cfg["frontend"] = {
            "noise": {"kind": "correlated_noise", "channel_correlation": correlation.tolist()}
        }
    return cfg


def experiment(case, root, trials):
    """先完整生成接收观测，再独立评估同一固定距离格；检测失败不删试验。"""
    root.mkdir()
    cfg = configuration(case)
    records, histograms = [], {method: Counter() for method in ("mdl", "aic")}
    first = None
    for trial in range(trials):
        cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, trial, "source-count")
        run = build_run(cfg)
        block = run.source.radar.acquire(run.source.scene, **run.source.options).range_profiles
        result = run.processor.process(block)
        ri = int(np.argmin(abs(block.range_axis_m - 1200)))
        snapshots = SnapshotSelector("range_pulses").process(
            block, None, {"range_bin": ri, "doppler_bin": 0}
        )
        cov = SampleCovariance(smoothing_elements=6 if CASES[case][1] else None).process(
            snapshots, None, {}
        )
        estimates = {
            method: estimate_source_count(cov, method=method).describe() for method in histograms
        }
        for method, estimate in estimates.items():
            histograms[method][str(estimate["n_sources"])] += 1
        matches = []
        for target in cfg["targets"]:
            points = [
                p
                for p in result.detections
                if abs(p.range_m - 1200) < 25
                and abs(p.velocity_mps - target["radial_velocity_mps"]) < 2
            ]
            best = max(points, key=lambda p: p.power) if points else None
            matches.append(
                best is not None
                and best.azimuth_deg is not None
                and abs(best.azimuth_deg - target["azimuth_deg"]) < 2
            )
        records.append(
            dict(
                trial=trial,
                seed=cfg["simulation"]["noise_seed"],
                estimates=estimates,
                all_angles_associated=bool(matches and all(matches)),
            )
        )
        if first is None:
            first = copy.deepcopy(cfg)
            path = save_recording(root / "observations", [block], block_pulses=7)
            replay = copy.deepcopy(cfg)
            replay["source"] = {"kind": "recorded", "path": str(path.resolve()), "block_pulses": 11}
            (root / "replay.json").write_text(json.dumps(replay, ensure_ascii=False, indent=2))
            repeated = next(build_run(replay, output=root / "mdl").iter_results())
            np.testing.assert_array_equal(repeated.rdm.data, result.rdm.data)
            assert repeated.detections == result.detections
            replay["plugins"]["source_count"]["method"] = "aic"
            aic = next(build_run(replay, output=root / "aic").iter_results())
            np.testing.assert_array_equal(aic.rdm.data, result.rdm.data)
            np.testing.assert_array_equal(aic.cfar.threshold_power, result.cfar.threshold_power)
    report = dict(
        case=case,
        physical_targets=CASES[case][0],
        configuration=first,
        shape=list(block.data.shape),
        selected_range_m=float(block.range_axis_m[ri]),
        trials=records,
        histograms={k: dict(v) for k, v in histograms.items()},
        correct_physical_count={
            method: binomial_summary(histograms[method][str(CASES[case][0])], trials)
            for method in histograms
        },
        associated=binomial_summary(sum(r["all_angles_associated"] for r in records), trials)
        if CASES[case][0]
        else None,
        replay_equal=True,
        algorithm_rdm_difference=0,
    )
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        json.dumps({"case": case, "counts": report["histograms"]}, ensure_ascii=False), flush=True
    )
    return report


def figures(reports, root):
    """显示特征值、准则和失败分布；计数率不冒充测角准确率或关联概率。"""
    _setup_font()
    stamp = f"RadarForge {version('radarforge')} · 10 GHz / 2 MHz / 8 通道 / 64 脉冲"
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for col, case in enumerate(("pd-two", "pd-coherent", "pd-smoothed")):
        record = reports[case]["trials"][0]["estimates"]
        eig = np.array(record["mdl"]["eigenvalues"])
        axes[0, col].plot(np.arange(1, len(eig) + 1), 10 * np.log10(eig / eig[0]), "o-")
        axes[0, col].set(title=case, xlabel="降序特征值编号", ylabel="相对首特征值 / dB")
        for method in ("mdl", "aic"):
            entry = record[method]
            scores = np.array(entry["scores"])
            axes[1, col].plot(
                entry["orders"],
                scores - min(scores),
                "o-",
                label=f"{method.upper()} → {entry['n_sources']}",
            )
        axes[1, col].set(xlabel="候选信号维数 k", ylabel="准则值减去本准则最小值")
        axes[1, col].legend()
    fig.suptitle(stamp + "\n相干双目标可能只有一维；平滑恢复秩，同时缩小孔径")
    fig.savefig(root / "eigenvalues-criteria.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), layout="constrained", sharex=True)
    names = list(reports)
    for ax, method in zip(axes, ("mdl", "aic"), strict=True):
        bottom = np.zeros(len(names))
        for order in [str(i) for i in range(8)] + ["None"]:
            fraction = np.array(
                [
                    reports[c]["histograms"][method].get(order, 0) / len(reports[c]["trials"])
                    for c in names
                ]
            )
            if np.any(fraction):
                ax.bar(names, fraction, bottom=bottom, label=f"估计 {order}")
                bottom += fraction
        ax.set(ylabel=f"{method.upper()} 独立 CPI 比例", ylim=(0, 1.08))
        ax.legend(ncol=4, loc="upper right")
    axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle(stamp + "\n物理目标数依次 0 / 1 / 2 / 2 / 2 / 2 / 2 / 0；相关噪声可被误计为信号")
    fig.savefig(root / "source-count-statistics.png", dpi=150)
    plt.close(fig)


def main():
    """保留配置、种子、全部结果和失败，完成标记只在所有实验成功执行后写入。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    root = Path("artifacts/source-count") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    manifest = dict(
        complete=False,
        python=platform.python_version(),
        version=version("radarforge"),
        numpy=np.__version__,
        scipy=version("scipy"),
        trials_per_case=args.trials,
        cases=list(CASES),
        seed_algorithm="radarforge-trial-seed-v1",
    )
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    reports = {case: experiment(case, root / case, args.trials) for case in CASES}
    figures(reports, root)
    manifest["complete"] = True
    path.write_text(json.dumps(manifest, indent=2))
    print(root.resolve(), flush=True)


if __name__ == "__main__":
    main()
