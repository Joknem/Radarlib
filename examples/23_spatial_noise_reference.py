"""实际训练区的空间预白化：完整前端、有限参考误差、污染失败和同观测回放。"""

import argparse
import copy
import json
import platform
import uuid
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    CovarianceResult,
    SampleCovariance,
    UniformLinearArray,
    angle_from_covariance,
    estimate_source_count,
    save_recording,
    with_noise_covariance,
)
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.evaluation import binomial_summary, indexed_seed
from radarforge.plotting import _setup_font

CASES = (
    "pd-noise",
    "fmcw-noise",
    "pd-two",
    "fmcw-two",
    "pd-contaminated",
    "pd-short-training",
    "pd-slow-noise",
    "pd-low-snr",
)


def configuration(case):
    """给定训练区域与模型；算法只收到观测，真值只参与生成与独立评分。"""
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
    noise_only = case in {"pd-noise", "fmcw-noise", "pd-slow-noise"}
    speeds = np.array([4, -6]) * 299792458 / 10e9 / (2 * 64 * 100e-6)
    cfg["targets"] = (
        []
        if noise_only
        else [
            dict(range_m=1200, azimuth_deg=a, radial_velocity_mps=float(v))
            for a, v in zip([-20, 30], speeds, strict=True)
        ]
    )
    if case == "pd-contaminated":
        cfg["targets"].append(
            dict(
                range_m=600,
                azimuth_deg=-20,
                radial_velocity_mps=20,
                complex_scattering={"real": 20, "imag": 0},
            )
        )
    cfg["noise"]["snr_db"] = -40 if case == "pd-low-snr" else -20
    cfg["frontend"] = {
        "noise": {
            "kind": "correlated_noise",
            "channel_correlation": (0.1 * np.eye(8) + 0.9 * np.ones((8, 8))).tolist(),
            "slow_taps": [1, 0.8] if case == "pd-slow-noise" else [1],
        }
    }
    training = [4, 6, 8, 10] if case.startswith("fmcw") else [87, 91, 95, 99, 103, 107]
    selector = {"kind": "snapshots", "mode": "range_pulses"}
    if case == "pd-short-training":
        training = [87, 107]
        selector["pulse_indices"] = list(range(0, 64, 8))
    cfg["processor"]["max_detections"] = 8
    cfg["plugins"] = {
        "snapshots": selector,
        "noise_reference": {
            "kind": "range_noise_reference",
            "range_indices": training,
            "guard_bins": 3,
        },
        "source_count": {"kind": "source_count"},
        "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": "auto"},
        "association": {"kind": "angle_doppler_association"},
    }
    return cfg


def experiment(case, root, trials):
    """固定 1200 m 单元比较计数，不依赖检测门控；实际运行错误也纳入分母。"""
    root.mkdir()
    cfg = configuration(case)
    expected = 0 if case in {"pd-noise", "fmcw-noise", "pd-slow-noise"} else 2
    histories = {name: Counter() for name in ("ordinary", "reference")}
    records = []
    first = None
    failures = 0
    for trial in range(trials):
        cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, trial, "noise-reference")
        run = build_run(cfg)
        block = run.source.radar.acquire(run.source.scene, **run.source.options).range_profiles
        plain = replace(
            run.processor,
            steps={k: v for k, v in run.processor.steps.items() if k != "noise_reference"},
        )
        ri = int(np.argmin(abs(block.range_axis_m - 1200)))
        selector = run.processor.execution_steps()["snapshots"]
        snapshots = selector.process(block, None, {"range_bin": ri, "doppler_bin": 0})
        cov = SampleCovariance().process(snapshots, None, {})
        referenced = run.processor.steps["noise_reference"].process(
            cov, None, {"block": block, "snapshots": snapshots, "range_bin": ri}
        )
        estimates = {
            name: estimate_source_count(c).describe()
            for name, c in [("ordinary", cov), ("reference", referenced)]
        }
        for name, value in estimates.items():
            histories[name][str(value["n_sources"])] += 1
        record = dict(trial=trial, seed=cfg["simulation"]["noise_seed"], estimates=estimates)
        try:
            a, b = plain.process(block), run.processor.process(block)
            np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
            np.testing.assert_array_equal(a.cfar.threshold_power, b.cfar.threshold_power)
            record["processing_error"] = None
        except ValueError as error:
            record["processing_error"] = str(error)
            failures += 1
        records.append(record)
        if first is None:
            first = copy.deepcopy(cfg)
            path = save_recording(root / "observations", [block], block_pulses=7)
            replay = copy.deepcopy(cfg)
            replay["source"] = {"kind": "recorded", "path": str(path.resolve()), "block_pulses": 11}
            (root / "replay.json").write_text(json.dumps(replay, ensure_ascii=False, indent=2))
            if record["processing_error"] is None:
                repeated = next(build_run(replay, output=root / "reference").iter_results())
                assert repeated.detections == b.detections
                np.testing.assert_array_equal(repeated.rdm.data, b.rdm.data)
                del replay["plugins"]["noise_reference"]
                repeated = next(build_run(replay, output=root / "ordinary").iter_results())
                assert repeated.detections == a.detections
            # 该固定单元没有参加训练；纯噪声时可作独立白化检验。
            lower = np.linalg.cholesky(referenced.noise_matrix)
            left = np.linalg.solve(lower, cov.matrix)
            white = np.linalg.solve(lower, left.conj().T).conj().T
            np.savez(
                root / "diagnostics.npz",
                observed=cov.matrix,
                noise=referenced.noise_matrix,
                whitened=white,
            )
            (root / "reference.json").write_text(
                json.dumps(referenced.describe(), ensure_ascii=False, indent=2)
            )
    report = dict(
        case=case,
        configuration=first,
        shape=list(block.data.shape),
        physical_targets_at_evaluation_range=expected,
        trials=records,
        counts={k: dict(v) for k, v in histories.items()},
        processing_failures=failures,
        count_accuracy={
            name: binomial_summary(histories[name][str(expected)], trials) for name in histories
        },
        first_replay_equal=records[0]["processing_error"] is None,
    )
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {k: report[k] for k in ("case", "counts", "processing_failures")}, ensure_ascii=False
        ),
        flush=True,
    )
    return report


def figures(reports, root):
    """展示独立单元白化、广义特征值和全部计数失败。"""
    _setup_font()
    stamp = f"RadarForge {version('radarforge')} · 10 GHz / 2 MHz / 8 通道 / 64 脉冲"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    z = np.load(root / "pd-noise/diagnostics.npz")
    for ax, key, title in zip(
        axes,
        ["observed", "noise", "whitened"],
        ["未参与训练的观测二阶矩", "其他距离格估计的背景", "独立观测经参考白化"],
        strict=True,
    ):
        value = abs(z[key])
        if key != "whitened":
            value = value / np.mean(np.diag(z["noise"]).real)
        image = ax.imshow(value, vmin=0, vmax=1.5, cmap="viridis")
        ax.set(title=title, xlabel="通道", ylabel="通道")
        fig.colorbar(image, ax=ax, label="参考单通道功率比 / 无量纲")
    fig.suptitle(stamp + "\n空间相关纯噪声：白化检验不用训练矩阵自身")
    fig.savefig(root / "noise-reference-matrices.png", dpi=150)
    plt.close(fig)
    labels = [
        "PD 纯噪声",
        "FMCW 纯噪声",
        "PD 双目标",
        "FMCW 双目标",
        "训练区污染",
        "少量训练/快拍",
        "慢时间相关噪声",
        "低 SNR 双目标",
    ]
    fig, ax = plt.subplots(figsize=(13, 5.5), layout="constrained")
    for name, shift, label in [
        ("ordinary", -0.15, "普通 MDL"),
        ("reference", 0.15, "观测参考预白化 MDL"),
    ]:
        values = [reports[c]["count_accuracy"][name] for c in CASES]
        rate = np.array([v["rate"] for v in values])
        intervals = np.array([v["interval"] for v in values])
        ax.errorbar(
            np.arange(len(CASES)) + shift,
            rate,
            yerr=[rate - intervals[:, 0], intervals[:, 1] - rate],
            fmt="o",
            capsize=4,
            label=label,
        )
    ax.set(
        xticks=np.arange(len(CASES)),
        xticklabels=labels,
        ylim=(-0.06, 1.23),
        ylabel="固定距离格物理目标数正确率 / 95% Wilson 区间",
    )
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="upper center", ncols=2)
    fig.suptitle(
        stamp + f"\n每组 {len(reports[CASES[0]]['trials'])} 次独立 CPI；污染与参考误差保留在分母"
    )
    fig.savefig(root / "noise-reference-statistics.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    scan = np.linspace(-75, 75, 601)
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    for col, case in enumerate(("pd-two", "fmcw-two")):
        data = np.load(root / case / "diagnostics.npz")
        covariance = CovarianceResult(data["observed"], 64, 8, 0)
        reference = with_noise_covariance(covariance, data["noise"])
        for cov, label in [(covariance, "普通"), (reference, "观测参考预白化")]:
            estimate = estimate_source_count(cov)
            eigenvalues = np.array(estimate.eigenvalues)
            axes[0, col].plot(
                np.arange(1, 9),
                10 * np.log10(eigenvalues / eigenvalues.max()),
                "o-",
                label=f"{label}：估计 {estimate.n_sources}",
            )
            if estimate.n_sources:
                spectrum = angle_from_covariance(
                    cov,
                    array,
                    10e9,
                    scan,
                    algorithm="music",
                    n_sources=estimate.n_sources,
                    phase_convention="receive" if case.startswith("pd") else "conjugated",
                )
                axes[1, col].plot(
                    scan,
                    10 * np.log10(np.maximum(spectrum.power / spectrum.power.max(), 1e-10)),
                    label=label,
                )
        axes[0, col].set(title=case, xlabel="降序特征值编号", ylabel="相对首特征值 / dB")
        axes[1, col].set(xlabel="方位角 / °", ylabel="MUSIC 伪谱相对各自峰值 / dB", ylim=(-50, 2))
        for truth in (-20, 30):
            axes[1, col].axvline(truth, color="black", ls=":", lw=1)
        for row in (0, 1):
            axes[row, col].legend()
    fig.suptitle(stamp + "\n广义特征值与自动阶数 MUSIC；虚线为独立评估真值，谱高不是 SNR")
    fig.savefig(root / "noise-reference-angles.png", dpi=150)
    plt.close(fig)


def main():
    """全部试验完成后写完成标记；错误试验照样记录，不复用验证种子调门限。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    root = Path("artifacts/spatial-noise") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    manifest = dict(
        complete=False,
        python=platform.python_version(),
        version=version("radarforge"),
        numpy=np.__version__,
        scipy=version("scipy"),
        cases=CASES,
        trials_per_case=args.trials,
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    reports = {c: experiment(c, root / c, args.trials) for c in CASES}
    figures(reports, root)
    manifest["complete"] = True
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(root.resolve(), flush=True)


if __name__ == "__main__":
    main()
