"""同距离目标的角度—速度配对：完整 PD/FMCW、失败边界、保存回放与诊断。"""

import argparse
import copy
import json
import platform
import uuid
from collections import Counter
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import associate_doppler_cell, save_recording
from radarforge.config import build_run
from radarforge.evaluation import binomial_summary, indexed_seed
from radarforge.plotting import _setup_font


def configuration(case):
    """明确的双目标实验；MUSIC 源数是处理配置，真值仅留给独立评分。"""
    mode = "fmcw" if case == "fmcw-separated" else "pd"
    speeds = (
        np.array([4, 4 if case == "pd-mixed-cell" else -6]) * 299792458 / 10e9 / (2 * 64 * 100e-6)
    )
    radar = dict(mode=mode, fc_hz=10e9, bandwidth_hz=2e6, fs_adc_hz=8e6)
    radar.update(
        dict(pulse_width_s=8e-6, pri_s=100e-6, n_pulses=64, n_fast_samples=160)
        if mode == "pd"
        else dict(chirp_duration_s=20e-6, chirp_period_s=100e-6, n_chirps=64)
    )
    targets = [
        dict(
            range_m=1200,
            radial_velocity_mps=float(v),
            azimuth_deg=a,
            complex_scattering={
                "real": 0.6 if case == "pd-missing-candidate" and a == 30 else 1,
                "imag": 0,
            },
        )
        for v, a in zip(speeds, [-20, 30], strict=True)
    ]
    return {
        "source": {"kind": "simulation", "block_pulses": 11},
        "radar": radar,
        "array": {"n_elements": 8, "spacing_m": 299792458 / 10e9 / 2},
        "targets": targets,
        "noise": {
            "model": "snr",
            "snr_db": -35 if case == "pd-low-snr" else 10,
            "reference": "fixed",
            "reference_power": 1,
            "power_unit": "normalized",
        },
        "simulation": {"noise_seed": 2026, "retain_components": False},
        "processor": {"slow_window": "hann", "group_detections": True, "max_detections": 12},
        "plugins": {
            "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
            "covariance": {"kind": "covariance", "smoothing_elements": 6},
            "angle": {
                "kind": "spatial_angle",
                "algorithm": "music",
                "n_sources": 1 if case == "pd-missing-candidate" else 2,
            },
            "association": {
                "kind": "angle_doppler_association",
                "min_dominance_db": 6,
                "max_residual_fraction": 0.2,
                "max_condition": 30,
            },
        },
        "run": {"cpi_pulses": 64},
    }


def score(result, config, case):
    """固定距离/速度门控，仅评分时读取实验真值；漏检不从分母消失。"""
    chosen = []
    for target in config["targets"]:
        candidates = [
            d
            for d in result.detections
            if abs(d.range_m - target["range_m"]) < 25
            and abs(d.velocity_mps - target["radial_velocity_mps"]) < 2
        ]
        chosen.append(max(candidates, key=lambda d: d.power) if candidates else None)
    present = all(d is not None for d in chosen)
    if case == "pd-mixed-cell":
        expected = present and all(
            d.azimuth_deg is None and d.association_status == "ambiguous" for d in chosen
        )
    elif case == "pd-missing-candidate":
        expected = (
            present and chosen[0].azimuth_deg is not None and abs(chosen[0].azimuth_deg + 20) < 2
        )
        expected = (
            expected
            and chosen[1].azimuth_deg is None
            and chosen[1].association_status == "model_mismatch"
        )
    else:
        expected = present and all(
            d.azimuth_deg is not None and abs(d.azimuth_deg - t["azimuth_deg"]) < 2
            for d, t in zip(chosen, config["targets"], strict=True)
        )
    return {
        "expected_behavior": bool(expected),
        "all_detected": present,
        "matched": [None if d is None else asdict(d) for d in chosen],
    }


def experiment(case, root, trials):
    """同一观测比较有无关联，第一组数据保存两条处理结果供工作台重开。"""
    cfg = configuration(case)
    root.mkdir()
    records, first = [], None
    statuses = Counter()
    for trial in range(trials):
        cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, trial, "validation")
        run = build_run(cfg)
        block = run.source.radar.acquire(run.source.scene, **run.source.options).range_profiles
        result = run.processor.process(block)
        record = {
            "trial": trial,
            "seed": cfg["simulation"]["noise_seed"],
            **score(result, cfg, case),
        }
        records.append(record)
        statuses.update(d["association_status"] if d else "not_detected" for d in record["matched"])
        if first is None:
            first = (block, result, copy.deepcopy(cfg))
            before = replace(
                run.processor,
                steps={k: v for k, v in run.processor.steps.items() if k != "association"},
            ).process(block)
            np.testing.assert_array_equal(before.rdm.data, result.rdm.data)
            assert all(d.azimuth_deg is None for d in before.detections)
            path = save_recording(root / "observations", [block], block_pulses=7)
            replay = copy.deepcopy(cfg)
            replay["source"] = {"kind": "recorded", "path": str(path.resolve()), "block_pulses": 11}
            (root / "replay.json").write_text(json.dumps(replay, ensure_ascii=False, indent=2))
            repeated = list(build_run(replay, output=root / "associated").iter_results())[0]
            np.testing.assert_array_equal(repeated.rdm.data, result.rdm.data)
            assert repeated.detections == result.detections
            del replay["plugins"]["association"]
            list(build_run(replay, output=root / "candidates-only").iter_results())
    report = {
        "case": case,
        "configuration": first[2],
        "trials": records,
        "expected_behavior": binomial_summary(sum(r["expected_behavior"] for r in records), trials),
        "all_detected": binomial_summary(sum(r["all_detected"] for r in records), trials),
        "matched_status_counts": dict(statuses),
        "replay_equal": True,
        "association_rdm_difference": 0,
        "shape": list(first[0].data.shape),
        "trial_seed_algorithm": "radarforge-trial-seed-v1",
    }
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "case": case,
                "expected_behavior": report["expected_behavior"],
                "statuses": dict(statuses),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return first, report


def figures(cases, root):
    """RDM、候选系数随速度变化和失败状态分别展示，真值标线只属于评估图。"""
    _setup_font()
    stamp = f"RadarForge {version('radarforge')} | 10 GHz / 2 MHz / 8 通道 / 64 脉冲"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for column, case in enumerate(("pd-separated", "fmcw-separated")):
        (block, result, config), _ = cases[case]
        upper, lower = axes[:, column]
        power = result.detection_power
        image = upper.pcolormesh(
            result.rdm.range_axis_m,
            result.rdm.velocity_axis_mps,
            10 * np.log10(np.maximum(power / power.max(), 1e-8)),
            vmin=-45,
            vmax=0,
            cmap="viridis",
            shading="auto",
        )
        upper.set(
            xlim=(1000, 1400),
            ylim=(-30, 30),
            xlabel="距离 / m",
            ylabel="远离速度 / (m/s)",
            title=f"{case.split('-')[0].upper()} 观测 RDM · {tuple(block.data.shape)}",
        )
        fig.colorbar(image, ax=upper, label="观测功率相对峰值 / dB")
        ri = int(np.argmin(abs(result.rdm.range_axis_m - 1200)))
        candidates = next(
            s.estimated_angles_deg
            for d, s in zip(result.detections, result.angle_spectra, strict=True)
            if d.range_bin == ri
        )
        from radarforge import UniformLinearArray

        array = UniformLinearArray(8, 299792458 / 10e9 / 2)
        coefficients = np.array(
            [
                associate_doppler_cell(
                    result.rdm.data[:, d, ri],
                    array,
                    10e9,
                    candidates,
                    phase_convention=block.phase_convention,
                ).coefficient_power
                for d in range(64)
            ]
        )
        for i, theta in enumerate(candidates):
            lower.plot(
                result.rdm.velocity_axis_mps,
                10 * np.log10(np.maximum(coefficients[:, i] / coefficients.max(), 1e-10)),
                label=f"候选 {theta:.1f}°",
            )
        for target in config["targets"]:
            lower.axvline(target["radial_velocity_mps"], color="gray", ls="--", alpha=0.6)
        for d in result.detections:
            if abs(d.range_m - 1200) < 25 and d.azimuth_deg is not None:
                upper.plot(d.range_m, d.velocity_mps, "x", color="white")
                upper.annotate(
                    f"{d.azimuth_deg:.1f}°",
                    (d.range_m, d.velocity_mps),
                    xytext=(8, 5),
                    textcoords="offset points",
                    color="white",
                )
        lower.set(
            xlim=(-30, 30),
            ylim=(-60, 3),
            xlabel="远离速度 / (m/s)",
            ylabel="拟合系数功率相对共同峰值 / dB",
            title="候选方向在各速度单元的贡献；虚线为评估真值",
        )
        lower.legend()
        lower.grid(alpha=0.2)
    fig.suptitle("同距离双目标：先估计候选角，再用复数通道数据配对速度\n" + stamp)
    fig.savefig(root / "angle-velocity.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, case in zip(axes, ("pd-mixed-cell", "pd-missing-candidate"), strict=True):
        (_, result, _), report = cases[case]
        points = report["trials"][0]["matched"]
        associations = []
        for point in points:
            index = next(
                j
                for j, d in enumerate(result.detections)
                if d.doppler_bin == point["doppler_bin"] and d.range_bin == point["range_bin"]
            )
            associations.append(result.angle_spectra[index].spatial_metadata["association"])
        if case == "pd-mixed-cell":
            association = associations[0]
            ax.bar(
                np.arange(len(association["candidate_angles_deg"])),
                np.asarray(association["coefficient_power"])
                / max(association["coefficient_power"]),
                width=0.5,
                label=f"同一 Doppler 单元 · {association['status']}",
            )
            ax.set(
                xticks=np.arange(len(association["candidate_angles_deg"])),
                xticklabels=[f"{a:.1f}°" for a in association["candidate_angles_deg"]],
                ylim=(0, 1.3),
                ylabel="拟合系数功率相对最大值",
                xlabel="上游候选角",
                title="同速同强：残差小也不强行选择一个角",
            )
        else:
            ax.bar(
                np.arange(len(points)),
                [a["residual_fraction"] for a in associations],
                color=["#3985bd", "#d56d39"],
                width=0.5,
                label="真实通道向量的拟合残差",
            )
            ax.axhline(0.2, ls="--", color="gray", label="残差比例门限 0.2")
            ax.set(
                xticks=np.arange(len(points)),
                xticklabels=[
                    f"{p['velocity_mps']:.2f} m/s\n{a['status']}"
                    for p, a in zip(points, associations, strict=True)
                ],
                ylim=(0, 1.05),
                ylabel="残差能量 / 实际通道向量能量",
                xlabel="检测单元",
                title="少估一个候选：缺失方向不能被已有方向解释",
            )
        ax.legend(fontsize=8)
    fig.suptitle("关联门控保留失败信息；功率比例不是置信度\n" + stamp)
    fig.savefig(root / "association-boundaries.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for i, case in enumerate(("pd-separated", "fmcw-separated", "pd-low-snr")):
        report = cases[case][1]
        for offset, name, color in (
            (-0.12, "all_detected", "#4385b8"),
            (0.12, "expected_behavior", "#d47635"),
        ):
            item = report[name]
            rate = item["rate"]
            lo, hi = item["interval"]
            ax.errorbar(
                i + offset,
                rate,
                yerr=[[rate - lo], [hi - rate]],
                fmt="o",
                color=color,
                capsize=5,
                label=("两个目标均被检测" if name == "all_detected" else "两个目标均正确关联")
                if i == 0
                else None,
            )
    ax.set(
        xticks=range(3),
        xticklabels=["PD / 输入 10 dB", "FMCW / 输入 10 dB", "PD / 输入 −35 dB"],
        ylim=(-0.03, 1.08),
        ylabel="每个独立 CPI 的任务成功率与 95% Wilson 区间",
        title="低 SNR 的漏检和未关联继续计入失败分母",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(root / "association-statistics.png", dpi=160)
    plt.close(fig)


def main():
    """长期实验脚本；独立重复、配置与图像全部保留在忽略目录。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    root = Path("artifacts/angle-doppler") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    manifest = {
        "complete": False,
        "python": platform.python_version(),
        "version": version("radarforge"),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "trials_per_case": args.trials,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    cases = {
        case: experiment(case, root / case, args.trials)
        for case in (
            "pd-separated",
            "fmcw-separated",
            "pd-mixed-cell",
            "pd-missing-candidate",
            "pd-low-snr",
        )
    }
    figures(cases, root)
    manifest["complete"] = True
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(root.resolve(), flush=True)


if __name__ == "__main__":
    main()
