"""同单元多方向点迹：完整仿真、同观测分支、独立试验与失败分母。"""

import argparse
import copy
import json
import platform
import uuid
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import AngleDopplerAssociator, MemorySource, RadarRun, RecordedSource
from radarforge.config import build_run, load_config
from radarforge.evaluation import binomial_summary, indexed_seed, match_points
from radarforge.plotting import _setup_font


def configurations():
    """固定实验矩阵；源数是算法配置，真值仅供独立评分。"""
    base = load_config(Path(__file__).parent / "configs/pd_components.toml")
    base["radar"]["n_pulses"] = 32
    cases = []
    for name in (
        "PD 相干双目标",
        "FMCW 相干双目标",
        "弱目标 −20 dB",
        "近角 ±2°",
        "低输入 SNR −25 dB",
        "单目标 / 假设双源",
        "双目标 / 假设单源",
        "纯噪声 / 假设双源",
    ):
        cfg = copy.deepcopy(base)
        if name.startswith("FMCW"):
            cfg["radar"] = dict(
                mode="fmcw",
                fc_hz=10e9,
                bandwidth_hz=2e6,
                chirp_duration_s=40e-6,
                chirp_period_s=50e-6,
                n_chirps=32,
                fs_adc_hz=2e6,
            )
        if name.startswith("弱目标"):
            cfg["targets"][1]["complex_scattering"]["imag"] = 0.1
        if name.startswith("近角"):
            cfg["targets"][0]["azimuth_deg"], cfg["targets"][1]["azimuth_deg"] = -2, 2
        if name.startswith("低输入"):
            cfg["noise"]["snr_db"] = -25
        if name.startswith("单目标"):
            cfg["targets"] = cfg["targets"][:1]
        if name.startswith("双目标 / 假设"):
            cfg["plugins"]["angle"]["n_sources"] = 1
        if name.startswith("纯噪声"):
            cfg["targets"] = []
            cfg["processor"]["max_detections"] = 8
        cases.append((name, cfg))
    return cases


def score(result, targets):
    """先固定距离/速度/角度门限，再一对一匹配；漏检、未赋角和误分裂均保留。"""
    truth = [[t["range_m"], t["radial_velocity_mps"], t["azimuth_deg"]] for t in targets]
    located = [p for p in result.detections if p.azimuth_deg is not None]
    estimates = [[p.range_m, p.velocity_mps, p.azimuth_deg] for p in located]
    matching = match_points(truth, estimates, [50, 6, 2])
    multiplicities = {}
    for point in located:
        key = (point.doppler_bin, point.range_bin)
        multiplicities[key] = multiplicities.get(key, 0) + 1
    return {
        "complete_correct": not matching["missed"] and not matching["unassigned"],
        "multiple_output": any(n > 1 for n in multiplicities.values()),
        "matching": matching,
        "points": [asdict(p) for p in result.detections],
        "quality_flags": result.quality_flags,
    }


def diagnostic(axes, result, cfg):
    """同一角度谱、拟合分量与平面点迹，明确原检测单元只通过一次 CFAR。"""
    point, spectrum = result.detections[0], result.angle_spectra[0]
    info = spectrum.spatial_metadata["association"]
    power = spectrum.power / spectrum.power.max()
    axes[0].plot(spectrum.scan_angles_deg, 10 * np.log10(np.maximum(power, 1e-12)))
    for theta in info["resolved_angles_deg"]:
        axes[0].axvline(theta, color="tab:green", linestyle="--", label=f"输出 {theta:.1f}°")
    axes[0].set(
        title=f"{cfg['radar']['mode'].upper()}：MUSIC 候选与通过的方向",
        xlabel="方位角 / °",
        ylabel="相对峰值伪谱 / dB",
        ylim=(-45, 1),
    )
    axes[0].legend(fontsize=8)
    coefficients = np.asarray(info["coefficient_power"])
    axes[1].bar([str(v) for v in info["candidate_angles_deg"]], coefficients)
    axes[1].set(
        title=f"同一父单元 (d={point.doppler_bin}, r={point.range_bin})",
        xlabel="候选角 / °",
        ylabel="联合拟合分量功率 / 归一化单位²",
    )
    for i, ratio in enumerate(info["component_ratio_db"]):
        axes[1].text(i, coefficients[i] * 0.6, f"残差比\n{ratio:.1f} dB", ha="center")
    for p in result.detections:
        if p.azimuth_deg is not None:
            theta = np.deg2rad(p.azimuth_deg)
            axes[2].scatter(p.range_m * np.cos(theta), p.range_m * np.sin(theta), marker="o", s=70)
    for t in cfg["targets"]:
        theta = np.deg2rad(t["azimuth_deg"])
        axes[2].scatter(
            t["range_m"] * np.cos(theta), t["range_m"] * np.sin(theta), marker="x", c="black", s=100
        )
    axes[2].set(title="两个独立方位点迹；× 为评估真值", xlabel="前向 x / m", ylabel="侧向 y / m")
    axes[2].set_aspect("equal", adjustable="datalim")


def experiment(root, name, cfg, trials, diagnostic_axes=None):
    """每次只生成一份观测，旧关联与多方向节点在同一 IQ 上对照。"""
    directory = root / f"case-{len(list(root.glob('case-*'))):02d}"
    directory.mkdir()
    records = []
    for trial in range(trials):
        config = copy.deepcopy(cfg)
        config["simulation"]["noise_seed"] = indexed_seed(2026, name, trial)
        if trial == 0:
            config["source"]["record_boundary"] = str(directory / "observations")
        try:
            run = build_run(config, output=directory / "components" if trial == 0 else None)
            result = list(run.iter_results())[0]
            single = run.processor.with_step("association", AngleDopplerAssociator())
            if trial == 0:
                parent = next(
                    RadarRun(
                        MemorySource(result.input_block),
                        single,
                        cpi_pulses=32,
                        output=directory / "single-direction",
                    ).iter_results()
                )
                replay = next(
                    RadarRun(
                        RecordedSource(directory / "observations", block_pulses=3),
                        run.processor,
                        cpi_pulses=32,
                    ).iter_results()
                )
                assert replay.detections == result.detections
                replay_cfg = copy.deepcopy(config)
                replay_cfg["source"] = {
                    "kind": "recorded",
                    "path": str(directory / "observations"),
                    "block_pulses": 3,
                }
                (directory / "replay.json").write_text(
                    json.dumps(replay_cfg, ensure_ascii=False, indent=2)
                )
                if diagnostic_axes is not None:
                    diagnostic(diagnostic_axes, result, cfg)
            else:
                parent = single.process(result.input_block)
            np.testing.assert_array_equal(result.rdm.data, parent.rdm.data)
            np.testing.assert_array_equal(result.cfar.detections, parent.cfar.detections)
            np.testing.assert_array_equal(result.cfar.threshold_power, parent.cfar.threshold_power)
            records.append(
                {
                    "trial": trial,
                    "seed": config["simulation"]["noise_seed"],
                    "components": score(result, cfg["targets"]),
                    "single": score(parent, cfg["targets"]),
                }
            )
        except Exception as error:
            records.append(
                {
                    "trial": trial,
                    "seed": config["simulation"]["noise_seed"],
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    summary = {}
    for branch in ("single", "components"):
        known = [r[branch] for r in records if "error" not in r]
        summary[branch] = {
            "complete_correct": binomial_summary(sum(r["complete_correct"] for r in known), trials),
            "multiple_output": binomial_summary(
                sum(r["multiple_output"] for r in known), len(known)
            ),
            "failed_trials": trials - len(known),
        }
    report = {
        "name": name,
        "configuration": cfg,
        "matching_gates": [50, 6, 2],
        "summary": summary,
        "records": records,
    }
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(name, summary, flush=True)
    return report


def main():
    """图和报告写入独立 artifacts 目录；每次试验保存失败分母与种子。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=32)
    args = parser.parse_args()
    if args.trials < 1:
        raise ValueError("trials 必须为正")
    root = (Path("artifacts/spatial-components") / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    _setup_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    cases = configurations()
    reports = [
        experiment(root, name, cfg, args.trials, axes[i] if i < 2 else None)
        for i, (name, cfg) in enumerate(cases)
    ]
    fig.suptitle(
        "同距同速相干双目标：10 GHz / 8 通道 / CPI 32 / 输入参考 SNR 20 dB\n"
        "角度候选来自空间平滑 MUSIC；绿色线为通过拟合检查的分量；分量残差比不是 SNR"
    )
    fig.savefig(root / "components.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), layout="constrained")
    x = np.arange(len(reports))
    for ax, metric, title in zip(
        axes,
        ("complete_correct", "multiple_output"),
        (
            "全部点迹正确且无多余赋角点（纯噪声：不输出赋角点）",
            "一个父单元输出多个方向（单目标/纯噪声时为误分裂事件）",
        ),
        strict=True,
    ):
        for branch, offset, label in (
            ("single", -0.18, "旧单主导方向"),
            ("components", 0.18, "多方向分量"),
        ):
            values = [r["summary"][branch][metric] for r in reports]
            rate = np.array([v["rate"] if v["rate"] is not None else np.nan for v in values])
            interval = np.array([v["interval"] or [np.nan, np.nan] for v in values]).T
            ax.bar(x + offset, rate, width=0.36, label=label)
            ax.errorbar(
                x + offset,
                rate,
                yerr=np.maximum(np.vstack((rate - interval[0], interval[1] - rate)), 0),
                fmt="none",
                color="black",
                capsize=3,
            )
        ax.set(
            title=title,
            ylabel="独立 CPI 试验比例",
            ylim=(0, 1.13),
            xticks=x,
            xticklabels=[r["name"].replace(" / ", "\n") for r in reports],
        )
        ax.legend()
    fig.suptitle(
        f"每场景 {args.trials} 次独立完整仿真；误差棒为 95% Wilson 区间\n"
        "漏检/未赋角计入任务失败；执行异常另列，不能当成无误分裂"
    )
    fig.savefig(root / "boundaries.png", dpi=160)
    plt.close(fig)
    (root / "summary.json").write_text(
        json.dumps(
            {
                "experiment_version": 1,
                "python": platform.python_version(),
                "numpy": version("numpy"),
                "radarforge": version("radarforge"),
                "trials_per_case": args.trials,
                "summaries": [{"name": r["name"], **r["summary"]} for r in reports],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(root)


if __name__ == "__main__":
    main()
