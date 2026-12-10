"""二维方位／俯仰：完整仿真、相同观测换算法、相位图和独立试验报告。

运行：uv run --extra viz examples/31_direction_maps.py --trials 32。
报告含每次试验的种子、检测点、失败及固定匹配门限；不只保存成功图片。
"""

import argparse
import copy
import json
import platform
import uuid
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import MemorySource, RadarRun, RecordedSource
from radarforge.config import build_run, load_config
from radarforge.evaluation import binomial_summary, indexed_seed, match_points
from radarforge.plotting import _setup_font

ALGORITHMS = ("bartlett", "mvdr", "music")


def scenarios():
    """源数是显式算法设置，场景真值仅在评分函数使用。"""
    base = load_config(Path(__file__).parent / "configs/pd_directions.toml")
    cases = []
    for name in (
        "PD 单目标",
        "PD 双目标",
        "FMCW 双目标",
        "PD 同方位双俯仰",
        "PD 低参考 SNR −25 dB",
        "PD 相干同距同速",
        "PD 纯噪声 / 假设双源",
    ):
        cfg = copy.deepcopy(base)
        if name == "PD 单目标":
            cfg["targets"] = cfg["targets"][:1]
            cfg["plugins"]["angle"]["n_sources"] = 1
            cfg["processor"]["max_detections"] = 1
        if name.startswith("FMCW"):
            cfg["radar"] = dict(
                mode="fmcw",
                fc_hz=10e9,
                bandwidth_hz=2e6,
                chirp_duration_s=40e-6,
                chirp_period_s=50e-6,
                n_chirps=64,
                fs_adc_hz=2e6,
            )
        if "同方位" in name:
            az, el = np.deg2rad([20, -20])
            u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            cfg["targets"][0]["trajectory"] = {
                "position_m": (750 * u).tolist(),
                "velocity_mps": (10 * u).tolist(),
            }
        if "低参考" in name:
            cfg["noise"]["snr_db"] = -25
        if "相干" in name:
            for target in cfg["targets"]:
                u = np.array(target["trajectory"]["position_m"]) / 750
                target["trajectory"]["velocity_mps"] = (10 * u).tolist()
            cfg["processor"]["max_detections"] = 1
        if "纯噪声" in name:
            cfg["targets"] = []
        cases.append((name, cfg))
    return cases


def score(result, cfg):
    """在 CPI 中点取独立几何真值，固定四维门限并一对一匹配所有赋角点迹。"""
    time = float(np.mean(result.range_profiles.pulse_times_s))
    truth = []
    for target in cfg["targets"]:
        trajectory = target["trajectory"]
        v = np.array(trajectory["velocity_mps"])
        p = np.array(trajectory["position_m"]) + v * time
        radius = np.linalg.norm(p)
        truth.append(
            [
                radius,
                np.dot(v, p) / radius,
                np.rad2deg(np.arctan2(p[1], p[0])),
                np.rad2deg(np.arcsin(p[2] / radius)),
            ]
        )
    points = [
        p for p in result.detections if p.azimuth_deg is not None and p.elevation_deg is not None
    ]
    estimates = [[p.range_m, p.velocity_mps, p.azimuth_deg, p.elevation_deg] for p in points]
    matched = match_points(truth, estimates, [80, 6, 3, 3])
    return {
        "complete_correct": not matched["missed"] and not matched["unassigned"],
        "matching": matched,
        "truth_at_cpi_midpoint": truth,
        "points": [asdict(p) for p in result.detections],
        "quality_flags": result.quality_flags,
    }


def draw_maps(examples, output):
    """相同观测的二维谱对照；MUSIC 峰高不是功率，均按各自峰值显示。"""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, name in enumerate(("PD 双目标", "FMCW 双目标")):
        cfg, results = examples[name]
        for col, algorithm in enumerate(ALGORITHMS):
            result = results[algorithm]
            spectrum = result.angle_spectra[0]
            z = 10 * np.log10(np.maximum(spectrum.power / spectrum.power.max(), 1e-12))
            ax = axes[row, col]
            mesh = ax.pcolormesh(
                spectrum.azimuth_scan_deg,
                spectrum.elevation_scan_deg,
                z,
                vmin=-40,
                vmax=0,
                shading="auto",
                cmap="viridis",
            )
            for point in result.detections:
                if point.elevation_deg is not None:
                    ax.plot(
                        point.azimuth_deg, point.elevation_deg, "x", color="tomato", markersize=9
                    )
            for truth in score(result, cfg)["truth_at_cpi_midpoint"]:
                ax.plot(truth[2], truth[3], "o", fillstyle="none", color="white", markersize=11)
            ax.set(
                xlabel="方位 / °",
                ylabel="俯仰 / °",
                title=(
                    f"{name} · {algorithm.upper()}\n"
                    f"{'伪谱' if algorithm == 'music' else '功率谱'} / 各自峰值"
                ),
            )
            fig.colorbar(mesh, ax=ax, label="相对峰值 / dB")
    fig.suptitle(
        "二维角度谱：白圈为独立真值，红叉为已关联点迹\n"
        "4×4 半波长阵列；64 脉冲；10 GHz；参考功率 1、参考 SNR 20 dB；网格 2°\n"
        f"RadarForge {version('radarforge')} · direction-maps-v1",
        fontsize=12,
    )
    fig.savefig(output / "directions.png", dpi=160)
    plt.close(fig)


def draw_phase(example, output):
    """二维阵列的 y/z 空间相位梯度及单位复数差的相位残差。"""
    cfg, results = example
    result = results["music"]
    point = result.detections[0]
    sample = result.rdm.data[:, point.doppler_bin, point.range_bin]
    positions = np.array(cfg["geometry"]["rx_positions_m"])
    truth = score(result, cfg)["truth_at_cpi_midpoint"][0]
    az, el = np.deg2rad(truth[2:])
    u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    # 这里只在独立评估中使用真值方向；正常测角器看不到此变量。
    expected = np.exp(
        2j * np.pi * cfg["radar"]["fc_hz"] / 299792458 * (positions - positions[0]) @ u
    )
    unit = sample / np.maximum(abs(sample), np.finfo(float).tiny)
    unit *= unit[0].conjugate()
    residual = np.angle(unit * expected.conj())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for ax, values, title, limit in zip(
        axes,
        [np.angle(unit), np.angle(expected), residual],
        ["实际 RDM 通道相位", "独立远场理论相位", "实际 − 理论（环绕相位差）"],
        [np.pi, np.pi, max(float(abs(residual).max()), 1e-6)],
        strict=True,
    ):
        mesh = ax.imshow(
            values.reshape(4, 4).T,
            origin="lower",
            vmin=-limit,
            vmax=limit,
            cmap="coolwarm",
            extent=[-0.5, 3.5, -0.5, 3.5],
        )
        ax.set(
            title=title, xlabel="y 阵元索引", ylabel="z 阵元索引", xticks=range(4), yticks=range(4)
        )
        fig.colorbar(mesh, ax=ax, label="相对参考通道 / rad")
    fig.suptitle(
        f"PD 单目标：方位 {truth[2]:.1f}°，俯仰 {truth[3]:.1f}°；"
        f"最大相位残差 {abs(residual).max():.3g} rad\n"
        "真实几何传播＋噪声，理论为远场近似；相位不要求随一维通道编号呈直线\n"
        f"RadarForge {version('radarforge')} · direction-maps-v1",
        fontsize=12,
    )
    fig.savefig(output / "phase.png", dpi=160)
    plt.close(fig)
    return {
        "shape": list(result.range_profiles.data.shape),
        "spectrum_shape": list(result.angle_spectra[0].power.shape),
        "max_phase_residual_rad": float(abs(residual).max()),
    }


def draw_statistics(reports, output):
    """完整正确率同时惩罚漏检、错误配对及额外点迹；零失败仍有区间上界。"""
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(reports))
    for i, algorithm in enumerate(ALGORITHMS):
        stats = [r["statistics"][algorithm] for r in reports]
        rates = np.array([v["rate"] for v in stats])
        low = np.array([v["interval"][0] for v in stats])
        high = np.array([v["interval"][1] for v in stats])
        ax.bar(
            x + (i - 1) * 0.25,
            rates,
            0.24,
            label=algorithm.upper(),
            yerr=np.array([rates - low, high - rates]),
            capsize=3,
        )
    ax.set(
        xticks=x,
        xticklabels=[r["name"].replace(" ", "\n", 1) for r in reports],
        ylabel="完整正确率（所有真值匹配且无额外赋角点迹）",
        ylim=(0, 1.1),
    )
    ax.legend(ncol=3)
    ax.set_title(
        "独立完整仿真试验；误差线为 Wilson 95% 区间\n"
        "固定门限：80 m / 6 m/s / 方位 3° / 俯仰 3°；不是每单元 Pfa 标定\n"
        f"每场景 {len(reports[0]['trials'])} 次 · "
        f"RadarForge {version('radarforge')} · direction-maps-v1",
        fontsize=12,
    )
    fig.savefig(output / "statistics.png", dpi=160)
    plt.close(fig)


def main():
    """执行完整实验并把重放配置、全部试验结果和科学图保存在独立目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    output = args.output or Path("artifacts/directions") / uuid.uuid4().hex[:12]
    output.mkdir(parents=True, exist_ok=False)
    _setup_font()
    reports, examples = [], {}
    for case_index, (name, config) in enumerate(scenarios()):
        folder = output / f"case-{case_index:02d}"
        folder.mkdir()
        report = {"name": name, "config": config, "trials": []}
        for trial in range(args.trials):
            cfg = copy.deepcopy(config)
            cfg["simulation"]["noise_seed"] = indexed_seed(
                20261026, f"direction-{case_index}", trial
            )
            if trial == 0:
                cfg["source"]["record_boundary"] = str((folder / "observations").resolve())
                (folder / "simulation.json").write_text(
                    json.dumps(cfg, ensure_ascii=False, indent=2)
                )
            run = build_run(cfg)
            direct = list(run.iter_results())[0]
            results, scores = {}, {}
            for algorithm in ALGORITHMS:
                stage = replace(run.processor.steps["angle"], algorithm=algorithm)
                processor = run.processor.with_step("angle", stage)
                branch = RadarRun(
                    MemorySource([direct.input_block]),
                    processor,
                    cpi_pulses=64,
                    output=folder / algorithm if trial == 0 else None,
                )
                result = list(branch.iter_results())[0]
                np.testing.assert_array_equal(result.rdm.data, direct.rdm.data)
                np.testing.assert_array_equal(result.cfar.detections, direct.cfar.detections)
                np.testing.assert_array_equal(
                    result.cfar.threshold_power, direct.cfar.threshold_power
                )
                scores[algorithm] = score(result, cfg)
                results[algorithm] = result
                if trial == 0:
                    replay = list(
                        RadarRun(
                            RecordedSource(folder / "observations", block_pulses=13),
                            processor,
                            cpi_pulses=64,
                        ).iter_results()
                    )[0]
                    assert result.detections == replay.detections
                    np.testing.assert_array_equal(result.rdm.data, replay.rdm.data)
                    replay_cfg = copy.deepcopy(cfg)
                    replay_cfg["source"] = {
                        "kind": "recorded",
                        "path": str((folder / "observations").resolve()),
                        "block_pulses": 13,
                    }
                    replay_cfg["plugins"]["angle"]["algorithm"] = algorithm
                    (folder / f"replay-{algorithm}.json").write_text(
                        json.dumps(replay_cfg, ensure_ascii=False, indent=2)
                    )
            report["trials"].append(
                {"trial": trial, "seed": cfg["simulation"]["noise_seed"], "algorithms": scores}
            )
            if trial == 0:
                examples[name] = (cfg, results)
        report["statistics"] = {
            algorithm: binomial_summary(
                sum(t["algorithms"][algorithm]["complete_correct"] for t in report["trials"]),
                args.trials,
            )
            for algorithm in ALGORITHMS
        }
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        reports.append(report)
        print(name, {key: value for key, value in report["statistics"].items()}, flush=True)
    draw_maps(examples, output)
    phase = draw_phase(examples["PD 单目标"], output)
    draw_statistics(reports, output)
    summary = {
        "experiment_version": 1,
        "radarforge": version("radarforge"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "trials_per_case": args.trials,
        "independent_simulations": args.trials * len(reports),
        "algorithms_on_same_observations": list(ALGORITHMS),
        "phase": phase,
        "cases": [{"name": r["name"], "statistics": r["statistics"]} for r in reports],
        "limitations": [
            "角度网格 2°，不是连续角估计精度",
            "平面 +x 半空间为先验，不能从观测消除镜像",
            "相干双目标未采用二维空间平滑，不能保证 MUSIC 恢复两个源",
            "分量残差门控未标定 Pfa；参考 SNR 不是输出点迹的真实 SNR",
            "当前实验不证明实测或任意背景下的性能",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(output.resolve(), flush=True)


if __name__ == "__main__":
    main()
