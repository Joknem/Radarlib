"""相关背景下的同观测分量对照：独立标定/验证、失败分母及完整前端回放。

标定目标是每 CPI 出现额外赋角点迹的概率；它不同于 CFAR 每单元 Pfa。
标定集与验证集使用不同具名种子。真实目标仅进入独立评分，不传给处理器。
"""

import argparse
import copy
import json
import uuid
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from radarforge import RadarRun, RecordedSource, SpatialCellResolver
from radarforge.config import build_run, load_config
from radarforge.evaluation import binomial_summary, indexed_seed, match_points
from radarforge.plotting import _setup_font


def configuration(case):
    """固定物理参数与算法假设；短训练、污染和低 SNR 保留为模型外验证。"""
    cfg = load_config(Path(__file__).parent / "configs/pd_components.toml")
    mode = "fmcw" if case.startswith("fmcw") else "pd"
    cfg["radar"]["n_pulses"] = 32
    if mode == "fmcw":
        cfg["radar"] = dict(
            mode="fmcw",
            fc_hz=10e9,
            bandwidth_hz=2e6,
            chirp_duration_s=40e-6,
            chirp_period_s=50e-6,
            n_chirps=32,
            fs_adc_hz=2e6,
        )
    cfg["processor"]["max_detections"] = 4
    # 场景使用完整名称匹配，slow（慢时间相关）不是 low（低 SNR）。
    cfg["noise"]["snr_db"] = -35 if case == "fmcw-low" else -20
    cfg["frontend"] = {
        "noise": {
            "kind": "correlated_noise",
            "channel_correlation": (0.08 * np.eye(8) + 0.92 * np.ones((8, 8))).tolist(),
            "slow_taps": [1, 0.8] if "slow" in case else [1],
        }
    }
    if "single" in case:
        cfg["targets"] = cfg["targets"][:1]
    if "noise" in case:
        cfg["targets"] = []
    if "contaminated" in case:
        cfg["targets"].append(
            dict(
                range_m=1400,
                radial_velocity_mps=10,
                azimuth_deg=5,
                complex_scattering={"real": 3, "imag": 0},
            )
        )
    # 上游候选保持完全相同；只有 association 的度量和显式门限变化。
    background = dict(
        range_indices=list(range(128, 160) if mode == "pd" else range(20, 40)),
        guard_bins=4,
        shrinkage=0.05,
    )
    # 候选生成也需要匹配相关背景。这里是慢时间快拍参考，分解另取 RDM 参考。
    if "raw-candidates" not in case:
        cfg["plugins"]["noise_reference"] = {"kind": "range_noise_reference", **background}
    if "short" in case:
        background["range_indices"] = background["range_indices"][:2]
    return cfg, background


def score(result, targets):
    """预先固定坐标门限，一对一匹配；每次独立 CPI 是一个统计重复。"""
    middle = float(np.mean(result.input_block.pulse_times_s))
    truth = [
        [
            t["range_m"] + t["radial_velocity_mps"] * middle,
            t["radial_velocity_mps"],
            t["azimuth_deg"],
        ]
        for t in targets
    ]
    points = [p for p in result.detections if p.azimuth_deg is not None]
    match = match_points(
        truth, [[p.range_m, p.velocity_mps, p.azimuth_deg] for p in points], [50, 6, 2]
    )
    extra = [points[i].component_ratio_db for i in match["unassigned"]]
    return dict(
        complete_correct=not match["missed"] and not match["unassigned"],
        extra_assigned=bool(match["unassigned"]),
        missed=bool(match["missed"]),
        max_extra_ratio_db=max(extra) if extra else None,
        background_unavailable=any(
            p.association_status == "background_unavailable" for p in result.detections
        ),
        matching=match,
        parent_records_truncated=any("检测记录按功率截断" in flag for flag in result.quality_flags),
        points=[asdict(p) for p in result.detections],
    )


def trial(case, index, stream, thresholds, folder=None):
    """生成一份完整采集，四分支共用实际观测，首份观测保存并换块长回放。"""
    cfg, background = configuration(case)
    cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, index, stream)
    if folder is not None:
        folder.mkdir(parents=True)
        cfg["source"]["record_boundary"] = str((folder / "capture").resolve())
    run = build_run(cfg)
    source = list(run.iter_results())[0]
    results = {}
    for label, threshold in thresholds.items():
        stage = SpatialCellResolver(
            min_component_ratio_db=threshold,
            background=background if label.startswith("weighted") else None,
        )
        processor = run.processor.with_step("association", stage)
        if folder is None:
            result = processor.process(source.input_block)
        else:
            result = list(
                RadarRun(
                    RecordedSource(folder / "capture", block_pulses=3),
                    processor,
                    cpi_pulses=32,
                    output=folder / label,
                ).iter_results()
            )[0]
            direct = processor.process(source.input_block)
            assert result.detections == direct.detections
            np.testing.assert_array_equal(result.rdm.data, direct.rdm.data)
            replay = copy.deepcopy(cfg)
            replay["source"] = {
                "kind": "recorded",
                "path": str((folder / "capture").resolve()),
                "block_pulses": 3,
            }
            replay["plugins"]["association"] = {
                "kind": "spatial_components",
                **stage.describe()["parameters"],
            }
            (folder / f"{label}.json").write_text(
                json.dumps(replay, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        np.testing.assert_array_equal(result.rdm.data, source.rdm.data)
        np.testing.assert_array_equal(result.cfar.detections, source.cfar.detections)
        np.testing.assert_array_equal(result.cfar.threshold_power, source.cfar.threshold_power)
        results[label] = score(result, cfg["targets"])
        if folder is not None:
            results[label]["association"] = [
                None if s is None else s.spatial_metadata.get("association")
                for s in result.angle_spectra
            ]
    return dict(seed=cfg["simulation"]["noise_seed"], results=results)


def calibrate(mode, count):
    """仅使用单目标训练集选择 95% 经验分位，不查看验证结果调整门限。"""
    records = [
        trial(f"{mode}-single", i, "component-calibration", {"white": 0, "weighted": 0})
        for i in range(count)
    ]
    selected = {}
    for label in ("white", "weighted"):
        values = [r["results"][label]["max_extra_ratio_db"] for r in records]
        # 没有额外输出的 CPI 也在分母中，记为不可能超过非负门限。
        samples = np.array([-1 if v is None else v for v in values])
        selected[label] = float(
            max(0, np.nextafter(np.quantile(samples, 0.95, method="higher"), np.inf))
        )
    return dict(
        training_case=f"{mode}-single",
        independent_trials=count,
        target_extra_assigned_rate=0.05,
        thresholds_db=selected,
        records=records,
    )


def summarize(records, labels):
    """不把运行异常或参考不可用从分母删除。"""
    output = {}
    for label in labels:
        stats = {}
        for metric in (
            "complete_correct",
            "extra_assigned",
            "missed",
            "background_unavailable",
            "parent_records_truncated",
        ):
            values = [
                r.get("results", {}).get(label, {}).get(metric, metric == "missed") for r in records
            ]
            stats[metric] = binomial_summary(sum(values), len(values))
        stats["failed_trials"] = sum("error" in r for r in records)
        output[label] = stats
    return output


def draw(root, report):
    """显示独立试验区间、失败与参考矩阵；谱/分量比不称为 SNR。"""
    import matplotlib.pyplot as plt

    _setup_font()
    labels = list(report["cases"][0]["summary"])
    names = {
        "white10": "无权重 / 10 dB",
        "weighted10": "观测加权 / 10 dB",
        "white_cal": "无权重 / 独立标定",
        "weighted_cal": "观测加权 / 独立标定",
    }
    cases = {
        "pd-single": "PD 单目标",
        "fmcw-single": "FMCW 单目标",
        "pd-two": "PD 相干双目标",
        "fmcw-two": "FMCW 相干双目标",
        "pd-slow": "PD 慢时间相关",
        "pd-contaminated": "PD 训练区有目标",
        "pd-short": "PD 训练不足",
        "pd-noise": "PD 纯噪声",
        "fmcw-low": "FMCW 低 SNR",
        "pd-raw-candidates": "PD 候选未预白化",
    }
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), layout="constrained")
    x = np.arange(len(report["cases"]))
    for i, label in enumerate(labels):
        for ax, metric, title in zip(
            axes,
            ("complete_correct", "extra_assigned"),
            (
                "完整正确率（所有目标且无额外赋角点迹）",
                "每 CPI 额外赋角点迹率（不是 CFAR 每单元 Pfa）",
            ),
            strict=True,
        ):
            values = [c["summary"][label][metric] for c in report["cases"]]
            y = np.array([v["rate"] for v in values])
            interval = np.array([v["interval"] for v in values]).T
            ax.errorbar(
                x + (i - 1.5) * 0.16,
                y,
                yerr=[y - interval[0], interval[1] - y],
                fmt="o",
                capsize=3,
                label=names[label],
            )
            ax.set(title=title, ylim=(-0.05, 1.05), ylabel="比例 / Wilson 95% 区间")
            ax.set_xticks(x, [cases[c["name"]] for c in report["cases"]], rotation=20)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.suptitle(
        f"RadarForge {version('radarforge')} · 10 GHz / 2 MHz 带宽 · "
        "8 通道 / 32 脉冲 / 空间相关 ρ=0.92\n"
        "固定参考功率 1；参考输入 SNR −20 dB（low 为 −35 dB）；"
        f"每场景 {report['trials']} 个独立完整采集\n"
        "每 CPI 最多 4 个父检测；训练不足时保留未赋角检测，不计为额外赋角"
    )
    fig.savefig(root / "statistics.png", dpi=150)
    plt.close(fig)
    first = report["cases"][0]["records"][0].get("results", {})
    info = next(
        (
            a
            for a in first.get("weighted10", {}).get("association", [])
            if a and a.get("background_metadata", {}).get("status") == "available"
        ),
        None,
    )
    if info is not None:
        ref = info["background_metadata"]["reference"]
        matrix = np.asarray(ref["matrix_real"]) + 1j * np.asarray(ref["matrix_imag"])
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
        for ax, data, title in (
            (axes[0], abs(matrix) / np.max(abs(matrix)), "观测 RDM 背景幅值 / 相对最大值"),
            (axes[1], np.angle(matrix), "背景互相关相位 / rad"),
        ):
            im = ax.imshow(
                data,
                cmap="twilight" if ax is axes[1] else "viridis",
                vmin=-np.pi if ax is axes[1] else 0,
                vmax=np.pi if ax is axes[1] else 1,
            )
            fig.colorbar(im, ax=ax)
            ax.set(title=title, xlabel="通道", ylabel="通道")
        for label in ("white10", "weighted10"):
            a = next(
                (
                    a
                    for a in first[label].get("association", [])
                    if a and a.get("component_ratio_db")
                ),
                None,
            )
            if a:
                axes[2].plot(
                    a["candidate_angles_deg"], a["component_ratio_db"], "o-", label=names[label]
                )
        axes[2].axhline(10, ls="--", color="gray", label="10 dB 工程门限")
        axes[2].set(title="同一候选的分量残差比（非 SNR）", xlabel="方位 / °", ylabel="dB")
        axes[2].legend()
        fig.suptitle(
            f"RadarForge {version('radarforge')} · PD 单目标 · 10 GHz / 2 MHz · 8 通道 / 32 脉冲\n"
            f"同一实际观测；Doppler {info['background_metadata']['doppler_hz'][0]:.2f} Hz；"
            f"{len(ref['metadata']['range_indices'])} 个训练距离格；输入参考 SNR −20 dB"
        )
        fig.savefig(root / "background.png", dpi=150)
        plt.close(fig)


def main():
    """标定先完成并落盘，再开启独立验证；所有配置、种子和失败记录保留。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--calibration-trials", type=int, default=64)
    args = parser.parse_args()
    if min(args.trials, args.calibration_trials) < 2:
        parser.error("独立试验次数至少为 2")
    root = (Path("artifacts/weighted-components") / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    calibration = {mode: calibrate(mode, args.calibration_trials) for mode in ("pd", "fmcw")}
    (root / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = dict(
        version=version("radarforge"), trials=args.trials, calibration=calibration, cases=[]
    )
    for case in (
        "pd-single",
        "fmcw-single",
        "pd-two",
        "fmcw-two",
        "pd-slow",
        "pd-contaminated",
        "pd-short",
        "pd-noise",
        "fmcw-low",
        "pd-raw-candidates",
    ):
        mode = "fmcw" if case.startswith("fmcw") else "pd"
        calibrated = calibration[mode]["thresholds_db"]
        thresholds = {
            "white10": 10.0,
            "weighted10": 10.0,
            "white_cal": calibrated["white"],
            "weighted_cal": calibrated["weighted"],
        }
        records = []
        for i in range(args.trials):
            try:
                records.append(
                    trial(
                        case, i, "component-validation", thresholds, root / case if i == 0 else None
                    )
                )
            except Exception as error:
                records.append(dict(trial=i, error=f"{type(error).__name__}: {error}"))
        entry = dict(
            name=case,
            configuration=configuration(case)[0],
            background=configuration(case)[1],
            thresholds=thresholds,
            records=records,
            summary=summarize(records, thresholds),
        )
        report["cases"].append(entry)
        (root / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            json.dumps({"case": case, "summary": entry["summary"]}, ensure_ascii=False), flush=True
        )
    draw(root, report)
    print(json.dumps({"output": str(root), "trials": args.trials}, ensure_ascii=False))


if __name__ == "__main__":
    main()
