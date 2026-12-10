"""检测与父候选的完整链路对照：新独立种子、分支分别标定、失败保留。"""

import argparse
import copy
import hashlib
import json
import runpy
import uuid
from importlib.metadata import version
from pathlib import Path

import numpy as np

from radarforge import (
    AdaptiveEnergyDetector,
    CandidateSelector,
    RadarRun,
    RecordedSource,
    apply_component_calibration,
    binomial_summary,
    binomial_upper_summary,
    calibrate_component_threshold,
    indexed_seed,
    save_recording,
)
from radarforge.config import build_run
from radarforge.plotting import _setup_font

BASE = runpy.run_path(Path(__file__).with_name("33_weighted_components.py"))
LABELS = ("baseline", "ranked", "adaptive", "adaptive_ranked")
NAMES = ("单通道／功率排序", "单通道／背景比排序", "白化检测／功率排序", "白化检测／背景比排序")
NULLS = ("single", "noise", "single-slow", "noise-slow", "single-contaminated")
SCENARIOS = (*NULLS, "two", "slow", "low", "asymmetric")
CFAR_PFA_REFERENCE = (1 + 5 / 112) ** (-112)


def write(path, value):
    """严格 JSON 落盘；不把未知失败写成 NaN 或成功。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def acquire(case, index, stream):
    """完整前端只生成一份实际观测；四分支不读取目标真值。"""
    cfg, background = BASE["configuration"](case)
    cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, index, stream)
    if case.endswith("-low"):
        cfg["noise"]["snr_db"] = -35
    if case.endswith("-asymmetric"):
        v = np.exp(0.23j * np.arange(8) ** 2)
        matrix = 0.08 * np.eye(8) + 0.92 * v[:, None] * v[None].conj()
        cfg["frontend"]["noise"]["channel_correlation"] = [
            [[float(x.real), float(x.imag)] for x in row] for row in matrix
        ]
    cfg["plugins"]["association"].update(
        min_component_ratio_db=0.0, background={**background, "doppler_half_width": 1}
    )
    run = build_run(cfg)
    source = list(run.iter_results())[0]
    baseline = run.processor.with_step("candidates", CandidateSelector())
    adaptive = baseline.with_step(
        "detector",
        AdaptiveEnergyDetector(
            tuple(background["range_indices"]),
            guard_bins=4 if case.startswith("pd-") else 2,
            pfa=CFAR_PFA_REFERENCE,
        ),
    )
    ranked = CandidateSelector("background_ratio", "power")
    return (
        cfg,
        {
            "baseline": baseline,
            "ranked": baseline.with_step("candidates", ranked),
            "adaptive": adaptive,
            "adaptive_ranked": adaptive.with_step("candidates", ranked),
        },
        source,
    )


def score(result, targets):
    """只在独立评估中读取真值；分开记录 CFAR 门内与父候选门内漏失。"""
    assessment = BASE["score"](result, targets)
    selection = result.candidate_selection
    middle = float(np.mean(result.input_block.pulse_times_s))
    gates = [
        (
            abs(result.rdm.range_axis_m[None] - t["range_m"] - t["radial_velocity_mps"] * middle)
            <= 50
        )
        & (abs(result.rdm.velocity_axis_mps[:, None] - t["radial_velocity_mps"]) <= 6)
        for t in targets
    ]
    indices = selection.indices
    assessment.update(
        cfar_gate_missed=any(not np.any(result.cfar.detections & gate) for gate in gates),
        parent_gate_missed=any(not np.any(gate[indices[:, 0], indices[:, 1]]) for gate in gates),
        parent_records_truncated=selection.truncated_count > 0,
        selection=selection.describe(),
        detector_unavailable=0
        if result.cfar.metadata is None
        else (
            result.cfar.metadata["insufficient_cells"]
            + result.cfar.metadata["ill_conditioned_cells"]
        ),
    )
    return assessment


def calibrate(
    mode,
    count,
    root,
    *,
    acquisition=acquire,
    labels=LABELS,
    stream="detection-candidates-calibration-v1",
    script_path=Path(__file__),
):
    """冻结五类分布的有限样本报告；每个分支单独约束完整候选链。"""
    scores = {label: {} for label in labels}
    references, scopes, seeds = {}, {}, {}
    for suffix in NULLS:
        case = f"{mode}-{suffix}"
        seeds[case] = []
        for label in labels:
            scores[label][case] = []
        for index in range(count):
            cfg, processors, source = acquisition(case, index, stream)
            seeds[case].append(cfg["simulation"]["noise_seed"])
            for label, processor in processors.items():
                result = processor.process(source.input_block)
                scores[label][case].append(score(result, cfg["targets"])["max_extra_ratio_db"])
                references.setdefault(label, (processor, source.input_block))
            if index == 0:
                declared = copy.deepcopy(cfg)
                declared["simulation"].pop("noise_seed")
                scopes[case] = {"configuration": declared, "matching_gates": [50, 6, 2]}
        print(f"calibration {case}: {count}", flush=True)
    reports = {}
    for label in labels:
        reports[label] = calibrate_component_threshold(
            *references[label],
            scores[label],
            scope=scopes,
            provenance={
                "seed_algorithm": "radarforge-trial-seed-v1",
                "root_seed": 2026,
                "stream": stream,
                "seeds": seeds,
                "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
                "engine_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scoring_sha256": hashlib.sha256(
                    Path(__file__).with_name("33_weighted_components.py").read_bytes()
                ).hexdigest(),
            },
        )
        write(root / f"{mode}-{label}-calibration.json", reports[label])
    return reports


def replay_configuration(cfg, processor, folder, label, certificate):
    """导出工作台直接可读的配置，绑定实际观测和原始报告。"""
    candidate = copy.deepcopy(cfg)
    candidate["source"] = {
        "kind": "recorded",
        "path": str((folder / "capture").resolve()),
        "block_pulses": 3,
    }
    candidate["plugins"]["candidates"] = {
        "kind": "candidates",
        **processor.steps["candidates"].describe()["parameters"],
    }
    if "detector" in processor.steps:
        candidate["plugins"]["detector"] = {
            "kind": "adaptive_energy",
            **processor.steps["detector"].describe()["parameters"],
        }
    candidate["plugins"]["association"] = {
        "kind": "spatial_components",
        **processor.steps["association"].describe()["parameters"],
    }
    candidate["threshold_calibration"] = {
        "path": str(
            (folder.parents[1] / f"{folder.name.split('-')[0]}-{label}-calibration.json").resolve()
        ),
        "sha256": certificate["sha256"],
    }
    return candidate


def trial(
    case,
    index,
    certificates,
    folder=None,
    *,
    acquisition=acquire,
    stream="detection-candidates-validation-v1",
):
    """独立验证观测，改变检测与筛选时仍保持同一复数 RDM。"""
    cfg, processors, source = acquisition(case, index, stream)
    results = {}
    if folder is not None:
        folder.mkdir(parents=True)
        save_recording(folder / "capture", [source.input_block])
    for label, baseline in processors.items():
        processor = apply_component_calibration(baseline, certificates[label])
        result = processor.process(source.input_block)
        np.testing.assert_array_equal(result.rdm.data, source.rdm.data)
        results[label] = score(result, cfg["targets"])
        if folder is not None:
            replay = list(
                RadarRun(
                    RecordedSource(folder / "capture", block_pulses=3),
                    processor,
                    cpi_pulses=32,
                    output=folder / label,
                ).iter_results()
            )[0]
            assert replay.detections == result.detections
            assert replay.candidate_selection.describe() == result.candidate_selection.describe()
            np.testing.assert_array_equal(replay.detection_power, result.detection_power)
            write(
                folder / f"{label}.json",
                replay_configuration(cfg, processor, folder, label, certificates[label]),
            )
    return {"seed": cfg["simulation"]["noise_seed"], "results": results}


def summarize(records, in_scope, *, labels=LABELS):
    """以独立 CPI 为单位；异常保留分母，独立验证上界按未知事件处理。"""
    result = {}
    for label in labels:
        known = [row["results"][label] for row in records if "results" in row]
        failed = len(records) - len(known)
        result[label] = {
            name: binomial_summary(sum(row[name] for row in known), len(known))
            for name in (
                "complete_correct",
                "extra_assigned",
                "missed",
                "cfar_gate_missed",
                "parent_gate_missed",
                "parent_records_truncated",
            )
        }
        result[label].update(
            attempted_trials=len(records),
            failed_trials=failed,
            unknown_events=failed,
            rate_scope="rate 为已完成试验比例；失败数另列，单侧上界按失败均发生事件计算",
            validation_upper=binomial_upper_summary(
                sum(row["extra_assigned"] for row in known) + failed,
                len(records),
                confidence=1 - 0.05 / len(NULLS) if in_scope else 0.95,
            ),
        )
    return result


def draw(root, report):
    """显示完整链路的失败环节；不将背景比、额外赋角率或参考 Pfa 混作 SNR。"""
    import matplotlib.pyplot as plt

    _setup_font()
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    metrics = ("extra_assigned", "cfar_gate_missed", "parent_gate_missed", "complete_correct")
    titles = ("额外赋角率", "CFAR 门内漏失", "父候选门内漏失", "完整正确率")
    colors = ("#7f8a99", "#d29132", "#397ec0", "#008b8c")
    names = (
        "单目标",
        "纯噪声",
        "相关单目标",
        "相关纯噪声",
        "训练区含目标",
        "相干双目标",
        "相关双目标",
        "低参考 SNR",
        "非对称背景",
    )
    for row, mode in enumerate(("pd", "fmcw")):
        cases = [case for case in report["cases"] if case["mode"] == mode]
        x = np.arange(len(cases))
        for col, (metric, title) in enumerate(zip(metrics, titles, strict=True)):
            ax = axes[row, col]
            for j, (label, name, color) in enumerate(zip(LABELS, NAMES, colors, strict=True)):
                stats = [c["summary"][label][metric] for c in cases]
                # 未完成的试验不是零事件；全部失败时不绘制观测比例点。
                y = np.array([np.nan if s["rate"] is None else s["rate"] for s in stats]) * 100
                ax.plot(x + (j - 1.5) * 0.15, y, "o", color=color, label=name, markersize=4)
                if metric == "extra_assigned":
                    upper = (
                        np.array(
                            [c["summary"][label]["validation_upper"]["upper_bound"] for c in cases]
                        )
                        * 100
                    )
                    ax.vlines(x + (j - 1.5) * 0.15, y, upper, color=color, alpha=0.4)
                    missing = ~np.isfinite(y)
                    ax.plot(
                        (x + (j - 1.5) * 0.15)[missing],
                        upper[missing],
                        "x",
                        color=color,
                    )
                for i, c in enumerate(cases):
                    if c["summary"][label]["failed_trials"]:
                        ax.annotate(
                            "含未知失败", (x[i], y[i] if np.isfinite(y[i]) else 100), fontsize=7
                        )
            ax.set(
                title=f"{mode.upper()}｜{title}",
                xticks=x,
                xticklabels=names[: len(cases)],
                ylabel="独立采集比例 / %",
            )
            ax.tick_params(axis="x", rotation=40)
            ax.grid(alpha=0.2)
            if metric == "extra_assigned":
                ax.axhline(5, color="#b14e60", linestyle="--")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("同观测四分支、分别标定｜前五类声明分布，其余保留为模型外验证")
    fig.text(
        0.5,
        0.02,
        "10 GHz / 2 MHz / 8 阵元 / 32 脉冲；参考 SNR −20 dB（低参考 −35 dB）\n"
        f"标定 {report['calibration_trials']} / 场景；验证 {report['trials']} / 场景；"
        f"RadarForge {report['version']}；生成 {report['script_sha256'][:8]}",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(root / "detection-validation.png", dpi=160)
    plt.close(fig)


def draw_mechanism(root, report, *, output=None):
    """预先固定相关单目标的首份观测；查看检测统计量与进入测角的父单元。"""
    import matplotlib.pyplot as plt

    _setup_font()
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    colors = ("#7f8a99", "#d29132", "#397ec0", "#008b8c")
    for row, mode in enumerate(("pd", "fmcw")):
        folder = root / "observations" / f"{mode}-single-slow"
        results = {}
        for label in LABELS:
            cfg = json.loads((folder / f"{label}.json").read_text())
            results[label] = list(build_run(cfg).iter_results())[0]
        for col, label in enumerate(("baseline", "adaptive")):
            result = results[label]
            d = int(np.argmin(abs(result.rdm.velocity_axis_mps - 10)))
            axis = result.rdm.range_axis_m
            ax = axes[row, col]
            for values, name, style in (
                (result.detection_power[d], "检测统计量", "-"),
                (result.cfar.threshold_power[d], "检测门限", "--"),
            ):
                good = (values > 0) & np.isfinite(values)
                display = np.full(values.shape, np.nan)
                display[good] = 10 * np.log10(values[good])
                # 不跨越参考不足的区域连线，避免将缺失统计量画成插值功率。
                ax.plot(axis, display, style, label=name)
            ax.axvline(750, color="#a34560", alpha=0.6, label="初始真值距离（仅评估）")
            ax.set(
                title=f"{mode.upper()}｜{NAMES[LABELS.index(label)]}",
                xlabel="距离 / m",
                ylabel="功率 / dB re 1 归一化功率单位",
            )
            ax.text(
                0.03,
                0.04,
                f"速度切片 {result.rdm.velocity_axis_mps[d]:.2f} m/s",
                transform=ax.transAxes,
            )
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(alpha=0.2)
        ax = axes[row, 2]
        for j, (label, color) in enumerate(zip(LABELS, colors, strict=True)):
            result = results[label]
            indices = result.candidate_selection.indices
            ax.scatter(
                result.rdm.range_axis_m[indices[:, 1]],
                result.rdm.velocity_axis_mps[indices[:, 0]],
                marker=("o", "x", "s", "+")[j],
                s=75 - 10 * j,
                facecolors="none" if j in (0, 2) else color,
                edgecolors=color if j in (0, 2) else None,
                color=color if j in (1, 3) else None,
                label=f"{NAMES[j]}：{len(indices)} 个",
            )
        ax.scatter([750], [10], marker="*", color="#a34560", s=90, label="初始真值（仅评估）")
        ax.set(
            title="进入测角的父单元（每分支最多 4 个）", xlabel="距离 / m", ylabel="速度 / (m/s)"
        )
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.suptitle("检测与父记录保留｜各体制相关单目标的第 0 次独立验证采集")
    fig.text(
        0.5,
        0.01,
        "四分支复数 RDM 相同；白化功率具有相同量纲，但不是单通道接收功率。\n"
        f"首份观测固定选择；RadarForge {report['version']}；生成 {report['script_sha256'][:8]}；"
        f"绘制 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]}",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig((root if output is None else output) / "detection-mechanism.png", dpi=160)
    plt.close(fig)


def main():
    """固定预算与新种子流后运行，不根据验证结果调整门限或丢弃失败。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-trials", type=int, default=256)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("artifacts/detection-candidates"))
    args = parser.parse_args()
    if args.calibration_trials < 128 or args.trials < 1:
        parser.error("五场景标定至少 128 次，验证至少 1 次")
    root = args.output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    report = dict(
        status="running",
        calibration_trials=args.calibration_trials,
        trials=args.trials,
        version=version("radarforge"),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed_streams={
            "calibration": "detection-candidates-calibration-v1",
            "validation": "detection-candidates-validation-v1",
        },
        cfar_pfa_iid_reference=CFAR_PFA_REFERENCE,
        calibration={},
        cases=[],
    )
    sources = root / "generation-source"
    sources.mkdir()
    for name in ("33_weighted_components.py", Path(__file__).name):
        (sources / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    write(root / "report.json", report)
    print(root, flush=True)
    try:
        for mode in ("pd", "fmcw"):
            report["calibration"][mode] = calibrate(mode, args.calibration_trials, root)
            write(root / "report.json", report)
        for mode in ("pd", "fmcw"):
            for suffix in SCENARIOS:
                case = f"{mode}-{suffix}"
                records = []
                for index in range(args.trials):
                    try:
                        records.append(
                            trial(
                                case,
                                index,
                                report["calibration"][mode],
                                root / "observations" / case if index == 0 else None,
                            )
                        )
                    except Exception as exc:
                        records.append({"trial": index, "error": f"{type(exc).__name__}: {exc}"})
                report["cases"].append(
                    dict(
                        mode=mode,
                        case=case,
                        in_scope=suffix in NULLS,
                        records=records,
                        summary=summarize(records, suffix in NULLS),
                    )
                )
                write(root / "report.json", report)
                print(
                    f"validation {case}: {len(records)}; "
                    f"failures {sum('error' in r for r in records)}",
                    flush=True,
                )
        report["status"] = "completed"
        write(root / "report.json", report)
        draw(root, report)
        draw_mechanism(root, report)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write(root / "report.json", report)
        raise


if __name__ == "__main__":
    main()
