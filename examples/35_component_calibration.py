"""完整 PD/FMCW 的分场景有限样本标定与独立验证。

每次独立采集生成一个 CPI，所有分支共享同一实际距离像。真值只进入固定
门控评分；不改变候选或拟合。报告含失败、漏检、截断和置信上界，禁止用
验证结果重新调门限。图和正式记录保存在 Git 忽略的 artifacts/。
"""

import argparse
import copy
import hashlib
import json
import runpy
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np

from radarforge import (
    RadarRun,
    RecordedSource,
    SpatialCellResolver,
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
NULLS = ("single", "noise", "single-slow", "single-contaminated")
LABELS = ("fixed_10db", "empirical_single", "stratified_tolerance")
CASE_NAMES = {
    "single": "单目标",
    "noise": "纯噪声",
    "single-slow": "相关单目标",
    "single-contaminated": "训练区含目标",
    "two": "相干双目标",
    "slow": "相关双目标",
    "low": "低参考 SNR",
}


def write(path, value):
    """保存标准 JSON，异常/无定义量不得伪装成 NaN 数值。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def acquire(case, index, stream):
    """以稳定具名种子生成完整观测并通过 0 dB 基线，返回独立评估所需对象。"""
    cfg, background = BASE["configuration"](case)
    if case.endswith("-low"):
        cfg["noise"]["snr_db"] = -35
    cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, index, stream)
    stage = SpatialCellResolver(min_component_ratio_db=0.0, background=background)
    cfg["plugins"]["association"] = {"kind": "spatial_components", **stage.describe()["parameters"]}
    original = build_run(cfg)
    processor = original.processor
    run = RadarRun(original.source, processor, cpi_pulses=32)
    result = list(run.iter_results())[0]
    return cfg, processor, result


def calibrate(mode, trials, root):
    """四种声明场景使用各自独立采集；标定报告先落盘再开启验证。"""
    scores, scope, seeds = {}, {}, {}
    reference = None
    for suffix in NULLS:
        case = f"{mode}-{suffix}"
        scores[case], seeds[case] = [], []
        for i in range(trials):
            cfg, processor, result = acquire(case, i, "component-tolerance-calibration-v1")
            assessment = BASE["score"](result, cfg["targets"])
            scores[case].append(assessment["max_extra_ratio_db"])
            seeds[case].append(cfg["simulation"]["noise_seed"])
            if reference is None:
                reference = processor, result.input_block
            if i == 0:
                declared = copy.deepcopy(cfg)
                declared["simulation"].pop("noise_seed")
                scope[case] = {
                    "configuration": declared,
                    "matching_gates": {"range_m": 50, "velocity_mps": 6, "azimuth_deg": 2},
                }
        print(f"calibration {case}: {trials}", flush=True)
    report = calibrate_component_threshold(
        *reference,
        scores,
        scope=scope,
        provenance={
            "seed_algorithm": "radarforge-trial-seed-v1",
            "root_seed": 2026,
            "stream": "component-tolerance-calibration-v1",
            "seeds": seeds,
            "score_script_sha256": hashlib.sha256(
                Path(__file__).with_name("33_weighted_components.py").read_bytes()
            ).hexdigest(),
            "experiment_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    write(root / f"{mode}-calibration.json", report)
    # 旧方法仍只看单目标的经验 95% 分位；同一标定集用于公平对照。
    values = [-1 if v is None else v for v in scores[f"{mode}-single"]]
    empirical = float(max(0, np.nextafter(np.quantile(values, 0.95, method="higher"), np.inf)))
    return report, dict(
        zip(LABELS, (10.0, empirical, report["statistics"]["threshold"]), strict=True)
    )


def validate_trial(case, index, thresholds, report, folder=None):
    """固定门限只改变筛选；独立验证记录全部点迹和实际失败。"""
    cfg, baseline, source = acquire(case, index, "component-tolerance-validation-v1")
    base_score = BASE["score"](source, cfg["targets"])
    outputs = {}
    for label, threshold in thresholds.items():
        processor = (
            apply_component_calibration(baseline, report)
            if label == "stratified_tolerance"
            else baseline.with_step(
                "association",
                replace(baseline.steps["association"], min_component_ratio_db=threshold),
            )
        )
        result = processor.process(source.input_block)
        np.testing.assert_array_equal(source.rdm.data, result.rdm.data)
        np.testing.assert_array_equal(source.cfar.detections, result.cfar.detections)
        np.testing.assert_array_equal(source.cfar.threshold_power, result.cfar.threshold_power)
        assessment = BASE["score"](result, cfg["targets"])
        if assessment["extra_assigned"]:
            assert base_score["max_extra_ratio_db"] is not None
            assert base_score["max_extra_ratio_db"] >= threshold
        outputs[label] = assessment
        if folder is not None:
            if not folder.exists():
                folder.mkdir(parents=True)
                save_recording(folder / "capture", [source.input_block])
            replay = list(
                RadarRun(
                    RecordedSource(folder / "capture", block_pulses=3),
                    processor,
                    cpi_pulses=32,
                    output=folder / label,
                ).iter_results()
            )[0]
            assert replay.detections == result.detections
            np.testing.assert_array_equal(replay.rdm.data, result.rdm.data)
            configuration = copy.deepcopy(cfg)
            configuration["source"] = {
                "kind": "recorded",
                "path": str((folder / "capture").resolve()),
                "block_pulses": 3,
            }
            configuration["plugins"]["association"] = {
                "kind": "spatial_components",
                **processor.steps["association"].describe()["parameters"],
            }
            if label == "stratified_tolerance":
                configuration["threshold_calibration"] = {
                    "sha256": report["sha256"],
                    "path": str(
                        (folder.parents[1] / f"{case.split('-')[0]}-calibration.json").resolve()
                    ),
                }
            write(folder / f"{label}.json", configuration)
    return {
        "seed": cfg["simulation"]["noise_seed"],
        "results": outputs,
        "baseline_score": base_score["max_extra_ratio_db"],
    }


def summarize(records, *, in_scope):
    """已观测事件与未知失败分开，额外输出上界把未知全部按事件计入。"""
    output = {}
    confidence = 1 - 0.05 / len(NULLS) if in_scope else 0.95
    for label in LABELS:
        ok = [r["results"][label] for r in records if "results" in r]
        failed = len(records) - len(ok)
        stats = {
            key: binomial_summary(sum(r[key] for r in ok), len(ok))
            for key in (
                "complete_correct",
                "extra_assigned",
                "missed",
                "background_unavailable",
                "parent_records_truncated",
            )
        }
        events = sum(r["extra_assigned"] for r in ok)
        stats.update(
            attempted_trials=len(records),
            failed_trials=failed,
            validation_upper=binomial_upper_summary(
                events + failed, len(records), confidence=confidence
            ),
            unknown_events=failed,
        )
        output[label] = stats
    return output


def draw(root, report):
    """错误输出、完整正确率与门限并列；不隐藏保守门限造成的漏检。"""
    import matplotlib.pyplot as plt

    _setup_font()

    def rate_value(stats, key):
        value = stats[key]["rate"]
        return np.nan if value is None else value

    version = report["calibration"]["pd"]["report"]["code"]["package_version"]
    caption = (
        f"10 GHz / 2 MHz / 8 阵元 / 32 脉冲；参考输入 SNR −20 dB（低 SNR 组 −35 dB）｜"
        f"RadarForge {version} 开发源码｜采集脚本 {report['script_sha256'][:8]}"
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    colors = ["#737b8b", "#d48727", "#007e87"]
    names = ["固定 10 dB", "单目标经验分位", "分场景置信标定"]
    for row, mode in enumerate(("pd", "fmcw")):
        cases = [c for c in report["cases"] if c["mode"] == mode]
        x = np.arange(len(cases))
        for j, (label, color, name) in enumerate(zip(LABELS, colors, names, strict=True)):
            stats = [c["summary"][label] for c in cases]
            offset = x + (j - 1) * 0.22
            rate = [rate_value(s, "extra_assigned") for s in stats]
            upper = [s["validation_upper"]["upper_bound"] for s in stats]
            axes[row, 0].plot(offset, np.array(rate) * 100, "o", color=color, label=name)
            for position, low, high in zip(offset, rate, upper, strict=True):
                if np.isfinite(low):
                    axes[row, 0].plot(
                        [position, position], [100 * low, 100 * high], color=color, alpha=0.6
                    )
                else:
                    axes[row, 0].plot(position, 100 * high, "x", color=color)
            axes[row, 1].plot(
                offset,
                [100 * rate_value(s, "complete_correct") for s in stats],
                "o",
                color=color,
                label=name,
            )
        axes[row, 0].axhline(5, color="#aa4455", linestyle="--", label="5% 目标")
        for column, title in enumerate(
            ("额外赋角率与单侧验证上界", "完整正确率（无漏检且无额外赋角）")
        ):
            axes[row, column].set(
                title=f"{mode.upper()}｜{title}",
                ylabel="独立采集比例 / %",
                xticks=x,
                xticklabels=[CASE_NAMES[c["case"].removeprefix(mode + "-")] for c in cases],
            )
            axes[row, column].tick_params(axis="x", rotation=20)
            axes[row, column].grid(alpha=0.2)
        axes[row, 1].set_ylim(-3, 103)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("同一实际观测的三分支对照｜统计单位：独立完整 CPI", fontsize=16)
    fig.text(
        0.5,
        0.015,
        "前四类为声明场景：每体制/分支的每类上界 98.75%，联合置信水平至少 95%；"
        "其余为范围外验证（各 95%）。\n"
        "误赋角率不等于 CFAR 单元 Pfa；完整正确率需与漏检、失败分母一起解读。",
        ha="center",
        fontsize=10,
    )
    fig.text(0.5, 0.065, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(root / "validation.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mode in zip(axes, ("pd", "fmcw"), strict=True):
        calibration = report["calibration"][mode]
        cases = calibration["report"]["statistics"]["strata"]
        ax.bar(np.arange(len(cases)), [r["threshold"] for r in cases.values()], color="#6cadb2")
        ax.axhline(
            calibration["thresholds"]["stratified_tolerance"],
            color="#007e87",
            label="共同门限：各场景最大值",
        )
        ax.axhline(
            calibration["thresholds"]["empirical_single"],
            color="#d48727",
            linestyle="--",
            label="单目标经验门限",
        )
        ax.set(
            title=mode.upper(),
            ylabel="分量／残差噪声尺度比 / dB",
            xticks=np.arange(len(cases)),
            xticklabels=[CASE_NAMES[c.removeprefix(mode + "-")] for c in cases],
        )
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=9)
    fig.suptitle("有限样本与多场景约束提高门限；该比值不是接收 SNR")
    fig.text(0.5, 0.015, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(root / "thresholds.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, mode in zip(axes, ("pd", "fmcw"), strict=True):
        cases = [c for c in report["cases"] if c["mode"] == mode and c["in_scope"]]
        x = np.arange(len(cases))
        for label, color, name, offset in zip(
            LABELS[1:], colors[1:], names[1:], (-0.1, 0.1), strict=True
        ):
            rate = (
                np.array([rate_value(c["summary"][label], "extra_assigned") for c in cases]) * 100
            )
            upper = (
                np.array([c["summary"][label]["validation_upper"]["upper_bound"] for c in cases])
                * 100
            )
            ax.errorbar(
                x + offset,
                rate,
                yerr=[np.zeros(len(cases)), upper - rate],
                fmt="o",
                capsize=4,
                color=color,
                label=name,
            )
            missing = ~np.isfinite(rate)
            ax.plot((x + offset)[missing], upper[missing], "x", color=color)
            if label == "stratified_tolerance":
                for position, value in zip(x + offset, upper, strict=True):
                    ax.annotate(
                        f"上界 {value:.2f}%",
                        (position, value),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                    )
        ax.axhline(5, color="#aa4455", linestyle="--", label="5% 目标")
        ax.set(
            title=f"{mode.upper()}｜声明范围内的独立验证",
            ylabel="每 CPI 额外赋角率 / %",
            xticks=x,
            xticklabels=[CASE_NAMES[c["case"].removeprefix(mode + "-")] for c in cases],
            ylim=(
                -1,
                max(
                    26,
                    1.15
                    * max(
                        100 * c["summary"][label]["validation_upper"]["upper_bound"]
                        for c in cases
                        for label in LABELS[1:]
                    ),
                ),
            ),
        )
        ax.grid(alpha=0.2)
    axes[1].legend(loc="upper left", fontsize=9)
    fig.suptitle(
        "点为实测比例，叉号为无有效试验；竖线顶端为单侧精确上界\n"
        "每体制/分支四场景同时置信水平 ≥95%",
        fontsize=12,
    )
    fig.text(0.5, 0.015, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(root / "validation-bounds.png", dpi=160)
    plt.close(fig)


def main():
    """运行可复现正式实验；无效标定立即终止，验证失败保留为未知事件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-trials", type=int, default=128)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("artifacts/component-calibration"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    minimum = int(np.ceil(np.log(0.05 / len(NULLS)) / np.log1p(-0.05)))
    if args.calibration_trials < minimum:
        parser.error(f"四场景 5%/95% 标定每场景至少需要 {minimum} 次独立试验")
    root = args.output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    report = {
        "calibration": {},
        "cases": [],
        "status": "running",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    print(root, flush=True)
    try:
        for mode in ("pd", "fmcw"):
            certificate, thresholds = calibrate(mode, args.calibration_trials, root)
            report["calibration"][mode] = {"report": certificate, "thresholds": thresholds}
        for mode in ("pd", "fmcw"):
            item = report["calibration"][mode]
            for suffix in (*NULLS, "two", "slow", "low"):
                case = f"{mode}-{suffix}"
                records = []
                for index in range(args.trials):
                    try:
                        record = validate_trial(
                            case,
                            index,
                            item["thresholds"],
                            item["report"],
                            root / "observations" / case if index == 0 else None,
                        )
                    except Exception as exc:
                        record = {"trial": index, "error": f"{type(exc).__name__}: {exc}"}
                    records.append(record)
                in_scope = suffix in NULLS
                report["cases"].append(
                    {
                        "mode": mode,
                        "case": case,
                        "in_scope": in_scope,
                        "records": records,
                        "summary": summarize(records, in_scope=in_scope),
                    }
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
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write(root / "report.json", report)
        raise


if __name__ == "__main__":
    main()
