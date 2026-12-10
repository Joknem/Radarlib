"""背景结构约束与有限标定预算：完整 PD/FMCW 的成对独立实验。

原背景、邻频合并、邻频合并＋几何前后向平均分别重新标定。所有分支共享
实际观测；独立验证不调整门限。不满足背景对称假设的场景另行标注。
"""

import argparse
import copy
import hashlib
import json
import runpy
import uuid
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from radarforge import (
    RadarRun,
    RecordedSource,
    apply_component_calibration,
    binomial_summary,
    binomial_upper_summary,
    calibrate_component_threshold,
    calibrate_stratified_threshold,
    independent_mean_summary,
    indexed_seed,
    save_recording,
)
from radarforge.config import build_run
from radarforge.plotting import _setup_font

BASE = runpy.run_path(Path(__file__).with_name("35_component_calibration.py"))
LABELS = ("original", "pooled", "symmetric")
NULLS = BASE["NULLS"]
SCENARIOS = (*NULLS, "two", "slow", "low", "asymmetric")


def write(path, value):
    """输出可审计标准 JSON；未知事件不得写为 NaN。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def acquire(case, index, stream):
    """完整前端产生一个独立 CPI，三分支仅改变显式分量背景估计。"""
    cfg, background = BASE["BASE"]["configuration"](case)
    cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, index, stream)
    if case.endswith("-low"):
        cfg["noise"]["snr_db"] = -35
    if case.endswith("-asymmetric"):
        # 非线性阵元相位使通道协方差不具共轭中心对称性，单位对角仍为 1。
        vector = np.exp(0.23j * np.arange(8) ** 2)
        matrix = 0.08 * np.eye(8) + 0.92 * vector[:, None] * vector[None, :].conj()
        cfg["frontend"]["noise"]["channel_correlation"] = [
            [[float(x.real), float(x.imag)] for x in row] for row in matrix
        ]
    cfg["plugins"]["association"].update(min_component_ratio_db=0.0, background=background)
    run = build_run(cfg)
    result = list(run.iter_results())[0]
    processors = {"original": run.processor}
    for label in LABELS[1:]:
        stage = run.processor.steps["association"]
        bg = replace(stage.background, doppler_half_width=1, forward_backward=label == "symmetric")
        processors[label] = run.processor.with_step("association", replace(stage, background=bg))
    return cfg, processors, result


def calibrate(mode, count, root):
    """每种处理器分别冻结四场景报告，增加标定样本减少分位估计不确定性。"""
    scores = {label: {} for label in LABELS}
    references = {}
    scopes = {}
    seeds = {}
    for suffix in NULLS:
        case = f"{mode}-{suffix}"
        seeds[case] = []
        for label in LABELS:
            scores[label][case] = []
        for index in range(count):
            cfg, processors, source = acquire(case, index, "structured-background-calibration-v1")
            seeds[case].append(cfg["simulation"]["noise_seed"])
            for label, processor in processors.items():
                result = source if label == "original" else processor.process(source.input_block)
                assessment = BASE["BASE"]["score"](result, cfg["targets"])
                scores[label][case].append(assessment["max_extra_ratio_db"])
                if label not in references:
                    references[label] = (processor, source.input_block)
            if index == 0:
                declared = copy.deepcopy(cfg)
                declared["simulation"].pop("noise_seed")
                scopes[case] = {
                    "configuration": declared,
                    "matching_gates": {"range_m": 50, "velocity_mps": 6, "azimuth_deg": 2},
                }
        print(f"calibration {case}: {count}", flush=True)
    output = {}
    for label in LABELS:
        certificate = calibrate_component_threshold(
            *references[label],
            scores[label],
            scope=scopes,
            provenance={
                "seed_algorithm": "radarforge-trial-seed-v1",
                "root_seed": 2026,
                "stream": "structured-background-calibration-v1",
                "seeds": seeds,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scoring_sha256": hashlib.sha256(
                    Path(__file__).with_name("33_weighted_components.py").read_bytes()
                ).hexdigest(),
            },
        )
        write(root / f"{mode}-{label}-calibration.json", certificate)
        output[label] = certificate
    return output


def trial(case, index, certificates, folder=None):
    """验证流独立于标定和试跑；完整输出共用相同 RDM/CFAR。"""
    cfg, processors, source = acquire(case, index, "structured-background-validation-v1")
    results = {}
    if folder is not None:
        folder.mkdir(parents=True)
        save_recording(folder / "capture", [source.input_block])
    for label, baseline in processors.items():
        processor = apply_component_calibration(baseline, certificates[label])
        result = processor.process(source.input_block)
        np.testing.assert_array_equal(result.rdm.data, source.rdm.data)
        np.testing.assert_array_equal(result.cfar.detections, source.cfar.detections)
        np.testing.assert_array_equal(result.cfar.threshold_power, source.cfar.threshold_power)
        results[label] = BASE["BASE"]["score"](result, cfg["targets"])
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
            np.testing.assert_array_equal(replay.rdm.data, result.rdm.data)
            results[label]["associations"] = [
                None if s is None else s.spatial_metadata.get("association")
                for s in result.angle_spectra
            ]
            # 冻结可直接载入工作台的报告身份；实际报告说明仍仅覆盖声明分布。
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
            configuration["threshold_calibration"] = {
                "path": str(
                    (folder.parents[1] / f"{case.split('-')[0]}-{label}-calibration.json").resolve()
                ),
                "sha256": certificates[label]["sha256"],
            }
            write(folder / f"{label}.json", configuration)
    return {"seed": cfg["simulation"]["noise_seed"], "results": results}


def summarize(records, in_scope):
    """独立采集作统计单位；未知失败使用最坏事件率上界，成对结果保留分母。"""
    summary = {}
    confidence = 1 - 0.05 / len(NULLS) if in_scope else 0.95
    for label in LABELS:
        ok = [r["results"][label] for r in records if "results" in r]
        unknown = len(records) - len(ok)
        summary[label] = {
            key: binomial_summary(sum(row[key] for row in ok), len(ok))
            for key in (
                "complete_correct",
                "extra_assigned",
                "missed",
                "background_unavailable",
                "parent_records_truncated",
            )
        }
        summary[label].update(
            failed_trials=unknown,
            attempted_trials=len(records),
            validation_upper=binomial_upper_summary(
                sum(row["extra_assigned"] for row in ok) + unknown,
                len(records),
                confidence=confidence,
            ),
        )
    paired = {}
    for left, right in (("original", "pooled"), ("pooled", "symmetric"), ("original", "symmetric")):
        both = [r["results"] for r in records if "results" in r]
        left_only = sum(
            r[left]["complete_correct"] and not r[right]["complete_correct"] for r in both
        )
        right_only = sum(
            r[right]["complete_correct"] and not r[left]["complete_correct"] for r in both
        )
        differences = [
            int(r[right]["complete_correct"]) - int(r[left]["complete_correct"]) for r in both
        ]
        discordant = left_only + right_only
        paired[f"{right}-{left}"] = {
            "paired_trials": len(both),
            "left_only_success": left_only,
            "right_only_success": right_only,
            "difference": independent_mean_summary(differences),
            "discordant_exact_pvalue": None
            if not discordant
            else float(binomtest(right_only, discordant).pvalue),
            "multiplicity_adjusted": False,
        }
    return summary, paired


def draw(root, report):
    """对照错误输出、漏检和完整正确率，并显示标定预算与实际权重矩阵。"""
    import matplotlib.pyplot as plt

    _setup_font()
    colors = ("#7e8795", "#d48727", "#007e87")
    names = ("原背景", "邻频合并", "邻频＋前后向平均")
    case_names = {**BASE["CASE_NAMES"], "asymmetric": "非对称背景"}
    caption = (
        "10 GHz / 2 MHz / 8 阵元 / 32 脉冲；参考 SNR −20 dB（低 SNR −35 dB）；"
        f"标定 {report['calibration_trials']} / 场景，验证 {report['trials']} / 场景\n"
        f"RadarForge {report['version']} 后续源码｜采集 {report['script_sha256'][:8]} / "
        f"绘图 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]}"
    )
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for row, mode in enumerate(("pd", "fmcw")):
        cases = [c for c in report["cases"] if c["mode"] == mode]
        x = np.arange(len(cases))
        for column, (metric, title) in enumerate(
            (
                ("extra_assigned", "额外赋角率"),
                ("missed", "至少漏一个目标"),
                ("complete_correct", "完整正确率"),
            )
        ):
            ax = axes[row, column]
            for j, (label, color, name) in enumerate(zip(LABELS, colors, names, strict=True)):
                stats = [c["summary"][label][metric] for c in cases]
                values = np.array([np.nan if s["rate"] is None else s["rate"] for s in stats]) * 100
                ax.plot(x + (j - 1) * 0.18, values, "o", color=color, label=name)
                for pos, value, case in zip(x + (j - 1) * 0.18, values, cases, strict=True):
                    failures = case["summary"][label]["failed_trials"]
                    if failures:
                        ax.annotate(
                            f"未知 {failures}",
                            (pos, 100 if np.isnan(value) else value),
                            fontsize=6,
                            rotation=90,
                            color=color,
                        )
                if metric == "extra_assigned":
                    upper = (
                        np.array(
                            [c["summary"][label]["validation_upper"]["upper_bound"] for c in cases]
                        )
                        * 100
                    )
                    for pos, low, high in zip(x + (j - 1) * 0.18, values, upper, strict=True):
                        if np.isnan(low):
                            ax.plot(pos, high, "x", color=color)
                        else:
                            ax.plot([pos, pos], [low, high], color=color, alpha=0.5)
            ax.set(
                title=f"{mode.upper()}｜{title}",
                ylabel="独立采集比例 / %",
                xticks=x,
                xticklabels=[case_names[c["case"].removeprefix(mode + "-")] for c in cases],
            )
            ax.tick_params(axis="x", rotation=35)
            ax.grid(alpha=0.2)
            if metric == "extra_assigned":
                ax.axhline(5, color="#aa4455", linestyle="--")
            else:
                ax.set_ylim(-3, 103)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("同一观测三分支，分别重新标定｜前四类为声明场景，其余不作概率保证", fontsize=15)
    fig.text(0.5, 0.015, caption, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(root / "paired-validation.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mode in zip(axes, ("pd", "fmcw"), strict=True):
        for label, color, name in zip(LABELS, colors, names, strict=True):
            certificate = report["calibration"][mode][label]
            sizes = [n for n in (96, 128, 256, 512) if n <= report["calibration_trials"]]
            thresholds = [
                calibrate_stratified_threshold(
                    {k: v[:n] for k, v in certificate["scores"].items()}, event_probability=0.05
                )["threshold"]
                for n in sizes
            ]
            ax.plot(sizes, thresholds, "o-", color=color, label=name)
        ax.set(
            title=mode.upper(), xlabel="每场景独立标定次数", ylabel="公共分量门限 / dB（非 SNR）"
        )
        ax.grid(alpha=0.2)
    axes[1].legend(fontsize=9)
    fig.suptitle("相同标定流前缀的门限变化；不据验证结果选择样本量")
    fig.text(0.5, 0.015, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(root / "calibration-budget.png", dpi=160)
    plt.close(fig)
    draw_matrices(root, report, caption)


def matrix_diagnostics(report):
    """从首次保存观测提取同一 CUT 的实际背景；理论矩阵仅用于离线诊断。"""
    output = []
    for case in report["cases"]:
        if case["case"] not in ("fmcw-slow", "fmcw-asymmetric"):
            continue
        first = case["records"][0]
        if "results" not in first:
            continue
        groups = first["results"]
        associations = groups["original"].get("associations", [])
        selected = next(
            (
                i
                for i, a in enumerate(associations)
                if a and a.get("background_metadata", {}).get("status") == "available"
            ),
            None,
        )
        if selected is None:
            continue
        vector = (
            np.exp(0.23j * np.arange(8) ** 2) if case["case"].endswith("asymmetric") else np.ones(8)
        )
        truth = 0.08 * np.eye(8) + 0.92 * vector[:, None] * vector[None, :].conj()
        # 本图取 FMCW 的 RDM：tx*conj(rx) 已把接收空间协方差变为 N*。
        # 公共通道相同的距离/慢时间滤波只改变尺度，平均对角归一化后消去。
        truth = truth.conj()
        matrices = [truth]
        diagnostics = []
        for label in LABELS:
            meta = groups[label]["associations"][selected]["background_metadata"]
            reference = meta["reference"]
            matrix = np.asarray(reference["matrix_real"]) + 1j * np.asarray(
                reference["matrix_imag"]
            )
            matrix = matrix / (np.trace(matrix).real / len(matrix))
            matrices.append(matrix)
            diagnostics.append(
                {
                    "branch": label,
                    "cut": [meta["cut_doppler_bin"], meta["cut_range_bin"]],
                    "relative_frobenius_error": float(
                        np.linalg.norm(matrix - truth) / np.linalg.norm(truth)
                    ),
                    "structure": meta.get("covariance_structure"),
                }
            )
        output.append({"case": case["case"], "matrices": matrices, "diagnostics": diagnostics})
    return output


def draw_matrices(root, report, caption):
    """显示实际矩阵相位及模型外偏差；不把单次样本改善视作统计结论。"""
    import matplotlib.pyplot as plt

    diagnostics = matrix_diagnostics(report)
    if not diagnostics:
        return
    fig, axes = plt.subplots(len(diagnostics), 4, figsize=(15, 4 * len(diagnostics)), squeeze=False)
    for row, item in enumerate(diagnostics):
        for col, (matrix, name) in enumerate(
            zip(item["matrices"], ("理论背景", "原背景", "邻频合并", "邻频＋对称平均"), strict=True)
        ):
            ax = axes[row, col]
            plot = ax.imshow(np.angle(matrix), vmin=-np.pi, vmax=np.pi, cmap="twilight")
            relative_error = (
                0 if col == 0 else item["diagnostics"][col - 1]["relative_frobenius_error"]
            )
            error = "" if col == 0 else f"\n复矩阵相对误差 {relative_error:.1%}"
            ax.set(title=name + error, xlabel="通道索引", ylabel=item["case"] + "\n通道索引")
        fig.colorbar(plot, ax=axes[row].tolist(), label="协方差元素相位 / rad", shrink=0.75)
    fig.suptitle("同一 CUT 的实际背景权重｜矩阵按平均对角功率归一化；首次观测仅作诊断")
    fig.text(0.5, 0.015, caption, ha="center", fontsize=8)
    fig.subplots_adjust(left=0.065, right=0.78, bottom=0.14, top=0.9, hspace=0.5, wspace=0.4)
    fig.savefig(root / "background-matrices.png", dpi=160)
    plt.close(fig)
    write(
        root / "matrix-diagnostics.json",
        [{k: v for k, v in x.items() if k != "matrices"} for x in diagnostics],
    )


def diagnose_misses(root, report):
    """仅离线重演 FMCW 相关场景的漏检，定位最早缺失环节，不修改门限或评分。

    目标门控仍为 50 m / 6 m/s / 2°。没有保留父检测时进一步区分 CFAR
    门内无检测与检测聚合/截断后无父记录；不把这些上游损失归因于背景权重。
    """
    from collections import Counter

    output = {}
    for case in report["cases"]:
        if case["case"] not in ("fmcw-single-slow", "fmcw-slow"):
            continue
        records = []
        for index, saved in enumerate(case["records"]):
            if "results" not in saved or not any(
                saved["results"][label]["missed"] for label in LABELS
            ):
                continue
            cfg, processors, source = acquire(
                case["case"], index, report["seed_streams"]["validation"]
            )
            assert cfg["simulation"]["noise_seed"] == saved["seed"]
            middle = float(np.mean(source.input_block.pulse_times_s))
            for label in LABELS:
                final = saved["results"][label]
                if not final["missed"]:
                    continue
                baseline = (
                    source if label == "original" else processors[label].process(source.input_block)
                )
                score = BASE["BASE"]["score"](baseline, cfg["targets"])
                for target_index in final["matching"]["missed"]:
                    target = cfg["targets"][target_index]
                    distance = target["range_m"] + target["radial_velocity_mps"] * middle
                    parents = [
                        p
                        for p in baseline.detections
                        if abs(p.range_m - distance) <= 50
                        and abs(p.velocity_mps - target["radial_velocity_mps"]) <= 6
                    ]
                    if not parents:
                        rr = abs(baseline.rdm.range_axis_m - distance) <= 50
                        vv = (
                            abs(baseline.rdm.velocity_axis_mps - target["radial_velocity_mps"]) <= 6
                        )
                        any_cell = bool(baseline.cfar.detections[np.ix_(vv, rr)].any())
                        reason = (
                            "cfar_present_parent_not_retained"
                            if any_cell
                            else "no_cfar_cell_in_gate"
                        )
                    elif not any(
                        abs(angle - target["azimuth_deg"]) <= 2
                        for p in parents
                        for angle in p.azimuth_candidates_deg
                    ):
                        reason = "no_angle_candidate_in_gate"
                    elif target_index in score["matching"]["missed"]:
                        reason = "zero_threshold_fit_not_matched"
                    else:
                        reason = "matched_at_zero_removed_after_threshold"
                    records.append(
                        dict(
                            trial=index,
                            seed=saved["seed"],
                            branch=label,
                            target_index=target_index,
                            reason=reason,
                        )
                    )
        output[case["case"]] = {
            "counts_per_missed_target": {
                label: dict(Counter(r["reason"] for r in records if r["branch"] == label))
                for label in LABELS
            },
            "records": records,
        }
    write(root / "miss-diagnosis.json", output)
    return output


def main():
    """固定样本预算后执行标定，再打开独立验证流；异常和失败不删除。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-trials", type=int, default=512)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("artifacts/structured-background"))
    args = parser.parse_args()
    if args.calibration_trials < 86 or args.trials < 1:
        parser.error("每场景标定至少 86 次，验证至少 1 次")
    root = args.output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    report = dict(
        status="running",
        calibration_trials=args.calibration_trials,
        trials=args.trials,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        version=version("radarforge"),
        seed_streams={
            "calibration": "structured-background-calibration-v1",
            "validation": "structured-background-validation-v1",
        },
        calibration={},
        cases=[],
    )
    sources = root / "generation-source"
    sources.mkdir()
    for name in ("33_weighted_components.py", "35_component_calibration.py", Path(__file__).name):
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
                        record = trial(
                            case,
                            index,
                            report["calibration"][mode],
                            root / "observations" / case if index == 0 else None,
                        )
                    except Exception as exc:
                        record = {"trial": index, "error": f"{type(exc).__name__}: {exc}"}
                    records.append(record)
                in_scope = suffix in NULLS
                summary, paired = summarize(records, in_scope)
                report["cases"].append(
                    dict(
                        mode=mode,
                        case=case,
                        in_scope=in_scope,
                        records=records,
                        summary=summary,
                        paired=paired,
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
        diagnose_misses(root, report)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write(root / "report.json", report)
        raise


if __name__ == "__main__":
    main()
