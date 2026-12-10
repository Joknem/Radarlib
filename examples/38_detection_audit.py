"""复核检测实验的逐次事件、独立种子和同种子数值重演；不重新选择门限。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from radarforge import RecordedSource, binomial_upper_summary, indexed_seed
from radarforge.io import END_OF_STREAM

LABELS = ("baseline", "ranked", "adaptive", "adaptive_ranked")
NULLS = ("single", "noise", "single-slow", "noise-slow", "single-contaminated")
SCENARIOS = (*NULLS, "two", "slow", "low", "asymmetric")
METRICS = (
    "complete_correct",
    "extra_assigned",
    "missed",
    "cfar_gate_missed",
    "parent_gate_missed",
    "parent_records_truncated",
)


def report_labels(report):
    """新实验显式声明分支；旧报告沿用四个既有名称，不隐式丢弃任一分支。"""
    labels = tuple(report.get("labels", LABELS))
    if (
        len(labels) != 4
        or len(set(labels)) != 4
        or any(not isinstance(x, str) or not x for x in labels)
    ):
        raise ValueError("实验必须声明四个不同的非空分支名称")
    return labels


def paired_counts(records, left, right, metric):
    """逐次配对而非把两分支当独立样本；未知差异范围不是统计置信区间。"""
    known = [r["results"] for r in records if "results" in r]
    left_only = sum(r[left][metric] and not r[right][metric] for r in known)
    right_only = sum(r[right][metric] and not r[left][metric] for r in known)
    unknown = len(records) - len(known)
    difference = right_only - left_only
    return {
        "attempted_pairs": len(records),
        "known_pairs": len(known),
        "unknown_pairs": unknown,
        "left_only_events": left_only,
        "right_only_events": right_only,
        "known_rate_difference": difference / len(known) if known else None,
        "all_attempts_difference_bounds": [
            (difference - unknown) / len(records),
            (difference + unknown) / len(records),
        ]
        if records
        else None,
        "notice": "差值为右减左；范围仅覆盖未知程序失败，不是总体置信区间或显著性检验",
    }


def audit(report):
    """重算完整分母和单侧上界，校验全部种子，不信任仅有汇总的漂亮比例。"""
    if report.get("status") != "completed":
        raise ValueError("实验尚未完成，不能生成最终验收")
    labels = report_labels(report)
    cal_seeds, val_seeds, rows = [], [], []
    code = None
    for mode in ("pd", "fmcw"):
        reports = report["calibration"][mode]
        if set(reports) != set(labels):
            raise ValueError("标定分支不完整")
        baseline = reports[labels[0]]
        if set(baseline["provenance"]["seeds"]) != {f"{mode}-{suffix}" for suffix in NULLS}:
            raise ValueError("标定场景不完整")
        for certificate in reports.values():
            if certificate["provenance"]["seeds"] != baseline["provenance"]["seeds"]:
                raise ValueError("同观测分支的标定种子不一致")
            code = certificate["code"] if code is None else code
            if certificate["code"] != code:
                raise ValueError("同一实验混合了实现或数值环境")
        for case, seeds in baseline["provenance"]["seeds"].items():
            expected = [
                indexed_seed(2026, case, i, report["seed_streams"]["calibration"])
                for i in range(report["calibration_trials"])
            ]
            if seeds != expected:
                raise ValueError("标定种子与固定实验协议不一致")
            cal_seeds.extend(seeds)
    cases = set()
    for case in report["cases"]:
        if case["case"] in cases or len(case["records"]) != report["trials"]:
            raise ValueError("验证场景重复或试验分母不完整")
        cases.add(case["case"])
        if case["in_scope"] != (case["case"].split("-", 1)[1] in NULLS):
            raise ValueError("验证场景的声明范围被改变")
        for index, record in enumerate(case["records"]):
            seed = indexed_seed(2026, case["case"], index, report["seed_streams"]["validation"])
            if "results" in record:
                if record["seed"] != seed or set(record["results"]) != set(labels):
                    raise ValueError("验证种子或分支不完整")
            elif record.get("trial") != index or "error" not in record:
                raise ValueError("未知试验缺少失败身份")
            val_seeds.append(seed)
        known = [r["results"] for r in case["records"] if "results" in r]
        failed = len(case["records"]) - len(known)
        for label in labels:
            summary = case["summary"][label]
            for metric in METRICS:
                successes = sum(r[label][metric] for r in known)
                if summary[metric]["successes"] != successes or summary[metric]["trials"] != len(
                    known
                ):
                    raise ValueError("汇总与逐次事件不一致")
            confidence = 0.99 if case["in_scope"] else 0.95
            upper = binomial_upper_summary(
                sum(r[label]["extra_assigned"] for r in known) + failed,
                len(case["records"]),
                confidence=confidence,
            )
            if summary["validation_upper"] != upper or summary["failed_trials"] != failed:
                raise ValueError("未知失败分母或验证上界被改变")
        rows.append(
            {
                "case": case["case"],
                "in_scope": case["in_scope"],
                "paired": {
                    label: {
                        metric: paired_counts(case["records"], labels[0], label, metric)
                        for metric in METRICS
                    }
                    for label in labels[1:]
                },
            }
        )
    seeds = cal_seeds + val_seeds
    if cases != {f"{mode}-{suffix}" for mode in ("pd", "fmcw") for suffix in SCENARIOS}:
        raise ValueError("验证场景不完整")
    if len(set(seeds)) != len(seeds):
        raise ValueError("标定与验证出现种子复用")
    if report.get("code_identity", code) != code:
        raise ValueError("总报告与标定报告实现身份不同")
    return {
        "code": code,
        "calibration_acquisitions": len(cal_seeds),
        "validation_acquisitions": len(val_seeds),
        "unique_acquisition_seeds": len(seeds),
        "cases": rows,
    }


def first_observation(path):
    """读取每场景预先保存的首份完整观测，使用标准数据源核验文件完整性。"""
    source = RecordedSource(path)
    source.open()
    try:
        block = source.read()
        if block is END_OF_STREAM or source.read() is not END_OF_STREAM:
            raise ValueError("本实验的首份观测应恰好有一个完整 CPI 块")
        return block
    finally:
        source.close()


def compare_numeric(left_root, right_root, left, right):
    """同种子重演检查离散事件和实际输入误差，不增加独立样本量。"""
    if left["seed_streams"] != right["seed_streams"]:
        raise ValueError("两次实验使用不同种子流，不能作同种子数值对照")
    labels = report_labels(left)
    if report_labels(right) != labels:
        raise ValueError("数值对照的分支定义不同")
    if any(left[k] != right[k] for k in ("calibration_trials", "trials", "script_sha256")):
        raise ValueError("同种子对照要求相同试验预算及生成脚本")
    a_code = left["calibration"]["pd"][labels[0]]["code"]
    b_code = right["calibration"]["pd"][labels[0]]["code"]
    if any(a_code[k] != b_code[k] for k in ("package_version", "python_sources_sha256")):
        raise ValueError("同种子数值对照不能混用不同算法实现")
    if [c["case"] for c in left["cases"]] != [c["case"] for c in right["cases"]]:
        raise ValueError("两次实验的验证场景不同")
    event_differences, candidate_differences, observations = [], [], []
    for a, b in zip(left["cases"], right["cases"], strict=True):
        for i, (x, y) in enumerate(zip(a["records"], b["records"], strict=True)):
            if "results" not in x or "results" not in y:
                event_differences.append({"case": a["case"], "index": i, "status": "unknown"})
                continue
            if x["seed"] != y["seed"]:
                raise ValueError("成对验证采集种子不一致")
            for label in labels:
                if any(x["results"][label][m] != y["results"][label][m] for m in METRICS):
                    event_differences.append({"case": a["case"], "index": i, "branch": label})
                if (
                    x["results"][label]["selection"]["indices"]
                    != y["results"][label]["selection"]["indices"]
                ):
                    candidate_differences.append({"case": a["case"], "index": i, "branch": label})
        x = first_observation(left_root / "observations" / a["case"] / "capture")
        y = first_observation(right_root / "observations" / a["case"] / "capture")
        np.testing.assert_array_equal(x.range_axis_m, y.range_axis_m)
        np.testing.assert_array_equal(x.pulse_times_s, y.pulse_times_s)
        np.testing.assert_array_equal(x.validity, y.validity)
        error = x.data - y.data
        norm = float(np.linalg.norm(x.data))
        observations.append(
            {
                "case": a["case"],
                "shape": list(x.data.shape),
                "max_abs_difference": float(np.max(abs(error))),
                "relative_l2_difference": float(np.linalg.norm(error)) / norm if norm else None,
            }
        )
    thresholds = [
        abs(
            left["calibration"][mode][label]["statistics"]["threshold"]
            - right["calibration"][mode][label]["statistics"]["threshold"]
        )
        for mode in ("pd", "fmcw")
        for label in labels
    ]
    return {
        "event_differences": event_differences,
        "candidate_index_differences": candidate_differences,
        "max_calibration_threshold_difference_db": max(thresholds),
        "first_observations": observations,
        "notice": "相同种子在另一数值环境重演，不增加独立统计样本数",
    }


def main():
    """结果另存审计文件，保留原始统计报告字节与生成身份。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.source] + ([args.compare] if args.compare is not None else [])
    reports = [json.loads((p / "report.json").read_text()) for p in paths]
    result = {
        "sources": [str(p.resolve()) for p in paths],
        "reports_sha256": [
            hashlib.sha256((p / "report.json").read_bytes()).hexdigest() for p in paths
        ],
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "audits": [audit(r) for r in reports],
    }
    if args.compare is not None:
        result["numeric_comparison"] = compare_numeric(args.source, args.compare, *reports)
    if args.output.exists():
        raise FileExistsError("审计文件已存在，请使用新的输出路径")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(args.output)


if __name__ == "__main__":
    main()
