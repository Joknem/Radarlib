"""逐次事件审计拒绝不完整证据；人工小样本只验证审计协议。"""

import copy
import runpy
from pathlib import Path

import pytest

from radarforge import indexed_seed


@pytest.fixture(scope="module")
def scripts():
    root = Path(__file__).parents[2] / "examples"
    return (
        runpy.run_path(root / "37_detection_candidates.py"),
        runpy.run_path(root / "38_detection_audit.py"),
    )


def fixture(scripts):
    """小规模人工分数不提供算法性能证据，全部场景和分支仍必须存在。"""
    experiment, audit = scripts
    report = {
        "status": "completed",
        "calibration_trials": 2,
        "trials": 2,
        "seed_streams": {"calibration": "fixture-cal", "validation": "fixture-val"},
        "calibration": {},
        "cases": [],
    }
    for mode in ("pd", "fmcw"):
        seeds = {
            f"{mode}-{suffix}": [
                indexed_seed(2026, f"{mode}-{suffix}", i, "fixture-cal") for i in range(2)
            ]
            for suffix in audit["NULLS"]
        }
        report["calibration"][mode] = {
            label: {"code": {"fixture": True}, "provenance": {"seeds": copy.deepcopy(seeds)}}
            for label in audit["LABELS"]
        }
        for suffix in audit["SCENARIOS"]:
            case = f"{mode}-{suffix}"
            records = [
                {
                    "seed": indexed_seed(2026, case, i, "fixture-val"),
                    "results": {
                        label: {metric: metric == "complete_correct" for metric in audit["METRICS"]}
                        for label in audit["LABELS"]
                    },
                }
                for i in range(2)
            ]
            in_scope = suffix in audit["NULLS"]
            report["cases"].append(
                {
                    "case": case,
                    "records": records,
                    "in_scope": in_scope,
                    "summary": experiment["summarize"](records, in_scope),
                }
            )
    return report


def test_paired_failures_remain_unknown(scripts):
    _, audit = scripts
    records = [
        {"results": {"left": {"event": a}, "right": {"event": b}}}
        for a, b in ((True, False), (False, True), (False, True))
    ] + [{"error": "故意失败"}]
    result = audit["paired_counts"](records, "left", "right", "event")
    assert result["attempted_pairs"] == 4 and result["unknown_pairs"] == 1
    assert result["left_only_events"] == 1 and result["right_only_events"] == 2
    assert result["known_rate_difference"] == pytest.approx(1 / 3)
    assert result["all_attempts_difference_bounds"] == [0, 0.5]


def test_complete_seed_and_event_audit(scripts):
    _, audit = scripts
    result = audit["audit"](fixture(scripts))
    assert result["calibration_acquisitions"] == 20
    assert result["validation_acquisitions"] == 36
    assert result["unique_acquisition_seeds"] == 56
    assert len(result["cases"]) == 18


def test_explicit_local_peak_labels_audited_without_dropping_branches(scripts):
    _, audit = scripts
    report = fixture(scripts)
    labels = ("single_connected", "single_peaks", "adaptive_connected", "adaptive_peaks")
    rename = dict(zip(audit["LABELS"], labels, strict=True))
    report["labels"] = list(labels)
    for mode in ("pd", "fmcw"):
        report["calibration"][mode] = {rename[k]: v for k, v in report["calibration"][mode].items()}
    for case in report["cases"]:
        case["summary"] = {rename[k]: v for k, v in case["summary"].items()}
        for record in case["records"]:
            record["results"] = {rename[k]: v for k, v in record["results"].items()}
    assert audit["audit"](report)["unique_acquisition_seeds"] == 56
    report["cases"][0]["in_scope"] = False
    with pytest.raises(ValueError, match="声明范围"):
        audit["audit"](report)


@pytest.mark.parametrize("failure", ["running", "missing_case", "seed", "summary", "calibration"])
def test_audit_rejects_incomplete_or_changed_evidence(scripts, failure):
    _, audit = scripts
    report = fixture(scripts)
    if failure == "running":
        report["status"] = "running"
    elif failure == "missing_case":
        report["cases"].pop()
    elif failure == "seed":
        report["cases"][0]["records"][0]["seed"] += 1
    elif failure == "summary":
        report["cases"][0]["summary"]["baseline"]["extra_assigned"]["successes"] = 1
    else:
        report["calibration"]["pd"]["ranked"]["provenance"]["seeds"]["pd-single"][0] += 1
    with pytest.raises(ValueError):
        audit["audit"](report)
