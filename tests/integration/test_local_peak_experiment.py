"""局部峰实验的同观测配对、重新标定、标准回放和未知失败契约。"""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from radarforge import apply_component_calibration, calibrate_component_threshold, indexed_seed
from radarforge.config import build_run


@pytest.fixture(scope="module")
def experiment():
    return runpy.run_path(Path(__file__).parents[2] / "examples/39_local_peak_candidates.py")


def test_paired_grouping_preserves_detector_and_replays_calibrated_outputs(experiment, tmp_path):
    """局部峰只能改变候选，下游门限身份必须跟随；人工分数只验证接口。"""
    engine = experiment["ENGINE"]
    acquire = experiment["acquire"]
    for case in ("pd-single-contaminated", "fmcw-two"):
        _, processors, source = acquire(case, 0, "local-peak-contract-fixture")
        results = {key: p.process(source.input_block) for key, p in processors.items()}
        for prefix in ("single", "adaptive"):
            left, right = (results[f"{prefix}_{suffix}"] for suffix in ("connected", "peaks"))
            np.testing.assert_array_equal(left.rdm.data, right.rdm.data)
            np.testing.assert_array_equal(left.detection_power, right.detection_power)
            np.testing.assert_array_equal(left.cfar.detections, right.cfar.detections)
            assert len(right.candidate_selection.indices) <= 4
        reports = {
            label: calibrate_component_threshold(
                p,
                source.input_block,
                {"fixture": [20.0] * 100},
                scope={"fixture": {"purpose": "接口人工分数，不作性能证据"}},
                provenance={"test": True},
            )
            for label, p in processors.items()
        }
        with pytest.raises(ValueError, match="配置|身份|匹配"):
            apply_component_calibration(processors["adaptive_peaks"], reports["adaptive_connected"])
        mode = case.split("-")[0]
        for label, report in reports.items():
            engine["write"](tmp_path / f"{mode}-{label}-calibration.json", report)
        row = engine["trial"](
            case,
            0,
            reports,
            tmp_path / "observations" / case,
            acquisition=acquire,
            stream=experiment["VALIDATION_STREAM"],
        )
        for label in experiment["LABELS"]:
            cfg = json.loads((tmp_path / "observations" / case / f"{label}.json").read_text())
            replay = list(build_run(cfg).iter_results())[0]
            assert replay.candidate_selection.describe() == row["results"][label]["selection"]
            assert cfg["plugins"]["candidates"].get("grouping", "connected") == (
                "local_maxima" if label.endswith("peaks") else "connected"
            )
    experiment["draw_mechanism"](tmp_path, {"version": "fixture", "script_sha256": "fixture"})
    assert (tmp_path / "local-peak-mechanism.png").stat().st_size > 10000


def test_local_peak_streams_are_new_and_failures_remain_unknown(experiment, tmp_path):
    streams = [
        experiment["CALIBRATION_STREAM"],
        experiment["VALIDATION_STREAM"],
        "detection-candidates-calibration-v1",
        "detection-candidates-validation-v1",
    ]
    seeds = {indexed_seed(2026, "pd-single", 0, stream) for stream in streams}
    assert len(seeds) == 4
    summary = experiment["ENGINE"]["summarize"](
        [{"error": "故意失败"}], True, labels=experiment["LABELS"]
    )
    assert set(summary) == set(experiment["LABELS"])
    for row in summary.values():
        assert row["complete_correct"]["rate"] is None
        assert row["failed_trials"] == row["unknown_events"] == 1
        assert row["validation_upper"]["upper_bound"] == 1
    report = dict(
        version="fixture",
        script_sha256="fixture",
        trials=1,
        calibration_trials=1,
        cases=[dict(mode=mode, summary=summary) for mode in ("pd", "fmcw")],
    )
    experiment["draw"](tmp_path, report)
    assert (tmp_path / "local-peak-validation.png").stat().st_size > 10000
