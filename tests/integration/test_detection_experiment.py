"""完整候选对照实验的可回放契约与统计失败处理，不把人工分数当效果证据。"""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from radarforge import calibrate_component_threshold, indexed_seed
from radarforge.config import build_run


@pytest.fixture(scope="module")
def experiment():
    return runpy.run_path(Path(__file__).parents[2] / "examples/37_detection_candidates.py")


def test_four_branches_calibrated_replay_configuration_and_mechanism(experiment, tmp_path):
    """完整 PD/FMCW 观测的四份报告分别绑定配置，工作台配置与科学图可重建。"""
    calibration = {}
    for mode in ("pd", "fmcw"):
        case = f"{mode}-single-slow"
        _, processors, source = experiment["acquire"](case, 0, "contract-fixture")
        reports = {}
        for label, processor in processors.items():
            # 重复的人工分数只验证接口；正式实验必须重新采集独立样本。
            reports[label] = calibrate_component_threshold(
                processor,
                source.input_block,
                {"contract_fixture": [20.0] * 100},
                scope={"contract_fixture": {"purpose": "接口测试人工分数"}},
                provenance={"test": True},
            )
            experiment["write"](tmp_path / f"{mode}-{label}-calibration.json", reports[label])
        folder = tmp_path / "observations" / case
        trial = experiment["trial"](case, 0, reports, folder)
        calibration[mode] = reports
        for label in experiment["LABELS"]:
            cfg = json.loads((folder / f"{label}.json").read_text())
            replay = list(build_run(cfg).iter_results())[0]
            assert replay.candidate_selection.describe() == trial["results"][label]["selection"]
            assert len(replay.candidate_selection.indices) <= 4
            if label.startswith("adaptive"):
                assert replay.cfar.metadata["statistic"] == "adaptive_energy"
            else:
                np.testing.assert_array_equal(replay.detection_power, abs(replay.rdm.data[0]) ** 2)
        experiment["trial"](f"{mode}-two", 0, reports, tmp_path / "observations" / f"{mode}-two")
    experiment["draw_mechanism"](tmp_path, {"version": "fixture", "script_sha256": "fixture"})
    assert (tmp_path / "detection-mechanism.png").stat().st_size > 10000
    # 安装验收会完整复制报告，不能改签原始统计身份；这里仍只用人工契约分数。
    experiment["write"](
        tmp_path / "report.json", {"status": "completed", "calibration": calibration}
    )
    installer = runpy.run_path(Path(__file__).parents[2] / "examples/26_minimal_install_check.py")
    bundles = installer["copy_calibration_bundles"]([tmp_path], tmp_path / "installed-fixture")
    cases = installer["select_calibrated_cases"](bundles)
    assert len(installer["check_calibrated_replays"](cases)) == 8
    for mode in ("pd", "fmcw"):
        for label in experiment["LABELS"]:
            name = f"{mode}-{label}-calibration.json"
            assert (tmp_path / name).read_bytes() == (
                tmp_path / "installed-fixture/0" / name
            ).read_bytes()
    experiment["write"](tmp_path / "report.json", {"status": "running"})
    with pytest.raises(ValueError, match="尚未完成"):
        installer["copy_calibration_bundles"]([tmp_path], tmp_path / "incomplete-fixture")


def test_unknown_failures_are_not_zero_probability_or_removed(experiment, tmp_path, monkeypatch):
    """全失败时比例未知，上界为一；图的观测比例点保持缺失，而非画在零线。"""
    import matplotlib.axes

    summary = experiment["summarize"]([{"error": "故意失败"}] * 100, True)
    for value in summary.values():
        assert value["extra_assigned"]["rate"] is None
        assert value["unknown_events"] == value["attempted_trials"] == 100
        assert value["validation_upper"]["upper_bound"] == 1
    seen = []
    original = matplotlib.axes.Axes.plot

    def spy(self, *args, **kwargs):
        if len(args) >= 3 and args[2] == "o":
            seen.append(np.asarray(args[1]))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", spy)
    report = {
        "version": "fixture",
        "script_sha256": "fixture",
        "trials": 100,
        "calibration_trials": 100,
        "cases": [
            {"mode": mode, "case": f"{mode}-single", "summary": summary} for mode in ("pd", "fmcw")
        ],
    }
    experiment["draw"](tmp_path, report)
    assert seen and all(np.isnan(values).all() for values in seen)
    assert (tmp_path / "detection-validation.png").is_file()


def test_frozen_scenarios_and_seed_streams_are_distinct(experiment):
    """试验与标定不复用同一随机流，低参考 SNR 与慢时间相关是不同配置。"""
    seeds = {
        indexed_seed(2026, f"{mode}-{case}", index, stream)
        for mode in ("pd", "fmcw")
        for case in experiment["SCENARIOS"]
        for index in range(256)
        for stream in (
            "detection-candidates-pilot-v1",
            "detection-candidates-calibration-v1",
            "detection-candidates-validation-v1",
        )
    }
    assert len(seeds) == 2 * 9 * 256 * 3
    for mode in ("pd", "fmcw"):
        low, _, _ = experiment["acquire"](f"{mode}-low", 0, "contract-fixture")
        slow, _, _ = experiment["acquire"](f"{mode}-slow", 0, "contract-fixture")
        assert low["noise"]["snr_db"] == -35
        assert slow["noise"]["snr_db"] == -20
        assert low["frontend"]["noise"]["slow_taps"] == [1]
        assert slow["frontend"]["noise"]["slow_taps"] == [1, 0.8]
