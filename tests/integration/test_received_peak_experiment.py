"""接收功率定位的失败重演、同观测对照、重新标定和标准回放。"""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from radarforge import apply_component_calibration, calibrate_component_threshold, indexed_seed
from radarforge.config import build_run


@pytest.fixture(scope="module")
def experiment():
    return runpy.run_path(Path(__file__).parents[2] / "examples/41_received_peak_candidates.py")


def test_fmcw_power_peak_restores_observed_velocity_without_changing_detection(experiment):
    """固定归档标定种子重现检测峰偏移；真实目标只进入测试评分，不进节点。"""
    cfg, processors, source = experiment["acquire"](
        "fmcw-single-contaminated", 105, "detection-candidates-calibration-v1"
    )
    old = processors["adaptive_statistic"].process(source.input_block)
    new = processors["adaptive_received"].process(source.input_block)
    np.testing.assert_array_equal(old.rdm.data, new.rdm.data)
    np.testing.assert_array_equal(old.cfar.detections, new.cfar.detections)
    np.testing.assert_array_equal(old.cfar.threshold_power, new.cfar.threshold_power)
    score = experiment["ENGINE"]["score"]
    assert score(old, cfg["targets"])["parent_gate_missed"]
    assert not score(new, cfg["targets"])["parent_gate_missed"]
    indices = new.candidate_selection.indices
    near = abs(new.rdm.range_axis_m[indices[:, 1]] - 1400) < 50
    assert np.any(near)
    # 同距离的其他 Doppler 格仍可能有噪声候选；检查目标附近实际功率最强者。
    selected = indices[near]
    received = np.mean(abs(new.rdm.data[:, selected[:, 0], selected[:, 1]]) ** 2, axis=0)
    peak = selected[np.argmax(received)]
    assert new.rdm.velocity_axis_mps[peak[0]] == pytest.approx(9.3685143125)


def test_received_peak_calibration_and_replay_configs(experiment, tmp_path):
    """每种检测器的配对掩码不变，改变峰位依据需要独立标定身份。"""
    engine = experiment["ENGINE"]
    calibration = {}
    for case in ("pd-single-contaminated", "fmcw-two"):
        _, processors, source = experiment["acquire"](case, 0, "received-peak-contract-fixture")
        results = {name: p.process(source.input_block) for name, p in processors.items()}
        for prefix in ("single", "adaptive"):
            a, b = (results[f"{prefix}_{suffix}"] for suffix in ("statistic", "received"))
            np.testing.assert_array_equal(a.detection_power, b.detection_power)
            np.testing.assert_array_equal(a.cfar.detections, b.cfar.detections)
            assert b.candidate_selection.group_metric == "received_power"
        # 人工固定分数只验证绑定和回放，不能充当检测性能数据。
        certificates = {
            name: calibrate_component_threshold(
                processor,
                source.input_block,
                {"fixture": [20.0] * 100},
                scope={"fixture": {"purpose": "仅验证协议"}},
                provenance={"test": True},
            )
            for name, processor in processors.items()
        }
        with pytest.raises(ValueError, match="配置|身份|匹配"):
            apply_component_calibration(
                processors["adaptive_received"], certificates["adaptive_statistic"]
            )
        mode = case.split("-")[0]
        calibration[mode] = certificates
        for name, certificate in certificates.items():
            engine["write"](tmp_path / f"{mode}-{name}-calibration.json", certificate)
        trial = engine["trial"](
            case,
            0,
            certificates,
            tmp_path / "observations" / case,
            acquisition=experiment["acquire"],
            stream=experiment["VALIDATION_STREAM"],
        )
        for name in experiment["LABELS"]:
            cfg = json.loads((tmp_path / "observations" / case / f"{name}.json").read_text())
            replay = list(build_run(cfg).iter_results())[0]
            assert replay.candidate_selection.describe() == trial["results"][name]["selection"]
        if mode == "pd":
            engine["trial"](
                "pd-two",
                0,
                certificates,
                tmp_path / "observations/pd-two",
                acquisition=experiment["acquire"],
                stream=experiment["VALIDATION_STREAM"],
            )
    report = dict(
        version="fixture",
        script_sha256="fixture",
        labels=experiment["LABELS"],
        branch_names=experiment["NAMES"],
        plot_prefix="received-peak",
    )
    experiment["PREVIOUS"]["draw_mechanism"](tmp_path, report)
    assert (tmp_path / "received-peak-mechanism.png").stat().st_size > 10000
    engine["write"](tmp_path / "report.json", {"status": "completed", "calibration": calibration})
    installer = runpy.run_path(Path(__file__).parents[2] / "examples/26_minimal_install_check.py")
    bundles = installer["copy_calibration_bundles"]([tmp_path], tmp_path / "installed")
    cases = installer["select_calibrated_cases"](bundles)
    assert len(installer["check_calibrated_replays"](cases)) == 8
    for mode in ("pd", "fmcw"):
        for label in experiment["LABELS"]:
            name = f"{mode}-{label}-calibration.json"
            assert (tmp_path / name).read_bytes() == (tmp_path / "installed/0" / name).read_bytes()


def test_received_peak_streams_and_unknown_events(experiment, tmp_path):
    streams = [
        experiment["CALIBRATION_STREAM"],
        experiment["VALIDATION_STREAM"],
        "local-peak-candidates-calibration-v1",
        "local-peak-candidates-validation-v1",
    ]
    assert len({indexed_seed(2026, "fmcw-two", 0, stream) for stream in streams}) == 4
    summary = experiment["ENGINE"]["summarize"](
        [{"error": "故意失败"}], True, labels=experiment["LABELS"]
    )
    assert all(
        v["unknown_events"] == 1 and v["complete_correct"]["rate"] is None for v in summary.values()
    )
    report = dict(
        version="fixture",
        script_sha256="fixture",
        labels=experiment["LABELS"],
        branch_names=experiment["NAMES"],
        plot_prefix="received-peak",
        trials=1,
        calibration_trials=1,
        cases=[dict(mode=m, summary=summary) for m in ("pd", "fmcw")],
    )
    experiment["PREVIOUS"]["draw"](tmp_path, report)
    assert (tmp_path / "received-peak-validation.png").stat().st_size > 10000
