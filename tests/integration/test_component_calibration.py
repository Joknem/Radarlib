"""完整前端的标定约束、筛选单调性及来源无关回放。"""

import copy
import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radarforge import (
    MTI,
    RadarRun,
    RecordedSource,
    SpatialAngleEstimator,
    SpatialCellResolver,
    apply_component_calibration,
    calibrate_component_threshold,
    save_recording,
)
from radarforge.config import build_run


@pytest.fixture(scope="module")
def experiment():
    return runpy.run_path(Path(__file__).parents[2] / "examples/33_weighted_components.py")


def setup(experiment, mode):
    cfg, background = experiment["configuration"](f"{mode}-single")
    run = build_run(cfg)
    block = list(run.iter_results())[0].input_block
    processor = run.processor.with_step(
        "association", SpatialCellResolver(min_component_ratio_db=0, background=background)
    )
    # 人工分数仅验证应用契约，不作为真实概率效果的证据。
    report = calibrate_component_threshold(
        processor,
        block,
        {"contract_fixture": [20.0] * 100},
        scope={"contract_fixture": {"purpose": "接口测试人工分数"}},
        provenance={"test": True},
    )
    return cfg, block, processor, report


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_full_pipeline_threshold_is_monotonic_and_extra_event_is_bounded(experiment, mode):
    """真实 CFAR/候选/背景全部参与；升门限不能改变已有分量拟合与父检测。"""
    cfg, block, processor, _ = setup(experiment, mode)
    baseline = processor.process(block)
    points = [p for p in baseline.detections if p.azimuth_deg is not None]
    assert points
    assessment = experiment["score"](baseline, cfg["targets"])
    for threshold in [10, 20, 40, *[np.nextafter(p.component_ratio_db, np.inf) for p in points]]:
        result = processor.with_step(
            "association", replace(processor.steps["association"], min_component_ratio_db=threshold)
        ).process(block)
        actual = {
            (p.doppler_bin, p.range_bin, p.component_index): p
            for p in result.detections
            if p.azimuth_deg is not None
        }
        expected = {
            (p.doppler_bin, p.range_bin, p.component_index): p
            for p in points
            if p.component_ratio_db >= threshold
        }
        assert actual.keys() == expected.keys()
        for key, point in actual.items():
            assert point.component_ratio_db == expected[key].component_ratio_db
            assert point.component_power == expected[key].component_power
            assert point.azimuth_deg == expected[key].azimuth_deg
        np.testing.assert_array_equal(result.rdm.data, baseline.rdm.data)
        np.testing.assert_array_equal(result.cfar.threshold_power, baseline.cfar.threshold_power)
        np.testing.assert_array_equal(result.cfar.detections, baseline.cfar.detections)
        if experiment["score"](result, cfg["targets"])["extra_assigned"]:
            assert assessment["max_extra_ratio_db"] is not None
            assert assessment["max_extra_ratio_db"] >= threshold


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_calibrated_processor_roundtrip_configuration_and_saved_result(experiment, mode, tmp_path):
    """报告可从配置加载；保存后不同分块回放仍使用同一约束和相同输出。"""
    cfg, block, processor, report = setup(experiment, mode)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(report, ensure_ascii=False))
    calibrated = apply_component_calibration(processor, json.loads(path.read_text()))
    direct = calibrated.process(block)
    save_recording(tmp_path / "capture", [block])
    replay = list(
        RadarRun(
            RecordedSource(tmp_path / "capture", block_pulses=3), calibrated, cpi_pulses=32
        ).iter_results()
    )[0]
    np.testing.assert_array_equal(direct.rdm.data, replay.rdm.data)
    assert direct.detections == replay.detections
    assert any("不是 CFAR" in flag for flag in replay.quality_flags)
    assert any("threshold_calibration:" in item for item in replay.history)
    assert "scores" not in calibrated.describe()["threshold_calibration"]
    cfg["source"] = {"kind": "recorded", "path": "capture", "block_pulses": 5}
    cfg["plugins"]["association"] = {
        "kind": "spatial_components",
        **processor.steps["association"].describe()["parameters"],
    }
    cfg["threshold_calibration"] = {"path": "calibration.json", "sha256": report["sha256"]}
    configured = list(build_run(cfg, base_dir=tmp_path).iter_results())[0]
    assert configured.detections == direct.detections
    shifted = replace(
        block, pulse_times_s=block.pulse_times_s + 0.02, provenance={"source": "other"}
    )
    calibrated.process(shifted)


def test_guard_rejects_algorithm_input_and_report_drift(experiment):
    """换算法、CPI、阵列和单位不能沿用概率说明；报告损坏也必须报错。"""
    _, block, processor, report = setup(experiment, "pd")
    calibrated = apply_component_calibration(processor, report)
    changed = calibrated.with_step("angle", SpatialAngleEstimator(algorithm="bartlett"))
    with pytest.raises(ValueError, match="已改变"):
        changed.preflight()
    changed = calibrated.with_step(
        "association", replace(calibrated.steps["association"], min_component_ratio_db=2)
    )
    with pytest.raises(ValueError, match="已改变"):
        changed.process(block)
    for invalid in (
        replace(block, range_axis_m=block.range_axis_m + 1),
        replace(block, calibration={**block.calibration, "iq_unit": "adc_counts"}),
        replace(block, data=block.data.astype(np.complex64)),
        replace(block, pulse_times_s=block.pulse_times_s * 1.01),
    ):
        with pytest.raises(ValueError, match="输入 CPI"):
            calibrated.process(invalid)
    tampered = copy.deepcopy(report)
    tampered["statistics"]["threshold"] = 1
    with pytest.raises(ValueError, match="完整性"):
        apply_component_calibration(processor, tampered)
    with pytest.raises(ValueError, match="已改变"):
        apply_component_calibration(processor.with_step("angle", SpatialAngleEstimator()), report)
    with pytest.raises(ValueError, match="有状态"):
        apply_component_calibration(processor.with_step("clutter", MTI(order=1)), report)
    with pytest.raises(TypeError):
        calibrated.threshold_calibration["event"] = "anything"


@pytest.mark.parametrize("field", ["package_version", "numpy", "scipy"])
def test_calibration_report_rejects_different_package_version(experiment, monkeypatch, field):
    """安装版本或数值依赖变化时拒绝旧报告，不能沿用原环境的概率说明。"""
    import radarforge.calibration as calibration

    _, _, processor, report = setup(experiment, "pd")
    changed = copy.deepcopy(calibration._code_identity())
    if field == "package_version":
        changed[field] = "other-version"
    else:
        changed["numerical_dependencies"][field] = "other-version"
    monkeypatch.setattr(calibration, "_code_identity", lambda: changed)
    with pytest.raises(ValueError, match="实现已改变"):
        apply_component_calibration(processor, report)


@pytest.mark.parametrize("matches", [0, 1, 2])
def test_installation_selects_unique_numerical_calibration_bundle(matches):
    """隔离安装按实际数值环境选择报告组；不能使用第一组或容忍重复匹配。"""
    from radarforge.calibration import _code_identity

    select = runpy.run_path(Path(__file__).parents[2] / "examples/26_minimal_install_check.py")[
        "select_calibrated_cases"
    ]
    code = _code_identity()
    other = copy.deepcopy(code)
    other["numerical_dependencies"]["numpy"] = "other-version"
    cases = {"pd-original": {"purpose": "报告组选择契约"}}
    bundles = [{"code": other, "cases": {}}] + [{"code": code, "cases": cases}] * matches
    if matches == 1:
        assert select(bundles) is cases
    else:
        with pytest.raises(ValueError, match=f"实际匹配 {matches} 组"):
            select(bundles)


def test_workbench_keeps_calibration_notice_and_rejects_stale_config(experiment, tmp_path):
    """HTTP 使用同一核心链，返回概率适用范围；更换算法必须显式取消旧说明。"""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from radarforge.webapp import create_app

    cfg, _, processor, report = setup(experiment, "pd")
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(report, ensure_ascii=False))
    cfg["plugins"]["association"] = {
        "kind": "spatial_components",
        **processor.steps["association"].describe()["parameters"],
    }
    cfg["threshold_calibration"] = {"path": str(path), "sha256": report["sha256"]}
    with TestClient(create_app(tmp_path / "web")) as client:
        assert client.post("/api/validate", json=cfg).status_code == 200
        response = client.post("/api/runs", json=cfg)
        assert response.status_code == 200, response.text
        identity = response.json()["id"]
        with client.websocket_connect(f"/api/runs/{identity}/events") as ws:
            while True:
                state = ws.receive_json()
                if state["status"] in {"completed", "failed"}:
                    break
        assert state["status"] == "completed", state
        result = client.get(f"/api/runs/{identity}/results/0").json()
        assert any("标定置信水平" in flag for flag in result["quality_flags"])
        snapshot = client.get(f"/api/runs/{identity}/config").json()
        assert snapshot["threshold_calibration"]["sha256"] == report["sha256"]
        cfg["plugins"]["angle"]["algorithm"] = "bartlett"
        assert client.post("/api/validate", json=cfg).status_code == 422
        cfg.pop("threshold_calibration")
        assert client.post("/api/validate", json=cfg).status_code == 200


def test_experiment_failure_denominator_and_empty_validation_plot(tmp_path):
    """全部异常时比例未知、上界 1；图不能把缺失数据画成零误报。"""
    example = runpy.run_path(Path(__file__).parents[2] / "examples/35_component_calibration.py")
    summary = example["summarize"]([{"error": "故意失败"}] * 100, in_scope=True)
    for stats in summary.values():
        assert stats["extra_assigned"]["rate"] is None
        assert stats["unknown_events"] == stats["failed_trials"] == 100
        assert stats["validation_upper"]["upper_bound"] == 1
    report = {"script_sha256": "fixture", "calibration": {}, "cases": []}
    for mode in ("pd", "fmcw"):
        report["calibration"][mode] = {
            "report": {
                "code": {"package_version": "fixture"},
                "statistics": {
                    "strata": {f"{mode}-{c}": {"threshold": 20} for c in example["NULLS"]}
                },
            },
            "thresholds": {"stratified_tolerance": 20, "empirical_single": 10},
        }
        report["cases"].extend(
            {"mode": mode, "case": f"{mode}-{c}", "in_scope": True, "summary": summary}
            for c in example["NULLS"]
        )
    example["draw"](tmp_path, report)
    assert (tmp_path / "validation-bounds.png").is_file()
