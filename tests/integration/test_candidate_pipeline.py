"""候选节点在完整前端、标准回放、外部插件和工作台中的共同契约。"""

import copy
import importlib
import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radarforge import (
    AdaptiveEnergyDetector,
    CandidateSelection,
    CandidateSelector,
    MemorySource,
    RadarRun,
    RecordedSource,
    save_recording,
)
from radarforge.config import build_run
from radarforge.runtime import save_processing_result
from radarforge.webapp import result_view


def configuration(mode):
    """真实 PD/FMCW 参考场景，测试中不把目标参数传给候选节点。"""
    example = runpy.run_path(Path(__file__).parents[2] / "examples/33_weighted_components.py")
    cfg, _ = example["configuration"](f"{mode}-two")
    cfg["plugins"]["detector"] = {
        "kind": "cfar",
        "training_axis": "range",
        "pfa": None,
        "threshold_scale": 5.0,
    }
    cfg["plugins"]["candidates"] = {
        "kind": "candidates",
        "metric": "background_ratio",
        "group_metric": "power",
    }
    return cfg


def test_toml_style_empirical_cfar_configuration_is_explicit():
    """TOML 用 pfa='empirical' 表示独立标定门限，不悄悄落回默认 Pfa。"""
    cfg = configuration("pd")
    cfg["plugins"]["detector"] = {
        "kind": "cfar",
        "method": "trimmed",
        "pfa": "empirical",
        "threshold_scale": 4.0,
        "trim_fraction": 0.25,
    }
    run = build_run(cfg)
    detector = run.processor.steps["detector"]
    assert detector.pfa is None
    assert detector.method == "trimmed"
    assert detector.trim_fraction == 0.25


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("grouping", ["connected", "local_maxima"])
@pytest.mark.parametrize("group_metric", ["power", "received_power"])
def test_full_frontend_candidate_replay_diagnostics_and_saved_view(
    mode, grouping, group_metric, tmp_path
):
    """分支只改父候选，RDM、原始检测掩码及门限不变；回放与保存诊断一致。"""
    cfg = configuration(mode)
    cfg["plugins"]["candidates"]["grouping"] = grouping
    cfg["plugins"]["candidates"]["group_metric"] = group_metric
    if grouping == "local_maxima":
        cfg["plugins"]["candidates"]["peak_radius"] = [1, 2]
    run = build_run(cfg)
    direct = list(run.iter_results())[0]
    power = run.processor.with_step("candidates", CandidateSelector()).process(direct.input_block)
    np.testing.assert_array_equal(power.rdm.data, direct.rdm.data)
    np.testing.assert_array_equal(power.cfar.detections, direct.cfar.detections)
    np.testing.assert_array_equal(power.cfar.threshold_power, direct.cfar.threshold_power)
    assert direct.candidate_selection.raw_cell_count == np.count_nonzero(direct.cfar.detections)
    assert len(direct.candidate_selection.indices) > 0
    assert direct.candidate_selection.metric == "background_ratio"
    assert direct.candidate_selection.group_metric == group_metric
    if grouping == "local_maxima":
        assert run.processor.steps["candidates"].describe()["parameters"]["peak_radius"] == [1, 2]
    assert direct.cfar.background_model.endswith("training_axis=range")
    save_recording(tmp_path / "capture", [direct.input_block])
    replay = list(
        RadarRun(
            RecordedSource(tmp_path / "capture", block_pulses=3), run.processor, cpi_pulses=32
        ).iter_results()
    )[0]
    assert replay.detections == direct.detections
    assert replay.candidate_selection.describe() == direct.candidate_selection.describe()
    save_processing_result(tmp_path / "result", replay)
    saved = json.loads((tmp_path / "result/result.json").read_text())
    assert saved["candidate_selection"] == direct.candidate_selection.describe()
    view = result_view(tmp_path / "result")
    assert view["candidate_selection"] == saved["candidate_selection"]
    # 老版本的结果没有该可选字段，离线查询仍可打开。
    saved.pop("candidate_selection")
    (tmp_path / "result/result.json").write_text(json.dumps(saved))
    assert result_view(tmp_path / "result")["candidate_selection"] is None


def test_default_selection_matches_legacy_power_sort_exactly():
    """默认八连通聚合、功率排序和并列规则与拆分前的路径一致。"""
    from radarforge.advanced import detection_peaks

    cfg = configuration("pd")
    cfg["plugins"].pop("candidates")
    run = build_run(cfg)
    result = list(run.iter_results())[0]
    indices = detection_peaks(result.cfar.detections, result.detection_power)
    order = np.argsort(-result.detection_power[indices[:, 0], indices[:, 1]], kind="stable")[:4]
    np.testing.assert_array_equal(result.candidate_selection.indices, indices[order])
    assert result.candidate_selection.metric == "power"


def test_external_candidate_plugin_same_memory_and_recorded_source(tmp_path, monkeypatch):
    """仓库外插件只消费只读观测及配置，两种来源共用一个实现。"""
    module = tmp_path / "external_candidates.py"
    module.write_text('''from radarforge import CandidateSelector

def select(cfar, context):
    """外部候选函数，不读取 Scene 或真值。"""
    assert not cfar.detections.flags.writeable
    assert not cfar.threshold_power.flags.writeable
    assert not context["detection_power"].flags.writeable
    assert "targets" not in context and "scene" not in context
    return CandidateSelector("background_ratio", "power").process(cfar, None, context)
''')
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    cfg = configuration("fmcw")
    cfg["plugins"]["candidates"] = "external_candidates:select"
    run = build_run(cfg)
    direct = list(run.iter_results())[0]
    save_recording(tmp_path / "capture", [direct.input_block])
    results = []
    for source in (
        MemorySource([direct.input_block]),
        RecordedSource(tmp_path / "capture", block_pulses=7),
    ):
        results.append(list(RadarRun(source, run.processor, cpi_pulses=32).iter_results())[0])
    assert results[0].detections == results[1].detections
    assert results[0].candidate_selection.describe() == results[1].candidate_selection.describe()


@pytest.mark.parametrize("failure", ["invalid_cell", "budget", "wrong_type"])
def test_processor_checks_custom_candidate_output(failure):
    cfg = configuration("fmcw")
    run = build_run(cfg)
    block = list(run.iter_results())[0].input_block

    def broken(cfar, context):
        if failure == "wrong_type":
            return np.empty((0, 2), int)
        if failure == "invalid_cell":
            indices = np.argwhere(~cfar.detections)[:1]
        else:
            indices = np.argwhere(cfar.detections)[: context["config"].max_detections + 1]
        return CandidateSelection(
            indices,
            np.ones(len(indices)),
            "custom",
            "custom",
            int(cfar.detections.sum()),
            len(indices),
        )

    with pytest.raises((TypeError, ValueError), match="候选|CandidateSelection"):
        run.processor.with_step("candidates", broken).process(block)


def test_candidate_state_is_per_session_and_checkpointed():
    """有状态筛选插件使用既有生命周期，恢复后累计次数连续且独立运行不共享。"""

    class Stateful(CandidateSelector):
        def describe(self):
            return {**super().describe(), "stateful": True, "checkpoint": True}

        def prepare(self, context):
            return {"calls": 0}

        def process(self, value, state, context):
            state["calls"] += 1
            return super().process(value, state, context)

        def snapshot(self, state):
            return copy.deepcopy(state)

        def restore(self, saved):
            return copy.deepcopy(saved)

    run = build_run(configuration("fmcw"))
    block = list(run.iter_results())[0].input_block
    processor = run.processor.with_step("candidates", Stateful("background_ratio"))
    with processor.session() as first:
        processor.process(block, session=first)
        saved = first.snapshot()
    with processor.session() as second, processor.session() as other:
        second.restore(saved)
        processor.process(replace(block, pulse_times_s=block.pulse_times_s + 0.1), session=second)
        assert second.states["candidates"]["calls"] == 2
        assert other.states["candidates"]["calls"] == 0


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_adaptive_detector_uses_all_channels_and_replays(mode, tmp_path):
    """完整接收链的多通道检测、单位说明、状态边界和保存查询保持一致。"""
    cfg = configuration(mode)
    indices = list(range(128, 160) if mode == "pd" else range(20, 40))
    cfg["plugins"]["detector"] = {
        "kind": "adaptive_energy",
        "range_indices": indices,
        "guard_bins": 4 if mode == "pd" else 2,
        "pfa": 0.01,
    }
    run = build_run(cfg)
    result = list(run.iter_results())[0]
    assert result.detection_channels == tuple(range(8))
    assert result.cfar.metadata["statistic"] == "adaptive_energy"
    assert any("白化统计量" in flag for flag in result.quality_flags)
    save_recording(tmp_path / "capture", [result.input_block])
    replay = list(
        RadarRun(
            RecordedSource(tmp_path / "capture", block_pulses=3), run.processor, cpi_pulses=32
        ).iter_results()
    )[0]
    assert replay.detections == result.detections
    np.testing.assert_array_equal(replay.cfar.threshold_power, result.cfar.threshold_power)
    np.testing.assert_array_equal(replay.detection_power, result.detection_power)
    save_processing_result(tmp_path / "result", replay)
    assert (
        result_view(tmp_path / "result")["detector_metadata"]["statistic_name"]
        == "自适应白化平均功率"
    )
    with pytest.raises(ValueError, match="相干性"):
        run.processor.process(replace(result.input_block, channel_coherent=False))
    short = run.processor.with_step("detector", AdaptiveEnergyDetector((1, 2), guard_bins=0))
    unavailable = short.process(result.input_block)
    assert not unavailable.detections
    assert unavailable.cfar.metadata["insufficient_cells"] > 0
    save_processing_result(tmp_path / "unavailable", unavailable)
    blank = result_view(tmp_path / "unavailable")
    assert all(value is None for row in blank["power_db"] for value in row)
    assert any(value is not None for value in blank["profile_db"])
    np.testing.assert_array_equal(unavailable.rdm.data, result.rdm.data)


def test_adaptive_detector_resource_plan_accounts_for_covariance():
    """预算包含批量样本和矩阵工作集，新内置节点无需冒充外部插件声明。"""
    cfg = configuration("pd")
    cfg["run"]["memory_budget_bytes"] = 256 * 1024**2
    base = build_run(cfg)
    cfg["plugins"]["detector"] = {"kind": "adaptive_energy", "range_indices": list(range(128, 160))}
    adaptive = build_run(cfg)
    assert (
        adaptive.resource_preflight()["terms_bytes"]["detection"]
        > base.resource_preflight()["terms_bytes"]["detection"]
    )
    cfg["plugins"]["candidates"]["group_metric"] = "received_power"
    received = build_run(cfg)
    assert (
        received.resource_preflight()["terms_bytes"]["detection"]
        > adaptive.resource_preflight()["terms_bytes"]["detection"]
    )
