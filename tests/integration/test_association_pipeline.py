"""空间关联节点跨来源复用、观测隔离、文件诊断和异常边界。"""

import json
from dataclasses import replace

import numpy as np
import pytest
from tests.integration.test_spatial_pipeline import observations, processor

from radarforge import (
    AngleAssociation,
    AngleDopplerAssociator,
    MemorySource,
    RadarRun,
    RecordedSource,
    SnapshotSelector,
    SpatialAngleEstimator,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.webapp import snapshot_view


def configured(algorithm="music"):
    """全部脉冲测角后关联当前 Doppler，源数为显式算法假设。"""
    return (
        processor()
        .with_step("snapshots", SnapshotSelector("range_pulses"))
        .with_step("angle", SpatialAngleEstimator(algorithm, 2))
        .with_step("association", AngleDopplerAssociator())
    )


@pytest.mark.parametrize("convention", ["receive", "conjugated"])
@pytest.mark.parametrize("algorithm", ["music", "root_music", "esprit"])
def test_same_range_two_velocities_are_associated_from_complex_observations(convention, algorithm):
    block = observations(convention)
    result = configured(algorithm).process(block)
    for point, spectrum in zip(result.detections, result.angle_spectra, strict=True):
        expected = -20 if point.doppler_bin == 11 else 30
        assert point.azimuth_deg == pytest.approx(expected, abs=1e-5)
        assert point.association_status == "associated"
        info = spectrum.spatial_metadata["association"]
        assert info["doppler_bin"] == point.doppler_bin
        assert info["channels"] == [str(i) for i in range(8)]
        assert info["residual_fraction"] < 1e-12
        assert not spectrum.spatial_metadata["snapshots"]["doppler_associated"]
    plain = (
        configured(algorithm)
        .with_step(
            "association",
            lambda value, context: AngleAssociation(context["angle_candidates_deg"], "ambiguous"),
        )
        .process(block)
    )
    np.testing.assert_array_equal(plain.rdm.data, result.rdm.data)
    assert all(d.azimuth_deg is None for d in plain.detections)


def test_external_association_same_memory_and_replay_and_saved_ui_diagnostics(tmp_path):
    """项目外回调的输入没有场景/真值；文件回放运行同一关联插件。"""
    block = observations()
    calls = []

    def external(spectrum, context):
        assert not {"scene", "noise", "signal", "targets"} & set(context)
        calls.append(context["doppler_bin"])
        return AngleDopplerAssociator().process(spectrum, None, context)

    proc = configured().with_step("association", external)
    save_recording(tmp_path / "observations", [block])
    direct = next(RadarRun(MemorySource(block, block_pulses=7), proc, cpi_pulses=32).iter_results())
    outputs = list(
        RadarRun(
            RecordedSource(tmp_path / "observations", block_pulses=11),
            proc,
            cpi_pulses=32,
            output=tmp_path / "run",
        ).iter_results()
    )
    assert len(calls) == 4
    assert direct.detections == outputs[0].detections
    path = tmp_path / "run/cpi_000000"
    saved = json.loads((path / "result.json").read_text())
    assert all(d["association_status"] == "associated" for d in saved["detections"])
    snapshot = snapshot_view(path, 11, 12, {})
    assert snapshot["spatial_metadata"]["association"]["azimuth_deg"] == pytest.approx(-20)


def test_selected_subarray_and_unsynchronized_tdm_guard():
    """关联必须用测角选出的同一通道集合，TDM 未同步时不能硬套空间模型。"""
    block = observations()
    subset = configured().with_step(
        "snapshots", SnapshotSelector("range_pulses", channel_indices=(2, 3, 4, 5))
    )
    result = subset.process(block)
    assert result.angle_spectra[0].spatial_metadata["association"]["channels"] == [
        "2",
        "3",
        "4",
        "5",
    ]
    shifted = replace(block, acquisition={**block.acquisition, "channel_time_offsets_s": [0] * 8})
    cell = processor().with_step("association", AngleDopplerAssociator())
    with pytest.raises(ValueError, match="时间补偿"):
        cell.process(shifted)


def test_configuration_preflight_and_resource_contract():
    """声明独立替换点，预算覆盖拟合工作区；不改旧三节点默认身份。"""
    cfg = {
        **DEFAULT_CONFIG,
        "plugins": {
            "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
            "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": 2},
            "association": {"kind": "angle_doppler_association", "min_dominance_db": 8},
        },
    }
    run = build_run(cfg)
    assert run.processor.execution_steps()["association"].min_dominance_db == 8
    assert "association" in run.processor.preflight()["spatial_steps"]
    assert "association" not in processor().preflight()["spatial_steps"]
    with pytest.raises(ValueError, match="association 节点契约"):
        configured().with_step("association", SpatialAngleEstimator()).session()
    # 用内置检测器避免给本文件的固定单元测试回调编造资源声明。
    from radarforge import RadarProcessor

    proc = RadarProcessor().with_step("association", AngleDopplerAssociator())
    budgeted = RadarRun(
        MemorySource(observations()), proc, cpi_pulses=32, memory_budget_bytes=64 * 1024**2
    )
    assert budgeted.resource_preflight()["terms_bytes"]["spatial"] > 0
    assert budgeted.run().cpi_count == 1
    invalid = configured().with_step(
        "association", lambda value, context: AngleAssociation((55,), "no_candidates")
    )
    with pytest.raises(ValueError, match="只能关联上游候选"):
        invalid.process(observations())
