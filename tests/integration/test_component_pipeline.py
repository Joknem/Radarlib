"""同距离同速度多方向点迹：完整前端、回放、保存、工作台与跟踪入口。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from radarforge import MemorySource, PlanarTracker, RadarRun, RecordedSource, SpatialCellResolver
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.webapp import snapshot_view


def configuration(mode="pd", *, weak_amplitude=1.0):
    """候选仅来自观测 MUSIC；同距同速的双目标通过空间平滑恢复秩。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    if mode == "pd":
        config["radar"]["n_pulses"] = 64
    else:
        config["radar"] = {
            "mode": "fmcw",
            "fc_hz": 10e9,
            "bandwidth_hz": 2e6,
            "chirp_duration_s": 40e-6,
            "chirp_period_s": 50e-6,
            "n_chirps": 64,
            "fs_adc_hz": 2e6,
        }
    config["targets"] = [
        {"range_m": 750, "radial_velocity_mps": 10, "azimuth_deg": -20},
        {
            "range_m": 750,
            "radial_velocity_mps": 10,
            "azimuth_deg": 30,
            "complex_scattering": {"real": 0, "imag": weak_amplitude},
        },
    ]
    config["array"]["n_elements"] = 8
    config["noise"]["snr_db"] = 20
    config["source"] = {"kind": "simulation", "streaming": True, "block_pulses": 7}
    config["processor"].update(group_detections=True, max_detections=1)
    config["plugins"] = {
        "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
        "covariance": {"kind": "covariance", "smoothing_elements": 6, "forward_backward": True},
        "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": 2},
        "association": {"kind": "spatial_components"},
    }
    return config


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("amplitude", [1.0, 0.2])
def test_complete_frontend_same_cell_resolves_two_angles_and_keeps_cell_statistics(mode, amplitude):
    """两点共用父单元但具有独立方位/分量功率，检测门限仍属于原单元。"""
    run = build_run(configuration(mode, weak_amplitude=amplitude))
    for result in run.iter_results():
        assert len(result.detections) == len(result.angle_spectra) == 2
        left, right = result.detections
        assert (left.range_bin, left.doppler_bin) == (right.range_bin, right.doppler_bin)
        np.testing.assert_allclose([left.azimuth_deg, right.azimuth_deg], [-20, 30], atol=1)
        assert left.association_status == right.association_status == "resolved_multiple"
        assert left.power == right.power == result.detection_power[left.doppler_bin, left.range_bin]
        assert left.threshold_power == right.threshold_power
        assert left.background_ratio_db == right.background_ratio_db
        assert right.component_power / left.component_power == pytest.approx(amplitude**2, rel=0.15)
        assert left.component_index != right.component_index
        assert all(p.component_ratio_db >= 10 for p in result.detections)
        # 相同数据换回旧单方向关联；RDM、检测掩码、门限完全相同。
        from radarforge import AngleDopplerAssociator

        old = run.processor.with_step("association", AngleDopplerAssociator()).process(
            result.input_block
        )
        np.testing.assert_array_equal(result.rdm.data, old.rdm.data)
        np.testing.assert_array_equal(result.cfar.detections, old.cfar.detections)
        np.testing.assert_array_equal(result.cfar.threshold_power, old.cfar.threshold_power)
        assert len(old.detections) == 1


def test_same_plugin_memory_replay_saved_components_and_tracking(tmp_path):
    """保存后仍由同一节点输出多点；跟踪器收到两个极坐标量测而非重复父点。"""
    cfg = configuration()
    cfg["source"]["record_boundary"] = str(tmp_path / "observations")
    original = build_run(cfg)
    reference = list(original.iter_results())
    calls = []

    def external(value, context):
        assert not {"scene", "targets", "signal", "noise"} & context.keys()
        calls.append(context["doppler_bin"])
        return SpatialCellResolver().process(value, None, context)

    processor = original.processor.with_step("association", external)
    memory = RadarRun(
        MemorySource([r.input_block for r in reference], block_pulses=11), processor, cpi_pulses=32
    )
    replay = RadarRun(
        RecordedSource(tmp_path / "observations", block_pulses=3),
        processor,
        cpi_pulses=32,
        output=tmp_path / "run",
        tracker=PlanarTracker(confirmation_hits=1),
    )
    direct, restored = list(memory.iter_results()), list(replay.iter_results())
    assert len(calls) == 4
    for a, b, expected in zip(direct, restored, reference, strict=True):
        assert a.detections == b.detections == expected.detections
        assert len(b.tracks) == 2
    path = tmp_path / "run/cpi_000001"
    saved = json.loads((path / "result.json").read_text())
    assert len(saved["detections"]) == 2
    point = saved["detections"][0]
    view = snapshot_view(path, point["doppler_bin"], point["range_bin"], {})
    assert len(view["cell_points"]) == 2
    assert view["spatial_metadata"]["association"]["status"] == "resolved_multiple"


def test_same_cell_unresolved_keeps_parent_without_fabricating_angle():
    """门限未通过时仍保留原 CFAR 检测，但不把候选强行变成有方位点迹。"""
    cfg = configuration()
    cfg["plugins"]["association"]["min_component_ratio_db"] = 200
    result = next(build_run(cfg).iter_results())
    assert len(result.detections) == 1
    point = result.detections[0]
    assert point.association_status == "no_supported_components"
    assert point.azimuth_deg is None and point.component_power is None
    assert result.cfar.detections[point.doppler_bin, point.range_bin]


def test_component_products_are_included_in_resource_plan():
    """每个父单元可能保存多个谱/诊断副本，预算需覆盖新增产品。"""
    config = configuration()
    config["run"]["memory_budget_bytes"] = 128 * 1024**2
    split = build_run(config)
    split_terms = split.resource_preflight()["terms_bytes"]
    config["plugins"]["association"] = {"kind": "angle_doppler_association"}
    single_terms = build_run(config).resource_preflight()["terms_bytes"]
    assert split_terms["spatial"] > single_terms["spatial"]
    assert split.run().cpi_count == 2


def test_multiple_points_tracker_checkpoint_restores_without_duplicate_parent(tmp_path):
    """断点保留两个真实点迹形成的航迹，不能恢复成一个父单元或重复关联。"""
    run = build_run(configuration())
    blocks = [r.input_block for r in run.iter_results()]

    def create(**options):
        return RadarRun(
            MemorySource(blocks, block_pulses=7),
            run.processor,
            cpi_pulses=32,
            tracker=PlanarTracker(confirmation_hits=1),
            **options,
        )

    expected = list(create().iter_results())
    checkpoint = tmp_path / "state.json"
    first = create(checkpoint_path=checkpoint).iter_results()
    next(first)
    first.close()
    actual = list(create(resume_from=checkpoint).iter_results())
    assert len(actual) == 1
    assert actual[0].detections == expected[1].detections
    assert actual[0].tracks == expected[1].tracks
    assert len(actual[0].tracks) == 2


def test_component_node_respects_selected_channels_and_tdm_synchronization():
    """子阵拟合只读取相同通道；未补偿的 TDM 数据不能输出看似正确的方向。"""
    from tests.integration.test_spatial_pipeline import observations, processor

    from radarforge import SampleCovariance, SnapshotSelector, SpatialAngleEstimator

    block = observations()
    configured = (
        processor()
        .with_step("snapshots", SnapshotSelector("range_pulses", channel_indices=(1, 2, 3, 4)))
        .with_step("covariance", SampleCovariance())
        .with_step("angle", SpatialAngleEstimator("music", 2))
        .with_step("association", SpatialCellResolver())
    )
    result = configured.process(block)
    assert len(result.detections) == 2
    assert all(p.component_power is not None for p in result.detections)
    assert result.angle_spectra[0].spatial_metadata["association"]["channels"] == [
        "1",
        "2",
        "3",
        "4",
    ]
    shifted = replace(block, acquisition={**block.acquisition, "channel_time_offsets_s": [0] * 8})
    with pytest.raises(ValueError, match="时间补偿"):
        SpatialCellResolver().process(None, None, {"block": shifted, "snapshots": None})
