"""二维方向进入完整仿真、同源回放、插件、点迹、资源与工作台协议。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    DirectionAngleEstimator,
    DirectionCellResolver,
    FunctionStage,
    MemorySource,
    PlanarTracker,
    RadarRun,
    SampleCovariance,
    SnapshotSelector,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.webapp import snapshot_view


def configuration(mode="pd", algorithm="music"):
    """两目标同斜距不同径向速度；使用完整三维路径而非人为绘制 RDM。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if mode == "pd":
        cfg["radar"]["n_pulses"] = 64
    else:
        cfg["radar"] = {
            "mode": "fmcw",
            "fc_hz": 10e9,
            "bandwidth_hz": 2e6,
            "chirp_duration_s": 40e-6,
            "chirp_period_s": 50e-6,
            "n_chirps": 64,
            "fs_adc_hz": 2e6,
        }
    cfg.pop("array")
    spacing = 299792458 / 10e9 / 2
    cfg["geometry"] = {
        "model": "wideband",
        "rx_positions_m": [[0, y * spacing, z * spacing] for y in range(4) for z in range(4)],
    }
    cfg["targets"] = []
    for azimuth, elevation, speed in [(-24, -16, 10), (20, 24, -15)]:
        az, el = np.deg2rad([azimuth, elevation])
        u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        cfg["targets"].append(
            {"trajectory": {"position_m": (750 * u).tolist(), "velocity_mps": (speed * u).tolist()}}
        )
    cfg["noise"]["snr_db"] = 20
    cfg["source"] = {"kind": "simulation", "streaming": True, "block_pulses": 7}
    cfg["run"]["cpi_pulses"] = 64
    cfg["processor"].update(max_detections=2, slow_window="hann", group_detections=True)
    cfg["plugins"] = {
        "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
        "covariance": {"kind": "covariance", "diagonal_loading": 0.001},
        "angle": {
            "kind": "direction_angle",
            "algorithm": algorithm,
            "n_sources": 2,
            "planar_side": 1,
            "azimuth_scan_deg": list(range(-60, 61, 2)),
            "elevation_scan_deg": list(range(-40, 41, 2)),
        },
        "association": {"kind": "direction_components"},
    }
    return cfg


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("algorithm", ["bartlett", "mvdr", "music"])
def test_full_geometry_simulation_direction_pairing_and_replay(mode, algorithm, tmp_path):
    cfg = configuration(mode, algorithm)
    cfg["source"]["record_boundary"] = str(tmp_path / "observations")
    run = build_run(cfg, output=tmp_path / "direct")
    direct = list(run.iter_results())[0]
    assert len(direct.detections) == 2
    expected = {-1: (20, 24), 1: (-24, -16)}
    for point, spectrum in zip(direct.detections, direct.angle_spectra, strict=True):
        assert point.association_status == "associated"
        truth = expected[np.sign(point.velocity_mps)]
        np.testing.assert_allclose([point.azimuth_deg, point.elevation_deg], truth, atol=2)
        assert point.range_m == pytest.approx(750, abs=80)
        assert spectrum.power.shape == (41, 61)
        assert (point.azimuth_deg, point.elevation_deg) in point.direction_candidates_deg
    cfg["source"] = {"kind": "recorded", "path": str(tmp_path / "observations"), "block_pulses": 13}
    replay = list(build_run(cfg, output=tmp_path / "replay").iter_results())[0]
    np.testing.assert_array_equal(direct.rdm.data, replay.rdm.data)
    assert direct.detections == replay.detections
    product = next((tmp_path / "direct").glob("cpi_*"))
    saved = json.loads((product / "result.json").read_text())
    assert saved["schema_version"] == 2
    assert saved["angle_spectra"][0]["axis_order"] == ["elevation", "azimuth"]
    point = direct.detections[0]
    view = snapshot_view(product, point.doppler_bin, point.range_bin, cfg)
    assert view["dimensions"] == 2
    assert np.shape(view["angle_power_db"]) == (41, 61)
    assert (
        view["estimated_directions_deg"]
        == direct.angle_spectra[0].estimated_directions_deg.tolist()
    )
    quiet = snapshot_view(product, point.doppler_bin, point.range_bin + 10, cfg)
    assert quiet["dimensions"] == 2 and not quiet["saved_estimate"]
    assert quiet["method"] == "Bartlett 二维单元检查"
    assert quiet["estimated_directions_deg"] == []


def test_missing_association_keeps_pair_candidates_without_false_doppler_assignment():
    cfg = configuration()
    cfg["plugins"].pop("association")
    result = list(build_run(cfg).iter_results())[0]
    assert len(result.detections) == 2
    for point in result.detections:
        assert point.azimuth_deg is point.elevation_deg is None
        assert len(point.direction_candidates_deg) == 2


def test_planar_spatial_smoothing_reuses_pd_pipeline_and_records_shapes(tmp_path):
    """完整 PD 仿真使用二维相干源平滑时，检测点和快拍协议保持一致。"""
    cfg = configuration("pd", "music")
    cfg["plugins"]["snapshots"]["planar_smoothing_shape"] = [3, 3]
    cfg["source"] = {"kind": "simulation"}
    result = list(build_run(cfg, output=tmp_path / "smoothed").iter_results())[0]
    assert len(result.detections) == 2
    for point, spectrum in zip(result.detections, result.angle_spectra, strict=True):
        assert point.azimuth_deg is not None and point.elevation_deg is not None
        assert spectrum.spatial_metadata["snapshots"]["shape"] == [9, 256]
        assert (
            spectrum.spatial_metadata["snapshots"]["selection"]["planar_spatial_smoothing"][
                "subarray_count"
            ]
            == 4
        )
        assert spectrum.spatial_metadata["covariance"]["effective_elements"] == 9


def test_planar_spatial_smoothing_survives_standard_recording_replay(tmp_path):
    """平滑只读取保存的复数距离像，仿真直连与回放结果应逐样本一致。"""
    cfg = configuration("pd", "music")
    capture = tmp_path / "capture"
    cfg["plugins"]["snapshots"]["planar_smoothing_shape"] = [3, 3]
    cfg["source"] = {"kind": "simulation", "record_boundary": str(capture)}
    direct = list(build_run(cfg, output=tmp_path / "direct").iter_results())[0]
    cfg["source"] = {"kind": "recorded", "path": str(capture)}
    replay = list(build_run(cfg, output=tmp_path / "replay").iter_results())[0]
    np.testing.assert_array_equal(direct.rdm.data, replay.rdm.data)
    assert direct.detections == replay.detections
    assert direct.angle_spectra[0].spatial_metadata == replay.angle_spectra[0].spatial_metadata


def test_same_cell_two_directions_external_plugin_and_planar_projection(tmp_path):
    from tests.integration.test_spatial_pipeline import observations, processor
    from tests.theory.test_direction_maps import analytic_response, planar_positions

    base = observations()
    positions = planar_positions()
    from radarforge import ChannelDescriptor

    channels = tuple(
        ChannelDescriptor(str(i), "rx", tuple(p), True) for i, p in enumerate(positions)
    )
    # 两个正交慢时间音调给独立空间信息；后半段再将两方向混入每个音调。
    a = analytic_response(positions, [[20, -20], [20, 24]])
    tones = np.exp(2j * np.pi * np.array([-5, 6])[:, None] * np.arange(32) / 32)
    data = np.zeros((16, 32, 24), complex)
    data[:, :, 12] = a @ tones
    block = replace(base, data=data, channels=channels, validity=np.ones(data.shape, bool))
    node = DirectionAngleEstimator(
        "music", tuple(range(-60, 61, 2)), tuple(range(-40, 41, 2)), 2, 1
    )
    proc = (
        processor()
        .with_step("snapshots", SnapshotSelector("range_pulses"))
        .with_step("covariance", SampleCovariance(0.001))
        .with_step("angle", node)
    )

    def external(value, context):
        assert not {"scene", "targets", "noise", "signal"} & context.keys()
        return DirectionCellResolver().process(value, None, context)

    proc = proc.with_step("association", FunctionStage(external, spatial_dimensions=2))
    memory = list(RadarRun(MemorySource([block]), proc, cpi_pulses=32).iter_results())[0]
    save_recording(tmp_path / "record", [block])
    from radarforge import RecordedSource

    replay = list(
        RadarRun(
            RecordedSource(tmp_path / "record", block_pulses=3), proc, cpi_pulses=32
        ).iter_results()
    )[0]
    assert memory.detections == replay.detections
    assert sorted(p.elevation_deg for p in memory.detections) == [-20, 24]
    tracker = PlanarTracker(confirmation_hits=1)
    points = tracker.update(memory.detections, 0)
    for point, track in zip(memory.detections, points, strict=True):
        az, el = np.deg2rad([point.azimuth_deg, point.elevation_deg])
        np.testing.assert_allclose(
            track.position_m, point.range_m * np.cos(el) * np.array([np.cos(az), np.sin(az)])
        )
    # 单个复数单元中的二分量使用同一候选矩阵，不把相同方位的俯仰丢失。
    data[:, :, 12] = a @ (tones + np.array([[0.6], [0.4]]) * tones[::-1])
    mixed = proc.process(replace(block, data=data))
    assert len(mixed.detections) == 4
    assert all(p.association_status == "resolved_multiple" for p in mixed.detections)
    assert len({(p.azimuth_deg, p.elevation_deg) for p in mixed.detections}) == 2


def test_two_dimensional_preflight_and_memory_budget():
    cfg = configuration()
    run = build_run(cfg)
    run.source.open()
    try:
        block = run.source.read()
    finally:
        run.source.close()
    with pytest.raises(ValueError, match="空间维度"):
        from radarforge import SpatialCellResolver

        run.processor.with_step("association", SpatialCellResolver()).preflight(block=block)
    with pytest.raises(ValueError, match="一维空间平滑"):
        run.processor.with_step("covariance", SampleCovariance(smoothing_elements=4)).preflight(
            block=block
        )
    unbounded = build_run(cfg)
    unbounded.memory_budget_bytes = 256 * 1024**2
    plan = unbounded.resource_preflight()
    assert plan["scan_angles"] == 41 * 61
    assert plan["terms_bytes"]["spatial"] >= 2 * 41 * 61 * 64


def test_two_dimensional_auto_order_and_missing_carrier():
    """自动源数从观测估计；缺载频保留 Doppler Hz，不伪造速度或方向。"""
    cfg = configuration()
    cfg["plugins"]["source_count"] = {
        "kind": "source_count",
        "max_sources": 3,
        "assume_iid_white": True,
    }
    cfg["plugins"]["angle"]["n_sources"] = "auto"
    run = build_run(cfg)
    result = list(run.iter_results())[0]
    assert all(s.spatial_metadata["source_count"]["n_sources"] == 2 for s in result.angle_spectra)
    acquisition = dict(result.input_block.acquisition)
    acquisition.pop("fc_hz")
    unknown = run.processor.process(replace(result.input_block, acquisition=acquisition))
    assert unknown.rdm.velocity_axis_mps is None
    assert all(p.elevation_deg is p.azimuth_deg is None for p in unknown.detections)


def test_fixed_tdm_planar_virtual_array_and_motion_compensation(tmp_path):
    """固定两 Tx 循环形成二维虚拟孔径，保存回放走相同通道时差补偿。"""
    cfg = configuration("fmcw")
    # 有限采集兼容旧 PCG64；显式采用与流式相同的具名 Philox 流再比较样本。
    cfg["simulation"]["noise_stream"] = "receiver"
    spacing = 299792458 / 10e9 / 2
    cfg["geometry"].update(
        rx_positions_m=[[0, i * spacing, 0] for i in range(4)],
        tx_positions_m=[[0, 0, 0], [0, 0, spacing]],
        event_tx_indices=[0, 1] * 32,
    )
    cfg["targets"] = cfg["targets"][:1]
    cfg["plugins"]["calibration"] = {"kind": "tdm_demultiplex"}
    cfg["plugins"]["snapshots"]["mode"] = "rdm_cell"
    cfg["plugins"]["angle"]["n_sources"] = 1
    cfg["processor"]["max_detections"] = 1
    cfg["source"]["record_boundary"] = str(tmp_path / "tdm")
    result = list(build_run(cfg).iter_results())[0]
    assert result.rdm.data.shape[:2] == (8, 32)
    point = result.detections[0]
    np.testing.assert_allclose([point.azimuth_deg, point.elevation_deg], [-24, -16], atol=2)
    finite_cfg = copy.deepcopy(cfg)
    finite_cfg["source"] = {"kind": "simulation", "streaming": False, "block_pulses": 13}
    finite = list(build_run(finite_cfg).iter_results())[0]
    np.testing.assert_array_equal(result.input_block.data, finite.input_block.data)
    np.testing.assert_array_equal(result.rdm.data, finite.rdm.data)
    cfg["source"] = {"kind": "recorded", "path": str(tmp_path / "tdm"), "block_pulses": 5}
    replay = list(build_run(cfg).iter_results())[0]
    assert result.detections == replay.detections
    cfg["plugins"]["calibration"]["motion_compensation"] = False
    with pytest.raises(ValueError, match="时间补偿"):
        list(build_run(cfg).iter_results())


def test_representative_300mhz_planar_array_range_spacing_and_angles():
    """四阵元平面阵列的 300 MHz 完整链路；采样距离不冒充带宽分辨能力。"""
    cfg = configuration()
    cfg["radar"].update(
        bandwidth_hz=300e6, pulse_width_s=0.5e-6, pri_s=20e-6, fs_adc_hz=600e6, n_fast_samples=4096
    )
    spacing = 299792458 / 10e9 / 2
    cfg["geometry"]["rx_positions_m"] = [
        [0, y * spacing, z * spacing] for y in range(2) for z in range(2)
    ]
    cfg["targets"] = cfg["targets"][:1]
    cfg["plugins"]["snapshots"]["mode"] = "rdm_cell"
    cfg["plugins"]["angle"]["n_sources"] = 1
    cfg["processor"]["max_detections"] = 1
    result = list(build_run(cfg).iter_results())[0]
    np.testing.assert_allclose(
        np.diff(result.rdm.range_axis_m), 299792458 / (2 * 600e6), rtol=1e-10
    )
    point = result.detections[0]
    np.testing.assert_allclose([point.azimuth_deg, point.elevation_deg], [-24, -16], atol=2)
    assert point.range_m == pytest.approx(750, abs=0.5)


def test_angle_plugin_cannot_silently_change_result_dimension():
    """声明二维的插件若返回旧一维谱，立即报错而不是丢弃俯仰轴。"""
    from radarforge import BartlettResult

    cfg = configuration()
    run = build_run(cfg)
    original = list(run.iter_results())[0]

    def wrong(value, context):
        return BartlettResult(
            np.array([0.0]), np.array([1.0]), value.n_snapshots, context["phase_convention"]
        )

    modified = run.processor.with_step(
        "angle", FunctionStage(wrong, input_kind="spatial_covariance", spatial_dimensions=2)
    )
    with pytest.raises(ValueError, match="空间维度"):
        modified.process(original.input_block)
