"""独立空间节点的数值、来源等价、契约失败与关联语义验收。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    ChannelDescriptor,
    CovarianceAngleEstimator,
    CovarianceResult,
    FunctionStage,
    MemorySource,
    RadarProcessor,
    RadarRun,
    RangeProfileBlock,
    RecordedSource,
    SampleCovariance,
    SnapshotSelector,
    SpatialAngleEstimator,
    SpatialSnapshots,
    UniformLinearArray,
    angle_from_covariance,
    bartlett_spectrum,
    estimate_covariance,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, validate_config
from radarforge.data import plain
from radarforge.results import CFARResult


def observations(convention="receive"):
    """两个正交慢时间音调共享距离格；不使用待测测角函数生成空间相位。"""
    m, p, r = 8, 32, 24
    sign = 1 if convention == "receive" else -1
    angles = np.deg2rad([-20, 30])
    steering = np.exp(sign * 1j * np.pi * np.arange(m)[:, None] * np.sin(angles))
    tones = np.exp(2j * np.pi * np.array([-5, 6])[:, None] * np.arange(p) / p)
    data = np.zeros((m, p, r), complex)
    data[:, :, 12] = steering @ tones
    return RangeProfileBlock(
        data,
        np.arange(r, dtype=float),
        np.arange(p) * 1e-3,
        tuple(
            ChannelDescriptor(str(i), "rx", (0, i * 299792458 / 10e9 / 2, 0), True)
            for i in range(m)
        ),
        convention,
        True,
        True,
        {"fc_hz": 10e9, "range_method": "external"},
        {"iq_unit": "normalized"},
    )


def selected_cells(observed, context):
    """只固定两个观测频率格，隔离检测算法对空间契约验收的影响。"""
    mask = np.zeros(observed.shape, bool)
    mask[[11, 22], 12] = True
    return CFARResult(mask, np.ones(observed.shape))


def processor():
    """矩形慢时间窗使理论正交音调精确落格。"""
    return RadarProcessor.from_config({"slow_window": "rect"}).with_step("detector", selected_cells)


@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_split_nodes_preserve_bartlett_and_disclose_association(convention):
    block = observations(convention)
    base = processor().process(block)
    for detection, spectrum in zip(base.detections, base.angle_spectra, strict=True):
        sample = base.rdm.data[:, detection.doppler_bin, 12, None]
        expected = bartlett_spectrum(
            sample,
            UniformLinearArray(8, 299792458 / 10e9 / 2),
            10e9,
            spectrum.scan_angles_deg,
            phase_convention=convention,
        )
        np.testing.assert_allclose(spectrum.power, expected.power, atol=1e-12, rtol=1e-12)
        assert spectrum.spatial_metadata["snapshots"]["doppler_associated"]
        assert detection.azimuth_deg == pytest.approx(-20 if detection.doppler_bin == 11 else 30)
    wide = (
        processor()
        .with_step("snapshots", SnapshotSelector("range_pulses"))
        .with_step("angle", SpatialAngleEstimator("music", n_sources=2))
        .process(block)
    )
    for detection in wide.detections:
        assert detection.azimuth_deg is None
        np.testing.assert_allclose(detection.azimuth_candidates_deg, [-20, 30], atol=0.5)
    assert "未绑定" in wide.quality_flags[-1]
    selected = wide.angle_spectra[0].spatial_metadata["snapshots"]
    assert selected["shape"] == [8, 32] and selected["independent_snapshots"] is None
    assert selected["selection"]["pulse_times_s"] == block.pulse_times_s.tolist()


def test_channel_and_pulse_selection_ignore_unselected_invalid_channel():
    block = observations()
    valid = block.validity.copy()
    valid[7] = False
    block = replace(block, validity=valid)
    run = processor().with_step(
        "snapshots",
        SnapshotSelector("range_pulses", channel_indices=(0, 1, 2, 3), pulse_indices=(0, 2, 4, 6)),
    )
    result = run.process(block)
    metadata = result.angle_spectra[0].spatial_metadata
    assert metadata["snapshots"]["shape"] == [4, 4]
    assert metadata["snapshots"]["channels"] == ["0", "1", "2", "3"]
    assert metadata["covariance"]["effective_elements"] == 4


def test_same_covariance_used_by_all_algorithms_without_reloading():
    block = observations()
    data = block.data[:, :, 12]
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    covariance = estimate_covariance(data)
    # 本例时间音调正交，二阶矩应为两个解析导向矢量外积之和。
    a = np.exp(1j * np.pi * np.arange(8)[:, None] * np.sin(np.deg2rad([-20, 30])))
    np.testing.assert_allclose(covariance.matrix, a @ a.conj().T, atol=2e-14)
    for name in ("music", "root_music", "esprit"):
        result = angle_from_covariance(
            covariance, array, 10e9, np.arange(-60, 60.1, 0.25), algorithm=name, n_sources=2
        )
        np.testing.assert_allclose(result.estimated_angles_deg, [-20, 30], atol=1e-5)
    snapshots = SpatialSnapshots(data, block.channels, 10e9, "receive", "normalized", "external")
    loaded = SampleCovariance(0.01, True, 6).process(snapshots, None, {})
    plain_result = estimate_covariance(data, forward_backward=True, smoothing_elements=6)
    expected_loading = 0.01 * np.trace(plain_result.matrix).real / 6
    np.testing.assert_allclose(loaded.matrix, plain_result.matrix + expected_loading * np.eye(6))
    np.testing.assert_allclose(loaded.loading, expected_loading)
    assert loaded.n_snapshots == 32
    assert loaded.metadata["smoothing_subarrays"] == 3
    assert not loaded.matrix.flags.writeable and not snapshots.data.flags.writeable


def test_external_covariance_plugin_is_consumed_and_replay_is_identical(tmp_path):
    block = observations()
    calls = []

    def diagonal_covariance(snapshots, context):
        assert "scene" not in context and "noise" not in context
        assert isinstance(snapshots, SpatialSnapshots)
        calls.append(snapshots.scope)
        # 外部估计器去掉互相关；理论上 Bartlett 变成与角度无关的谱。
        return CovarianceResult(
            np.diag(np.mean(abs(snapshots.data) ** 2, axis=1)),
            snapshots.data.shape[1],
            snapshots.data.shape[0],
            0,
            {"estimator": "external_diagonal"},
        )

    customized = processor().with_step("covariance", diagonal_covariance)
    path = tmp_path / "capture"
    save_recording(path, [block])
    a = list(
        RadarRun(MemorySource(block, block_pulses=7), customized, cpi_pulses=32).iter_results()
    )[0]
    b = list(
        RadarRun(
            RecordedSource(path, block_pulses=11),
            customized,
            cpi_pulses=32,
            output=tmp_path / "output",
        ).iter_results()
    )[0]
    assert len(calls) == 4
    for left, right in zip(a.angle_spectra, b.angle_spectra, strict=True):
        np.testing.assert_array_equal(left.power, right.power)
        np.testing.assert_allclose(left.power, left.power[0], atol=1e-12)
        assert left.spatial_metadata["covariance"]["metadata"]["estimator"] == "external_diagonal"
    saved = json.loads((tmp_path / "output/cpi_000000/result.json").read_text())
    assert saved["angle_spectra"][0]["spatial_metadata"] == a.angle_spectra[0].spatial_metadata


def test_legacy_configuration_expands_to_same_three_nodes():
    block = observations()
    legacy = processor().with_step(
        "angle", CovarianceAngleEstimator("mvdr", 2, diagonal_loading=0.02)
    )
    explicit = (
        processor()
        .with_step("snapshots", SnapshotSelector("range_pulses"))
        .with_step("covariance", SampleCovariance(0.02))
        .with_step("angle", SpatialAngleEstimator("mvdr", 2))
    )
    a, b = legacy.process(block), explicit.process(block)
    for left, right in zip(a.angle_spectra, b.angle_spectra, strict=True):
        np.testing.assert_array_equal(left.power, right.power)
        assert left.spatial_metadata == right.spatial_metadata


def test_explicit_covariance_callback_and_incompatible_contract_fail_before_processing():
    executed = []

    def from_covariance(value, context):
        assert isinstance(value, CovarianceResult)
        executed.append(True)
        return angle_from_covariance(
            value, context["array"], context["fc_hz"], context["scan_angles_deg"]
        )

    custom = processor().with_step(
        "angle", FunctionStage(from_covariance, input_kind="spatial_covariance")
    )
    custom.process(observations())
    assert len(executed) == 2
    bad = processor().with_step("covariance", SpatialAngleEstimator())
    with pytest.raises(ValueError, match="covariance 节点契约"):
        bad.session()
    with pytest.raises(ValueError, match="需要声明"):
        processor().with_step("covariance", SampleCovariance()).with_step(
            "angle", from_covariance
        ).session()


@pytest.mark.parametrize(
    "matrix", [np.array([[1, 1j], [1j, 1]]), np.diag([1, -0.1]), np.ones((2, 3))]
)
def test_invalid_covariance_is_rejected(matrix):
    with pytest.raises(ValueError, match="协方差"):
        CovarianceResult(matrix, 16, 2, 0)


def test_preflight_checks_known_dimensions_without_executing_plugins():
    block = observations()
    with pytest.raises(ValueError, match="平滑长度"):
        processor().with_step("covariance", SampleCovariance(smoothing_elements=9)).preflight(block)
    with pytest.raises(ValueError, match="秩"):
        processor().with_step("angle", SpatialAngleEstimator("music", 2)).preflight(block)
    with pytest.raises(ValueError, match="脉冲范围"):
        processor().with_step(
            "snapshots", SnapshotSelector("range_pulses", pulse_indices=(0, 32))
        ).preflight(cpi_pulses=32)
    with pytest.raises(ValueError, match="MVDR.*有效快拍数"):
        processor().with_step("angle", SpatialAngleEstimator("mvdr")).preflight(block)
    processor().with_step("snapshots", SnapshotSelector("range_pulses")).with_step(
        "covariance", SampleCovariance(diagonal_loading=0.001)
    ).with_step("angle", SpatialAngleEstimator("mvdr")).preflight(block)
    pending_mvdr = validate_config(
        {
            **DEFAULT_CONFIG,
            "plugins": {"angle": {"kind": "spatial_angle", "algorithm": "mvdr"}},
        }
    )
    assert any("MVDR" in item for item in pending_mvdr["preflight"]["pending_checks"])
    cfg = {
        **DEFAULT_CONFIG,
        "plugins": {
            "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
            "covariance": {"kind": "covariance", "diagonal_loading": 0.01},
            "angle": {"kind": "spatial_angle", "algorithm": "mvdr"},
        },
    }
    report = validate_config(cfg)
    assert report["preflight"]["pending_checks"]
    assert set(report["preflight"]["spatial_steps"]) == {"snapshots", "covariance", "angle"}
    # 几何缺失时保留未知角度，而非猜一个阵列。
    unknown = replace(block, channels=tuple(ChannelDescriptor(str(i)) for i in range(8)))
    result = processor().with_step("angle", SpatialAngleEstimator("music", 2)).process(unknown)
    assert all(d.azimuth_deg is None for d in result.detections)


def test_neighborhood_records_actual_bins_and_unresolved_velocity():
    out = (
        processor()
        .with_step("snapshots", SnapshotSelector("rdm_neighborhood", doppler_radius=2))
        .process(observations())
    )
    for detection, spectrum in zip(out.detections, out.angle_spectra, strict=True):
        metadata = spectrum.spatial_metadata["snapshots"]
        assert metadata["shape"] == [8, 5]
        assert metadata["selection"]["doppler_bins"] == list(
            range(detection.doppler_bin - 2, detection.doppler_bin + 3)
        )
        assert detection.azimuth_deg is None
        assert metadata["independent_snapshots"] is None
        json.dumps(plain(metadata))
