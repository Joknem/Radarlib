"""二维测角的独立平面波、功率、镜像、秩与统计模型验收。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    AngleMapResult,
    ChannelDescriptor,
    DirectionalArray,
    DirectionAngleEstimator,
    RangeProfileBlock,
    SampleCovariance,
    SnapshotSelector,
    angle_map_from_covariance,
    estimate_covariance,
)
from radarforge.spatial import CovarianceResult

FC = 10e9
WAVELENGTH = 299792458 / FC


def planar_positions(n=4):
    """yz 平面半波长阵列，通道编号先沿 z 再沿 y；不用待测构造器。"""
    return np.array([[0, y, z] for y in range(n) for z in range(n)], float) * WAVELENGTH / 2


def analytic_response(positions, angles, sign=1):
    """独立解析平面波：x/y/z 基线分别投影到三个方向余弦。"""
    az, el = np.deg2rad(np.asarray(angles)).T
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.exp(sign * 2j * np.pi / WAVELENGTH * (positions - positions[0]) @ direction)


def _coherent_planar_block():
    """构造两个共享同一慢时间波形的相干平面波，独立于测角实现。"""
    positions = planar_positions(4)
    channels = tuple(
        ChannelDescriptor(str(i), "rx", tuple(position), True)
        for i, position in enumerate(positions)
    )
    steering = analytic_response(positions, [[-22, -10], [25, 20]])
    tone = np.exp(2j * np.pi * np.arange(64) / 64)
    data = (steering @ np.array([1.0, 0.7]))[:, None] * tone[None, :]
    return RangeProfileBlock(
        data[:, :, None],
        np.array([100.0]),
        np.arange(64) * 1e-6,
        channels,
        "receive",
        True,
        True,
        {"fc_hz": FC, "range_method": "external"},
        {"iq_unit": "normalized"},
    )


def test_planar_smoothing_recovers_coherent_pair_and_records_nonindependent_columns():
    block = _coherent_planar_block()
    selector = SnapshotSelector("range_pulses", planar_smoothing_shape=(3, 3))
    snapshots = selector.process(block, None, {"range_bin": 0, "doppler_bin": 0})
    assert snapshots.data.shape == (9, 256)
    assert snapshots.selection["planar_spatial_smoothing"]["subarray_count"] == 4
    covariance = SampleCovariance().process(snapshots, None, {})
    assert covariance.effective_elements == 9
    assert covariance.metadata["smoothing_subarrays"] == 4
    eigenvalues = np.linalg.eigvalsh(covariance.matrix)
    assert eigenvalues[-2] > 1e-4 * eigenvalues[-1]
    # 原始整阵列相干协方差只有一个显著特征值；空间平滑后恢复两个源子空间。
    raw = SampleCovariance().process(
        SnapshotSelector("range_pulses").process(block, None, {"range_bin": 0, "doppler_bin": 0}),
        None,
        {},
    )
    assert raw.metadata["smoothing_subarrays"] == 1
    assert np.linalg.eigvalsh(raw.matrix)[-2] < 1e-10 * np.linalg.eigvalsh(raw.matrix)[-1]
    result = DirectionAngleEstimator(
        "music", tuple(range(-60, 61, 2)), tuple(range(-40, 41, 2)), 2, 1
    ).process(
        covariance,
        None,
        {
            "array": DirectionalArray(np.array([c.position_m for c in snapshots.channels])),
            "fc_hz": FC,
            "phase_convention": "receive",
        },
    )
    assert sorted(map(tuple, result.estimated_directions_deg)) == [(-22.0, -10.0), (26.0, 20.0)]


@pytest.mark.parametrize("convention,sign", [("receive", 1), ("conjugated", -1)])
@pytest.mark.parametrize("algorithm", ["bartlett", "mvdr", "music"])
def test_single_direction_signed_phase_and_absolute_power(convention, sign, algorithm):
    positions = planar_positions()
    a = analytic_response(positions, [[24, -16]], sign)
    matrix = 3 * a @ a.conj().T + 0.2 * np.eye(len(a))
    covariance = CovarianceResult(matrix, 64, len(a), 0)
    result = angle_map_from_covariance(
        covariance,
        DirectionalArray(positions),
        FC,
        np.arange(-60, 61, 2),
        np.arange(-40, 41, 2),
        algorithm=algorithm,
        phase_convention=convention,
        planar_side=1,
    )
    np.testing.assert_array_equal(result.estimated_directions_deg, [[24, -16]])
    if algorithm != "music":
        assert result.power.max() == pytest.approx(3 + 0.2 / len(a), rel=1e-12)
    np.testing.assert_allclose(
        DirectionalArray(positions).steering_vector(24, -16, FC, phase_convention=convention),
        a[:, 0],
        atol=3e-15,
    )
    assert result.power.shape == (41, 61)
    assert not result.power.flags.writeable


def test_two_sources_same_azimuth_keep_elevation_pairing_and_colored_reference():
    positions = planar_positions()
    a = analytic_response(positions, [[20, -20], [20, 24]])
    rng = np.random.default_rng(20261026)
    factor = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    noise = factor @ factor.conj().T / 50 + np.eye(16)
    covariance = CovarianceResult(
        a @ np.diag([2.0, 0.7]) @ a.conj().T + noise, 128, 16, 0, noise_matrix=noise
    )
    result = angle_map_from_covariance(
        covariance,
        DirectionalArray(positions),
        FC,
        np.arange(-60, 61, 2),
        np.arange(-40, 41, 2),
        algorithm="music",
        n_sources=2,
        planar_side=1,
    )
    assert sorted(map(tuple, result.estimated_directions_deg)) == [(20.0, -20.0), (20.0, 24.0)]
    assert result.statistic == "pseudospectrum"


def test_nonplanar_array_and_rigid_coordinate_rotation_preserve_spectrum():
    from scipy.spatial.transform import Rotation

    p = planar_positions(3)
    p[-1, 0] = WAVELENGTH / 3
    a = analytic_response(p, [[120, 20]])
    covariance = estimate_covariance(a, diagonal_loading=0.01)
    result = angle_map_from_covariance(
        covariance,
        DirectionalArray(p),
        FC,
        np.arange(-178, 180, 2),
        np.arange(-40, 41, 2),
        algorithm="mvdr",
    )
    np.testing.assert_array_equal(result.estimated_directions_deg, [[120, 20]])
    assert not result.spatial_metadata["geometry"]["mirror_ambiguity"]
    rotated = Rotation.from_euler("z", 30, degrees=True).apply(p)
    shifted = rotated + [4, -2, 3]
    np.testing.assert_allclose(
        DirectionalArray(shifted).steering_vector(150, 20, FC), a[:, 0], atol=2e-13
    )


def test_planar_mirror_requires_explicit_prior_and_scan_stays_in_halfspace():
    array = DirectionalArray(planar_positions(3))
    np.testing.assert_allclose(
        array.steering_vector(30, 20, FC), array.steering_vector(150, 20, FC), atol=1e-14
    )
    covariance = estimate_covariance(array.steering_vector(30, 20, FC)[:, None])
    with pytest.raises(ValueError, match="planar_side"):
        angle_map_from_covariance(covariance, array, FC, [-40, 40], [-30, 30])
    with pytest.raises(ValueError, match="半空间"):
        angle_map_from_covariance(covariance, array, FC, [-120, 120], [-30, 30], planar_side=1)
    result = angle_map_from_covariance(
        covariance, array, FC, np.arange(110, 171), np.arange(-30, 31), planar_side=-1
    )
    np.testing.assert_array_equal(result.estimated_directions_deg, [[150, 20]])
    assert result.spatial_metadata["geometry"]["hemisphere_is_prior"]


def test_grid_aliases_and_zero_covariance_do_not_create_unique_evidence():
    array = DirectionalArray(planar_positions(3) * 2)
    a = array.steering_vector(30, 0, FC)
    covariance = estimate_covariance(a[:, None])
    result = angle_map_from_covariance(
        covariance, array, FC, np.arange(-60, 61), np.arange(-40, 41), planar_side=1
    )
    assert result.spatial_metadata["aliased_candidate_indices"] == [0]
    zero = replace(covariance, matrix=np.zeros((9, 9), complex))
    for method in ("bartlett", "mvdr", "music"):
        result = angle_map_from_covariance(
            zero, array, FC, [-60, 60], [-40, 40], planar_side=1, algorithm=method
        )
        assert not result.power.any()
        assert result.estimated_directions_deg.shape == (0, 2)


def test_degenerate_aperture_covariance_and_result_protocol_rejected():
    with pytest.raises(ValueError, match="线阵"):
        DirectionalArray(np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]]))
    with pytest.raises(ValueError, match="重合"):
        DirectionalArray(np.zeros((4, 3)))
    array = DirectionalArray(planar_positions(3))
    covariance = estimate_covariance(np.ones((9, 1), complex))
    with pytest.raises(ValueError, match="正定"):
        angle_map_from_covariance(
            covariance, array, FC, [-30, 30], [-20, 20], planar_side=1, algorithm="mvdr"
        )
    with pytest.raises(ValueError, match="一维平滑"):
        angle_map_from_covariance(
            estimate_covariance(np.ones((8, 2), complex)),
            array,
            FC,
            [-30, 30],
            [-20, 20],
            planar_side=1,
        )
    with pytest.raises(ValueError, match="候选"):
        AngleMapResult(
            np.array([-30, 30]),
            np.array([-20, 20]),
            np.ones((2, 2)),
            1,
            "receive",
            "plugin",
            "power",
            np.array([[10, 45]]),
        )
