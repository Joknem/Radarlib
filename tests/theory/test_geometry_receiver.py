"""三维路径、迟滞时间、刚体与接收机的独立物理验收。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import FMCWRadar, PointTarget, PulsedLFMRadar, RadarProcessor, Scene
from radarforge.geometric_radar import GeometricRadar
from radarforge.geometry import (
    ArrayGeometry,
    GeometricScene,
    LinearTrajectory,
    PointScatterer,
    RigidMotion,
    RigidScatterer,
    geometric_echo,
    solve_path,
)
from radarforge.receiver import ReceiverChain, colored_noise, spatial_correlated_noise
from radarforge.waveforms import LFMConfig, LFMWaveform

C = 299792458.0


def test_rigid_geometry_and_velocity():
    """旋转保持局部两点距离，解析点速度与独立中心差分一致。"""
    motion = RigidMotion(
        LinearTrajectory((300, 10, 5), (2, -1, 0.5)), angular_velocity_rad_s=(1, 2, 3)
    )
    t = np.linspace(0.01, 1, 50)
    first, second = (1.0, 0, 0), (0, 2.0, 0)
    delta = motion.point(first, t) - motion.point(second, t)
    np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), np.sqrt(5), atol=1e-12)
    numeric = (motion.point(first, t + 1e-6) - motion.point(first, t - 1e-6)) / 2e-6
    np.testing.assert_allclose(motion.point_velocity(first, t), numeric, atol=3e-8)


def test_retarded_solution_constant_velocity():
    """静止单站与匀速径向散射点有解析散射时刻 ts=(ct-R0)/(c+v)。"""
    target = PointScatterer(LinearTrajectory((100000, 0, 0), (1000, 0, 0)))
    times = np.linspace(0.1, 0.2, 10)
    path = solve_path(times, target, RigidMotion(), (0, 0, 0), (0, 0, 0), retarded=True)
    scatter = (C * times - 100000) / (C + 1000)
    distance = 100000 + 1000 * scatter
    np.testing.assert_allclose(path.scatter_times_s, scatter, atol=1e-14)
    np.testing.assert_allclose(path.tx_range_m, distance, atol=1e-8)
    np.testing.assert_allclose(path.transmit_times_s, times - 2 * distance / C, atol=1e-14)


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_geometry_degenerates_to_legacy_and_same_backend(mode):
    """零平台运动、原点单通道、径向单点退化为既有完整前端。"""
    base = (
        PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160)
        if mode == "pd"
        else FMCWRadar(10e9, 8e6, 20e-6, 25e-6, 32, 8e6)
    )
    reference = base.acquire(Scene([PointTarget(300, radial_velocity_mps=3)]))
    radar = GeometricRadar(base, ArrayGeometry(np.zeros((1, 3))))
    result = radar.acquire(
        GeometricScene((PointScatterer(LinearTrajectory((300, 0, 0), (3, 0, 0))),))
    )
    np.testing.assert_allclose(
        result.range_profiles.data[0], reference.range_profiles.data[0], atol=2e-8, rtol=1e-10
    )
    output = RadarProcessor().process(result.range_profiles)
    assert output.rdm.data.shape[0] == 1
    assert output.detections


def test_exact_wideband_path_phase():
    """逐阵元完整收发路径长度直接决定载频相位，不能重复双程阵列因子。"""
    target = PointScatterer(LinearTrajectory((300, 40, 20)))
    array = ArrayGeometry(np.array([[0, 0, 0], [0, 2, 1.0]]))
    times = np.array([0.01, 0.02])
    waveform = LFMWaveform(LFMConfig(0, 1, 1e6))
    echo = geometric_echo(waveform, GeometricScene((target,)), times, 10e9, array)
    position = np.array([300, 40, 20])
    length = np.linalg.norm(position) + np.linalg.norm(position - array.positions_m, axis=1)
    expected = np.exp(-2j * np.pi * 10e9 * length / C)
    np.testing.assert_allclose(echo, expected[:, None] * np.ones((1, 2)), atol=1e-10)


def test_rotating_point_microdoppler():
    """载频差分相位给出的路径速度与刚体瞬时速度投影一致。"""
    motion = RigidMotion(LinearTrajectory((1000, 0, 0)), angular_velocity_rad_s=(0, 0, 10))
    point = RigidScatterer(motion, (0.2, 0, 0))
    times = np.arange(1000) / 20000 + 0.01
    waveform = LFMWaveform(LFMConfig(0, 1, 1e6))
    echo = geometric_echo(
        waveform, GeometricScene((point,)), times, 10e9, ArrayGeometry(np.zeros((1, 3)))
    )[0]
    frequency = np.angle(echo[1:] * echo[:-1].conj()) / (2 * np.pi * np.diff(times))
    middle = (times[1:] + times[:-1]) / 2
    position = point.position(middle)
    velocity = motion.point_velocity(point.local_m, middle)
    radial = np.sum(position * velocity, axis=1) / np.linalg.norm(position, axis=1)
    np.testing.assert_allclose(frequency, -2 * 10e9 / C * radial, atol=1e-4)


def test_filter_enbw_decimation_and_nonlinear_residual():
    """FIR 带宽由平方权重决定；ADC 实际输出不能由分量单独量化再相加。"""
    chain = ReceiverChain(taps=(0.25, 0.25, 0.25, 0.25), decimation=2)
    assert chain.equivalent_noise_bandwidth_hz(8e6) == pytest.approx(2e6)
    rng = np.random.default_rng(8)
    signal = np.ones((2, 4, 1000), complex) * 0.2
    noise = 0.1 * (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape))
    output = chain.apply(signal, noise, 8e6)
    assert output.fs_hz == 4e6 and output.received.shape[-1] == 500
    np.testing.assert_allclose(output.received, output.reference + output.residual)
    adc = ReceiverChain(adc_bits=3, full_scale=1)
    nonlinear = adc.apply(signal * 5, noise, 8e6)
    assert not nonlinear.linear and nonlinear.input_saturation_fraction > 0
    separate = (
        adc.apply(signal * 5, np.zeros_like(noise), 8e6).received
        + adc.apply(np.zeros_like(signal), noise, 8e6).received
    )
    assert not np.array_equal(separate, nonlinear.received)
    with pytest.raises(ValueError, match="抗混叠"):
        ReceiverChain(decimation=2)


def test_correlated_noise_covariance_and_color():
    """空间协方差与时间一阶自相关分别对照解析期望。"""
    covariance = np.array([[1, 0.6j], [-0.6j, 2]])
    values = spatial_correlated_noise(covariance, 100000, seed=7)
    np.testing.assert_allclose(values @ values.conj().T / values.shape[1], covariance, atol=0.025)
    taps = np.array([1, 0.5 + 0.2j])
    samples = colored_noise((1, 150000), taps, 2, seed=4)[0]
    assert np.mean(abs(samples) ** 2) == pytest.approx(2, abs=0.025)
    expected = 2 * taps[1] * taps[0].conjugate() / sum(abs(taps) ** 2)
    assert np.mean(samples[1:] * samples[:-1].conj()) == pytest.approx(expected, abs=0.025)


def test_discrete_waveform_and_geometric_frontend():
    """离散样本的分数插值及完整 PD 前端退化到采样时刻的解析波形。"""
    from radarforge import LFMConfig, LFMWaveform, SampledPulseTrain, SampledWaveform

    samples = SampledWaveform(np.array([1 + 0j, 1j]), 10)
    assert samples.evaluate(0.05) == pytest.approx(0.5 + 0.5j)
    assert samples.evaluate(0.15) == pytest.approx(0.5j)
    assert samples.evaluate(0.2) == 0
    train = SampledPulseTrain(samples, 0.3, 3)
    np.testing.assert_allclose(train.evaluate(np.array([0.0, 0.3, 0.6])), 1, atol=1e-14)
    radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 16, 8e6, 160)
    _, iq = LFMWaveform(LFMConfig(2e6, 8e-6, 8e6, -1e6)).sample()
    scene = GeometricScene((PointScatterer(LinearTrajectory((299.792458, 0, 0))),))
    base = GeometricRadar(radar, ArrayGeometry.ula(1, 0.01))
    discrete = replace(base, pulse_waveform=SampledWaveform(iq, 8e6))
    np.testing.assert_allclose(
        base.acquire(scene).range_profiles.data,
        discrete.acquire(scene).range_profiles.data,
        atol=1e-8,
    )


def test_channel_impairment_and_nonlinear_output_reference():
    """增益/相位作用于真实观测，非线性残差仍按观测减参考定义。"""
    gains = (1 + 0j, 0 + 2j)
    signal = np.ones((2, 4, 20), complex) * 0.3
    noise = np.ones_like(signal) * 0.2
    receiver = ReceiverChain(channel_gains=gains, adc_bits=3, full_scale=0.7)
    output = receiver.apply(signal, noise, 10)
    np.testing.assert_array_equal(output.received, output.reference + output.residual)
    assert not output.linear and output.input_saturation_fraction > 0
