"""脉冲压缩前的波形、传播和接收窗口测试。"""

from __future__ import annotations

import numpy as np
import pytest

from radarforge import (
    LFMConfig,
    LFMPulseTrain,
    LFMPulseTrainConfig,
    LFMWaveform,
    PointTarget,
    Scene,
    simulate_pd_receive,
    simulate_point_target_echo,
    simulate_scene_echo,
    two_way_delay_seconds,
)


def make_pulse_train() -> LFMPulseTrain:
    """创建测试用的 10 μs LFM、100 μs PRI 脉冲串。"""
    pulse = LFMConfig(20e6, 10e-6, 100e6)
    return LFMPulseTrain(LFMPulseTrainConfig(pulse, pri_s=100e-6, n_pulses=3))


def test_pulse_train_has_separated_active_windows() -> None:
    """脉冲串只在每个 PRI 的前 pulse_width 区间非零。"""
    train = make_pulse_train()
    times = np.array([0.0, 9.9e-6, 10e-6, 99.9e-6, 100e-6, 110e-6, 300e-6])
    values = train.evaluate(times)

    assert values[0] != 0j
    assert values[1] != 0j
    assert values[2] == 0j
    assert values[3] == 0j
    assert values[4] != 0j
    assert values[5] == 0j
    assert values[6] == 0j


def test_two_way_delay_uses_range_not_one_way_delay() -> None:
    """150 m 目标的时延应是双程距离除以光速。"""
    expected = 2.0 * 150.0 / 299_792_458.0
    assert two_way_delay_seconds(150.0) == pytest.approx(expected)


def test_static_target_echo_has_delay_and_carrier_phase() -> None:
    """静止目标回波等于延迟波形乘以传播载频相位。"""
    waveform = LFMWaveform(LFMConfig(1e6, 20e-6, 10e6))
    target = PointTarget(150.0, complex_scattering=0.75 - 0.25j)
    fc_hz = 10e9
    times = np.array([10.1e-6, 12.0e-6])
    actual = simulate_point_target_echo(waveform, target, times, fc_hz)
    tau = two_way_delay_seconds(150.0)
    expected = (
        target.complex_scattering
        * waveform.evaluate(times - tau)
        * np.exp(-1j * 2.0 * np.pi * fc_hz * tau)
    )

    np.testing.assert_allclose(actual, expected)


def test_moving_target_phase_change_has_recognitionable_sign() -> None:
    """远离目标的传播相位随时间降低，验证多普勒符号约定。"""
    # 用零带宽恒包络波形隔离传播载频相位，避免把 Chirp 自身的相位变化
    # 与运动目标的多普勒相位混在同一个断言中。
    waveform = LFMWaveform(LFMConfig(0.0, 100e-6, 10e6))
    target = PointTarget(150.0, radial_velocity_mps=30.0)
    fc_hz = 10e9
    times = np.array([10.0e-6, 10.1e-6])
    values = simulate_point_target_echo(waveform, target, times, fc_hz)
    phase_difference = np.angle(values[1] * np.conj(values[0]))
    wavelength = 299_792_458.0 / fc_hz
    expected = -4.0 * np.pi * target.radial_velocity_mps * (times[1] - times[0]) / wavelength

    # 这里只比较包裹到 [-π, π] 的相位增量。
    expected_wrapped = np.angle(np.exp(1j * expected))
    assert phase_difference == pytest.approx(expected_wrapped, abs=1e-8)


def test_two_opposite_scatterers_cancel_coherently() -> None:
    """同距目标的复散射系数相差 π 时，回波应相消。"""
    waveform = LFMWaveform(LFMConfig(1e6, 20e-6, 10e6))
    scene = Scene(
        [
            PointTarget(150.0, complex_scattering=1.0 + 0.0j),
            PointTarget(150.0, complex_scattering=-1.0 + 0.0j),
        ]
    )
    result = simulate_scene_echo(waveform, scene, np.array([10.1e-6, 12e-6]), 10e9)

    np.testing.assert_allclose(result, 0.0j, atol=1e-12)


def test_pd_receive_window_shape_and_metadata() -> None:
    """PD 原始接收窗口 shape 为 pulses × fast samples。"""
    train = make_pulse_train()
    scene = Scene([PointTarget(300.0)])
    result = simulate_pd_receive(train, scene, 10e9, n_fast_samples=32, fs_adc_hz=20e6)

    assert result.rx_baseband.shape == (3, 32)
    assert result.absolute_times_s.shape == (3, 32)
    np.testing.assert_allclose(result.sweep_start_times_s, [0.0, 100e-6, 200e-6])


def test_invalid_target_that_reaches_radar_is_rejected() -> None:
    """匀速模型在窗口内穿过 R=0 时必须明确失败。"""
    waveform = LFMWaveform(LFMConfig(1e6, 1e-3, 1e6))
    target = PointTarget(1.0, radial_velocity_mps=-2_000.0)
    with pytest.raises(ValueError, match="穿过雷达"):
        simulate_point_target_echo(waveform, target, np.array([0.0, 1e-3]), 1e9)
