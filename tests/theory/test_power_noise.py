"""雷达方程、RCS、统计噪声和匹配滤波增益的独立理论验收。"""

import numpy as np
import pytest

from radarforge import (
    LFMConfig,
    LFMWaveform,
    PointTarget,
    Radar,
    RadarEquation,
    Scene,
    ThermalNoise,
    measure_snr_db,
    rcs_dbsm_to_m2,
    rcs_m2_to_dbsm,
    simulate_point_target_echo,
    snr_db,
)

C = 299_792_458.0
K = 1.380649e-23


def test_rcs_units_and_zero():
    """dBsm 是功率/面积比，因此 10 dBsm=10 m²，零面积=-inf。"""
    np.testing.assert_allclose(rcs_dbsm_to_m2([-10, 0, 10]), [0.1, 1, 10])
    np.testing.assert_allclose(rcs_m2_to_dbsm([0.1, 1, 10]), [-10, 0, 10])
    assert rcs_dbsm_to_m2(-np.inf) == 0
    assert rcs_m2_to_dbsm(0) == -np.inf


def test_equation_absolute_calibration():
    """λ=1m，Gt=10、Gr=100、L=10，Pr 可手算为 200/(4π)³。"""
    budget = RadarEquation(2, tx_gain_db=10, rx_gain_db=20, system_loss_db=10)
    assert budget.received_power_w(1, 1, C) == pytest.approx(200 / (4 * np.pi) ** 3)
    assert budget.received_power_w(1, 0, C) == 0
    assert RadarEquation(0).received_power_w(1, 1, C) == 0


def test_amplitude_range_rcs_phase_and_motion():
    """幅度∝sqrt(σ)/R²，运动中的幅度每个样本更新，传播相位不改变。"""
    wave = LFMWaveform(LFMConfig(0, 0.1, 1e6))
    times = np.array([0.001, 0.002])
    budget = RadarEquation(1)
    target = PointTarget(300, 30, 1j, rcs_m2=1)
    normalized = simulate_point_target_echo(wave, target, times, 10e9)
    physical = simulate_point_target_echo(wave, target, times, 10e9, link_budget=budget)
    power = budget.received_power_w(300 + 30 * times, 1, 10e9)
    np.testing.assert_allclose(physical / normalized, np.sqrt(power), atol=1e-20)
    base = simulate_point_target_echo(
        wave, PointTarget(300, rcs_m2=1), times, 10e9, link_budget=budget
    )
    far = simulate_point_target_echo(
        wave, PointTarget(600, rcs_m2=1), times, 10e9, link_budget=budget
    )
    large = simulate_point_target_echo(
        wave, PointTarget(300, rcs_m2=4), times, 10e9, link_budget=budget
    )
    np.testing.assert_allclose(abs(far) / abs(base), 0.25)
    np.testing.assert_allclose(abs(far) ** 2 / abs(base) ** 2, 1 / 16)
    np.testing.assert_allclose(abs(large) / abs(base), 2)


def test_thermal_budget():
    """源温度 290 K 时退化为 kTBF；非标准源温度不重复乘 NF。"""
    noise = ThermalNoise(290, 10)
    assert noise.power_w(1e6) == pytest.approx(K * 290 * 10 * 1e6, rel=1e-12, abs=0)
    assert ThermalNoise(100, 10).equivalent_temperature_k == pytest.approx(100 + 290 * 9)
    assert noise.power_w(2e6) == 2 * noise.power_w(1e6)


def test_noise_statistics_and_random_state():
    """检查总功率、I/Q 半功率、均值、互相关，以及局部 RNG 的复现。"""
    noise = ThermalNoise(290, 3)
    power = noise.power_w(20e6)
    np.random.seed(99)
    expected = np.random.random(3)
    np.random.seed(99)
    first = noise.sample((200_000,), 20e6, 42)
    np.testing.assert_array_equal(np.random.random(3), expected)
    np.testing.assert_array_equal(first, noise.sample(first.shape, 20e6, 42))
    second = noise.sample(first.shape, 20e6, 43)
    assert not np.array_equal(first, second)
    for data in (first, second):
        assert np.mean(abs(data) ** 2) / power == pytest.approx(1, abs=0.015)
        assert np.var(data.real) / power == pytest.approx(0.5, abs=0.01)
        assert np.var(data.imag) / power == pytest.approx(0.5, abs=0.01)
        assert abs(np.mean(data)) / np.sqrt(power) < 0.01
        assert abs(np.mean(data.real * data.imag)) / power < 0.01
        assert abs(np.mean(data[1:] * data[:-1].conj())) / power < 0.01


def test_snr_conventions():
    assert snr_db(10, 1) == pytest.approx(10)
    assert snr_db(0, 1) == -np.inf
    assert snr_db(1, 0) == np.inf
    with pytest.raises(ValueError):
        snr_db(0, 0)
    clean = np.array([2, 0], dtype=complex)
    noisy = clean + np.array([1j, 1])
    assert measure_snr_db(clean, noisy) == pytest.approx(10 * np.log10(2))
    assert measure_snr_db(clean, noisy, np.array([True, False])) == pytest.approx(10 * np.log10(4))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RadarEquation(-1),
        lambda: RadarEquation(np.nan),
        lambda: RadarEquation(1, system_loss_db=-1),
        lambda: RadarEquation(1, rx_gain_db=np.inf),
        lambda: ThermalNoise(-1),
        lambda: ThermalNoise(290, -1),
        lambda: ThermalNoise(np.nan),
        lambda: PointTarget(300, rcs_m2=-1),
        lambda: PointTarget(300, rcs_m2=np.inf),
        lambda: rcs_m2_to_dbsm(-1),
        lambda: rcs_dbsm_to_m2(np.nan),
        lambda: ThermalNoise().power_w(0),
        lambda: ThermalNoise().sample((2,), 1e6, -1),
        lambda: RadarEquation(1).received_power_w(0, 1, 1e9),
        lambda: RadarEquation(1).received_power_w(1, 1, 0),
    ],
)
def test_invalid_physical_parameters(factory):
    with pytest.raises(ValueError):
        factory()


def test_matched_filter_snr_monte_carlo():
    """完整脉冲+白噪声，输出 SNR 为 Pr*T/(kTeq)，不把图上峰底比当 SNR。"""
    fs = 16e6
    duration = 8e-6
    radar = Radar.pulsed_lfm(
        fc_hz=10e9,
        bandwidth_hz=8e6,
        pulse_width_s=duration,
        pri_s=32e-6,
        n_pulses=1024,
        fs_adc_hz=fs,
        n_fast_samples=320,
    )
    scene = Scene([PointTarget(64 / fs * C / 2, rcs_m2=1)])
    noise = ThermalNoise(290, 3)
    budget = RadarEquation(1, tx_gain_db=20, rx_gain_db=20)
    clean = radar.simulate(scene, link_budget=budget)
    noisy = radar.simulate(scene, link_budget=budget, noise=noise, noise_seed=123)
    # 所有脉冲都看同一个已知延迟单元，避开卷积边缘与峰搜索偏差。
    peak = np.argmax(abs(clean.range_compressed[0]))
    measured = measure_snr_db(clean.range_compressed[:, peak], noisy.range_compressed[:, peak])
    received = budget.received_power_w(scene.targets[0].range_m, 1, 10e9)
    expected_output = 10 * np.log10(received * duration / (K * noise.equivalent_temperature_k))
    assert measured == pytest.approx(expected_output, abs=0.5)
    active = abs(clean.rx_baseband) > 0
    measured_input = measure_snr_db(clean.rx_baseband, noisy.rx_baseband, active)
    expected_input = float(snr_db(received, noise.power_w(fs)))
    assert measured_input == pytest.approx(expected_input, abs=0.1)
    assert measured - measured_input == pytest.approx(10 * np.log10(fs * duration), abs=0.5)
