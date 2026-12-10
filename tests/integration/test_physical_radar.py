"""PD/FMCW 的功率标定、随机噪声、相干性与旧接口兼容性。"""

import numpy as np
import pytest

from radarforge import PointTarget, Radar, RadarEquation, Scene, ThermalNoise


@pytest.fixture(params=["pd", "fmcw"])
def radar(request):
    if request.param == "pd":
        return Radar.pulsed_lfm(
            fc_hz=10e9,
            bandwidth_hz=2e6,
            pulse_width_s=8e-6,
            pri_s=32e-6,
            n_pulses=64,
            fs_adc_hz=16e6,
            n_fast_samples=320,
        )
    return Radar.fmcw(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        chirp_duration_s=20e-6,
        chirp_period_s=25e-6,
        n_chirps=64,
        fs_adc_hz=50e6,
    )


def test_power_calibration_and_disable(radar):
    scene = Scene([PointTarget(300, rcs_m2=2)])
    old = radar.simulate(scene)
    explicit = radar.simulate(scene, link_budget=None, noise=None)
    np.testing.assert_array_equal(old.rx_baseband, explicit.rx_baseband)
    budget = RadarEquation(10, tx_gain_db=20, rx_gain_db=20)
    result = radar.simulate(scene, link_budget=budget)
    p = budget.received_power_w(300, 2, 10e9)
    np.testing.assert_allclose(result.rx_baseband, old.rx_baseband * np.sqrt(p), atol=1e-20)
    if result.dechirped_if is not None:
        np.testing.assert_allclose(result.dechirped_if, old.dechirped_if * np.sqrt(p), atol=1e-20)
    np.testing.assert_allclose(result.rdm.data, old.rdm.data * np.sqrt(p), atol=1e-16)
    assert result.metadata["iq_unit"] == "sqrt(W)"
    assert result.metadata["target_link_budgets_at_t0"][0]["received_power_w_at_t0"] == p
    zero = radar.simulate(scene, link_budget=budget, noise=ThermalNoise(0, 0), noise_seed=42)
    np.testing.assert_array_equal(result.rx_baseband, zero.rx_baseband)


def test_noisy_outputs_and_empty_scene(radar):
    noise, budget = ThermalNoise(290, 4), RadarEquation(1)
    a = radar.simulate(Scene(), link_budget=budget, noise=noise, noise_seed=7)
    b = radar.simulate(Scene(), link_budget=budget, noise=noise, noise_seed=7)
    c = radar.simulate(Scene(), link_budget=budget, noise=noise, noise_seed=8)
    np.testing.assert_array_equal(a.rx_baseband, b.rx_baseband)
    np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
    assert not np.array_equal(a.rx_baseband, c.rx_baseband)
    assert np.mean(abs(a.rx_baseband) ** 2) / noise.power_w(radar.fs_adc_hz) == pytest.approx(
        1, abs=0.03
    )
    assert a.metadata["noise_seed"] == 7
    if a.dechirped_if is not None:
        # LO 必须在所有 ADC 样本处为单位模；不会额外丢弃每个 Chirp 的首末噪声点。
        np.testing.assert_allclose(abs(a.dechirped_if), abs(a.rx_baseband), atol=1e-22)
        assert a.dechirped_if.shape[1] == 1000


def test_physical_cancellation_and_zero_rcs(radar):
    result = radar.simulate(
        Scene([PointTarget(300, rcs_m2=2), PointTarget(300, complex_scattering=-1, rcs_m2=2)]),
        link_budget=RadarEquation(1),
    )
    np.testing.assert_array_equal(result.rx_baseband, 0)
    zero = radar.simulate(Scene([PointTarget(300, rcs_m2=0)]), link_budget=RadarEquation(1))
    np.testing.assert_array_equal(zero.rx_baseband, 0)
    assert zero.metadata["target_link_budgets_at_t0"][0]["input_snr_db_at_t0"] is None


def test_reject_ambiguous_units(radar):
    with pytest.raises(ValueError, match="link_budget"):
        radar.simulate(Scene(), noise=ThermalNoise())
    with pytest.raises(ValueError, match="rcs_m2"):
        radar.simulate(Scene([PointTarget(300)]), link_budget=RadarEquation(1))
    with pytest.raises(ValueError, match="模长"):
        radar.simulate(
            Scene([PointTarget(300, complex_scattering=2, rcs_m2=2)]), link_budget=RadarEquation(1)
        )
