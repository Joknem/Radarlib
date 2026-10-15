"""LFM 波形的理论验收测试。"""

from __future__ import annotations

import numpy as np
import pytest

from radarforge import LFMConfig, LFMWaveform


def test_lfm_magnitude_and_outside_pulse_are_correct() -> None:
    """有效区间幅度恒定，脉冲外严格为零。"""
    waveform = LFMWaveform(LFMConfig(20e6, 10e-6, 100e6, amplitude=2.5))
    times = np.array([-1e-6, 0.0, 2e-6, 9.999e-6, 10e-6, 12e-6])
    values = waveform.evaluate(times)

    np.testing.assert_allclose(np.abs(values[1:4]), 2.5)
    np.testing.assert_equal(values[[0, 4, 5]], 0.0j)


@pytest.mark.parametrize("fs_hz", [50e6, 100e6])
def test_lfm_instantaneous_frequency_has_expected_slope(fs_hz: float) -> None:
    """解包裹相位的数值导数应符合线性调频斜率。"""
    config = LFMConfig(20e6, 10e-6, fs_hz, start_frequency_hz=-5e6)
    waveform = LFMWaveform(config)
    times, values = waveform.sample()
    phase = np.unwrap(np.angle(values))
    frequency = np.gradient(phase, times) / (2.0 * np.pi)
    expected = config.start_frequency_hz + waveform.slope_hz_per_s * times

    # 边界点的中心差分误差较大，只检查脉冲内部。
    np.testing.assert_allclose(frequency[2:-2], expected[2:-2], rtol=0, atol=fs_hz / 20)


def test_lfm_scalar_evaluation_and_initial_phase() -> None:
    """标量输入返回 Python complex，且初始相位可控。"""
    waveform = LFMWaveform(LFMConfig(1e6, 2e-6, 10e6, phase_rad=np.pi / 3))
    value = waveform.evaluate(0.0)

    assert isinstance(value, complex)
    np.testing.assert_allclose(value, np.exp(1j * np.pi / 3))


def test_invalid_lfm_configuration_is_rejected() -> None:
    """非法时间和采样参数必须明确报错。"""
    with pytest.raises(ValueError, match="duration_s"):
        LFMConfig(1e6, 0.0, 10e6)
    with pytest.raises(ValueError, match="fs_hz"):
        LFMConfig(1e6, 1e-6, -1.0)
