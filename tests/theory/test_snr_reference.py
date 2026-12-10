"""SNR 标定、统计参考、带宽不变性及功率色标的理论测试。"""

import numpy as np
import pytest

from radarforge import PointTarget, PulsedLFMRadar, RadarEquation, Scene, SNRNoise, ThermalNoise
from radarforge.plotting import rdm_power_db


@pytest.mark.parametrize(
    "kwargs",
    [
        {"snr_db": np.inf, "reference": "window"},
        {"snr_db": np.nan, "reference": "window"},
        {"snr_db": 0, "reference": "unknown"},
        {"snr_db": 0, "reference": "mask"},
        {"snr_db": 0, "reference": "mask", "reference_mask": [False]},
        {"snr_db": 0, "reference": "mask", "reference_mask": [1]},
        {"snr_db": 0, "reference": "window", "target_index": 0},
        {"snr_db": 0, "reference": "target_t0", "target_index": -1},
        {"snr_db": 0, "reference": "target_t0", "target_index": True},
        {"snr_db": 0, "reference": "fixed", "reference_power": 1},
        {"snr_db": 0, "reference": "fixed", "reference_power": 0, "power_unit": "W"},
        {"snr_db": 0, "reference": "window", "reference_power": 1},
    ],
)
def test_invalid_reference_is_explicit(kwargs):
    """错误或歧义参考在配置阶段被拒绝，不静默切换标定方式。"""
    with pytest.raises(ValueError):
        SNRNoise(**kwargs)


def test_noise_power_and_mask_snapshot():
    mask = np.array([[True, False]])
    model = SNRNoise(snr_db=10, reference="mask", reference_mask=mask)
    assert model.power_for_reference(2) == pytest.approx(0.2)
    mask[:] = False
    assert model.reference_mask[0, 0]
    assert not model.reference_mask.flags.writeable
    for invalid in [0, -1, np.inf]:
        with pytest.raises(ValueError):
            model.power_for_reference(invalid)
    with pytest.raises(ValueError):
        SNRNoise(snr_db=1e10, reference="window").power_for_reference(1)


def test_sampling_bandwidth_changes_input_not_matched_output_snr():
    """保持物理脉宽/信号/噪声谱密度，fs 翻倍：输入降 3dB，脉压后不变。"""
    input_snr, output_snr = [], []
    distance = 599.584916
    for fs in [8e6, 16e6]:
        radar = PulsedLFMRadar(10e9, 4e6, 8e-6, 32e-6, 64, fs, round(20e-6 * fs))
        result = radar.simulate(
            Scene([PointTarget(distance, rcs_m2=1)]),
            link_budget=RadarEquation(1),
            noise=ThermalNoise(),
            noise_seed=3,
        )
        input_snr.append(result.metadata["target_link_budgets_at_t0"][0]["input_snr_db_at_t0"])
        stage = result.components["range_compressed"]
        mask = np.zeros(stage.signal.shape, dtype=bool)
        mask[:, np.argmin(abs(result.rdm.range_axis_m - distance))] = True
        output_snr.append(stage.snr_report(mask, scope="已知目标距离单元，跨脉冲").expected_snr_db)
    assert input_snr[1] - input_snr[0] == pytest.approx(-10 * np.log10(2))
    assert output_snr[1] == pytest.approx(output_snr[0], abs=0.15)


def test_shared_plot_reference_and_expected_noise():
    """色标以同一功率为分母，不能各自除自身峰值，也不能除本次噪声样本。"""
    signal = np.array([[2, 1]], dtype=complex)
    observed = np.array([[3, 1j]], dtype=complex)
    np.testing.assert_allclose(rdm_power_db(signal, reference_power=4), [[0, -6.020599913]])
    np.testing.assert_allclose(
        rdm_power_db(observed, reference_power=4), 10 * np.log10([[2.25, 0.25]])
    )
    np.testing.assert_allclose(
        rdm_power_db(signal, expected_noise_power=0.5), 10 * np.log10([[8, 2]])
    )
    values = rdm_power_db(signal, expected_noise_power=np.array([0, 0.5]))
    assert np.isnan(values[0, 0])
    with pytest.raises(ValueError, match="无噪声"):
        rdm_power_db(signal, expected_noise_power=0)
    with pytest.raises(ValueError, match="同时"):
        rdm_power_db(signal, reference_power=4, expected_noise_power=1)
