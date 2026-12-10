"""自适应能量检测的量纲、复 Wishart 参考分布及失败状态。"""

import numpy as np
import pytest
from scipy.stats import f

from radarforge import AdaptiveEnergyDetector, adaptive_energy_cfar


def test_scalar_adaptive_energy_is_reference_ca_cfar():
    """M=1 时统计量就是观测模方，背景为参考均值，门限退化为 CA 闭式。"""
    values = np.array([3 + 4j, 1, 2j, 3, 4j], complex)[None, None]
    result = adaptive_energy_cfar(values, [1, 2, 3, 4], guard_bins=0, pfa=0.01)
    background = (1 + 4 + 9 + 16) / 4
    assert result.statistic_power[0, 0] == pytest.approx(25)
    assert result.background_power[0, 0] == pytest.approx(background)
    assert result.threshold_power[0, 0] == pytest.approx(background * 4 * (0.01 ** (-1 / 4) - 1))


def test_complex_covariance_matches_direct_solve_and_scaling():
    """解析线性求解对照特征分解；任意通道相位与总尺度不能改变检测判决。"""
    rng = np.random.default_rng(61)
    data = rng.normal(size=(3, 4, 15)) + 1j * rng.normal(size=(3, 4, 15))
    refs = np.arange(3, 15)
    result = adaptive_energy_cfar(data, refs, guard_bins=0, pfa=0.05)
    for d in range(4):
        z = data[:, d, refs]
        s = z @ z.conj().T / 12
        beta = np.trace(s).real / 3
        q = np.vdot(data[:, d, 0], np.linalg.solve(s, data[:, d, 0])).real
        assert result.statistic_power[d, 0] == pytest.approx(beta * q / 3)
        assert result.threshold_power[d, 0] == pytest.approx(beta * 12 / 10 * f.isf(0.05, 6, 20))
    changed = adaptive_energy_cfar(
        data * np.exp(1j * np.array([0.4, 1.2, -0.9]))[:, None, None] * 7,
        refs,
        guard_bins=0,
        pfa=0.05,
    )
    np.testing.assert_allclose(changed.statistic_power, result.statistic_power * 49, rtol=1e-12)
    np.testing.assert_allclose(changed.threshold_power, result.threshold_power * 49, rtol=1e-12)
    np.testing.assert_array_equal(changed.detections, result.detections)


@pytest.mark.parametrize("channels,rho", [(1, 0), (3, 0), (3, 0.9), (8, 0.9)])
def test_finite_training_complex_wishart_false_alarm(channels, rho):
    """每行是独立 CUT 和独立参考集合；相关复通道仍满足同协方差参考分布。"""
    rng = np.random.default_rng(714)
    trials, k, pfa = 3000, 3 * channels + 3, 0.05
    white = (
        rng.normal(size=(channels, trials, k + 1)) + 1j * rng.normal(size=(channels, trials, k + 1))
    ) / np.sqrt(2)
    covariance = (1 - rho) * np.eye(channels) + rho * np.ones((channels, channels))
    data = np.einsum("ij,jdk->idk", np.linalg.cholesky(covariance), white)
    # 让各独立试验具有不同的噪声水平，仍只检查每行第 0 个 CUT。
    data *= np.exp(np.linspace(-2, 2, trials))[None, :, None]
    result = adaptive_energy_cfar(data, range(1, k + 1), guard_bins=0, pfa=pfa)
    rate = np.mean(result.detections[:, 0])
    assert abs(rate - pfa) < 4 * np.sqrt(pfa * (1 - pfa) / trials)


def test_guard_validity_rank_and_training_failure_are_not_silent_fallback():
    rng = np.random.default_rng(10)
    data = rng.normal(size=(3, 2, 12)) + 1j * rng.normal(size=(3, 2, 12))
    valid = np.ones((2, 12), bool)
    valid[0, 1:5] = False
    result = adaptive_energy_cfar(data, range(1, 9), guard_bins=1, validity=valid)
    assert np.isinf(result.threshold_power[0, 0])
    assert result.metadata["insufficient_cells"] > 0
    rank_one = adaptive_energy_cfar(np.ones((3, 2, 12), complex), range(1, 12), guard_bins=0)
    assert not rank_one.detections.any() and np.isinf(rank_one.threshold_power).all()
    assert rank_one.metadata["ill_conditioned_cells"] == 24
    altered = data.copy()
    altered[:, :, 1] = 1e6 + 1e6j
    baseline = adaptive_energy_cfar(data, range(1, 12), guard_bins=1)
    changed = adaptive_energy_cfar(altered, range(1, 12), guard_bins=1)
    np.testing.assert_allclose(changed.threshold_power[:, 0], baseline.threshold_power[:, 0])
    with pytest.raises(TypeError):
        result.metadata["pfa_reference"] = 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"range_indices": [1, 1]},
        {"range_indices": [True]},
        {"range_indices": [1], "guard_bins": None},
        {"range_indices": [1], "pfa": 1},
    ],
)
def test_adaptive_detector_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        AdaptiveEnergyDetector(**kwargs)
