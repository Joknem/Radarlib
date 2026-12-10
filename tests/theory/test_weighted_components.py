"""空间有色背景下的 GLS 系数、残差尺度和固定候选统计边界。"""

import numpy as np
import pytest

from radarforge import ComponentBackground, SpatialCellResolver, UniformLinearArray
from radarforge import resolve_spatial_components as resolve


def steering(angles, sign=1, m=8):
    """独立半波长平面波表达式，不调用生产导向实现。"""
    return np.exp(sign * 1j * np.pi * np.arange(m)[:, None] * np.sin(np.deg2rad(angles)))


def colored_matrix(m=8):
    """同时含非等功率及复数空间相关，避免只检验实对角权重。"""
    delta = np.arange(m)[:, None] - np.arange(m)[None, :]
    gains = np.linspace(0.6, 2.0, m)
    return gains[:, None] * gains[None, :] * 0.92 ** abs(delta) * np.exp(0.7j * delta)


ARRAY = UniformLinearArray(8, 299792458 / 10e9 / 2)


@pytest.mark.parametrize("convention,sign", [("receive", 1), ("conjugated", -1)])
def test_gls_matches_independent_normal_equations_and_residual_gain(convention, sign):
    """解析构造加权正交残差，验证系数功率与逆 Gram 对角噪声尺度。"""
    a = steering([-20, 30], sign)
    noise = colored_matrix() if sign == 1 else colored_matrix().conj()
    factor = np.linalg.cholesky(noise)
    white_a = np.linalg.solve(factor, a)
    q, _ = np.linalg.qr(white_a, mode="complete")
    coefficients = np.array([2 + 1j, 0.3 - 0.2j])
    z = a @ coefficients + factor @ (0.2 * q[:, 2])
    gram = a.conj().T @ np.linalg.solve(noise, a)
    exact = np.linalg.solve(gram, a.conj().T @ np.linalg.solve(noise, z))
    expected_variance = 0.04 / 6 * np.linalg.inv(gram).diagonal().real
    for scale in (1e-200, 1, 1e200):
        result = resolve(
            z, ARRAY, 10e9, [-20, 30], phase_convention=convention, noise_covariance=noise * scale
        )
        assert result.status == "resolved_multiple"
        np.testing.assert_allclose(result.coefficient_power, abs(exact) ** 2, rtol=1e-12)
        np.testing.assert_allclose(result.component_noise_power, expected_variance, rtol=1e-12)
        assert result.background_metadata["fit_metric"] == "inverse_background_shape"
        assert result.background_metadata["probability_calibrated"] is False
    white = resolve(z, ARRAY, 10e9, [-20, 30], phase_convention=convention)
    ordinary = np.linalg.lstsq(a, z, rcond=None)[0]
    np.testing.assert_allclose(white.coefficient_power, abs(ordinary) ** 2)
    assert not np.allclose(abs(ordinary) ** 2, abs(coefficients) ** 2, rtol=1e-5)


def test_white_weight_and_candidate_permutation_preserve_original_fit():
    """白参考退化到原算法；候选排序和输入幅度不改变最终角度集合。"""
    a = steering([-20, 30])
    q, _ = np.linalg.qr(a, mode="complete")
    z = a @ np.array([1 + 0.2j, 0.4j]) + 0.05 * q[:, 2]
    baseline = resolve(z, ARRAY, 10e9, [-20, 30])
    for amplitude in (1e-8, 1, 1e8):
        weighted = resolve(amplitude * z, ARRAY, 10e9, [30, -20], noise_covariance=np.eye(8) * 3)
        np.testing.assert_allclose(
            weighted.coefficient_power[::-1], amplitude**2 * np.asarray(baseline.coefficient_power)
        )
        np.testing.assert_allclose(weighted.component_ratio_db[::-1], baseline.component_ratio_db)
        assert weighted.describe()["resolved_angles_deg"] == [-20, 30]
    description = SpatialCellResolver().describe()
    assert "background" not in description["parameters"]
    assert description["background_model"] == "spatial_white_residual_diagnostic"
    assert "background_metadata" not in baseline.describe()


def test_fixed_candidates_known_colored_background_has_f_tail_and_unbiased_scale():
    """固定候选及已知形状时验证 F(2,2q)；不把此尾概率用于数据选择后的候选。"""
    rng = np.random.default_rng(904)
    a, noise = steering([-20, 30]), colored_matrix()
    factor = np.linalg.cholesky(noise)
    variance = np.linalg.inv(a.conj().T @ np.linalg.solve(noise, a)).diagonal().real
    ratios, estimates = [], []
    for _ in range(3000):
        z = factor @ ((rng.standard_normal(8) + 1j * rng.standard_normal(8)) / np.sqrt(2))
        result = resolve(
            z,
            ARRAY,
            10e9,
            [-20, 30],
            noise_covariance=noise,
            max_residual_fraction=0.999999,
            min_component_ratio_db=0,
        )
        assert result.component_ratio_db is not None
        ratios.append(10 ** (result.component_ratio_db[0] / 10))
        estimates.append(result.component_noise_power)
    np.testing.assert_allclose(np.mean(estimates, axis=0), variance, rtol=0.05)
    for pfa in (0.1, 0.01):
        threshold = 6 * (pfa ** (-1 / 6) - 1)
        measured = np.mean(np.asarray(ratios) > threshold)
        assert abs(measured - pfa) < 4 * np.sqrt(pfa * (1 - pfa) / len(ratios))


def test_invalid_background_models_do_not_silently_become_white():
    """奇异、非 Hermitian、错误孔径和非法选区需明确失败。"""
    z = steering([-20])[:, 0]
    for matrix in (
        np.zeros((8, 8)),
        np.eye(7),
        np.eye(8) + np.eye(8, k=1),
        np.diag([1e-12] + [1] * 7),
    ):
        with pytest.raises(ValueError, match="噪声参考"):
            resolve(z, ARRAY, 10e9, [-20], noise_covariance=matrix)
    for params in (
        {"range_indices": []},
        {"range_indices": [1], "doppler_half_width": True},
        {"range_indices": [1], "min_training_cells": 0},
    ):
        with pytest.raises(ValueError):
            ComponentBackground(**params)
    with pytest.raises(TypeError, match="background"):
        SpatialCellResolver(background=np.eye(8))
