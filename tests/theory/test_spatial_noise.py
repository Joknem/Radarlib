"""相关背景下的独立矩阵推导：广义子空间、物理阵列基底和训练不确定性。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    CovarianceResult,
    UniformLinearArray,
    angle_from_covariance,
    estimate_source_count,
    with_noise_covariance,
)
from radarforge.spatial_noise import spatial_eigensystem


def analytic(convention="receive"):
    """独立解析构造，非白复背景含不同通道增益与相位。"""
    m = 8
    sign = 1 if convention == "receive" else -1
    a = np.exp(sign * 1j * np.pi * np.arange(m)[:, None] * np.sin(np.deg2rad([-20, 30])))
    b = (1 + np.arange(m) / 7) * np.exp(sign * 0.6j * np.arange(m))
    noise = 0.3 * np.eye(m) + 2 * np.outer(b, b.conj())
    signal = a @ np.diag([5, 3]) @ a.conj().T
    return a, noise, signal


@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_generalized_eigensystem_and_whitened_steering(convention):
    a, noise, signal = analytic(convention)
    covariance = with_noise_covariance(
        CovarianceResult(signal + noise + 4 * np.eye(8), 128, 8, 4), noise
    )
    values, vectors = spatial_eigensystem(covariance)
    np.testing.assert_allclose((signal + noise) @ vectors, noise @ vectors * values, atol=1e-12)
    np.testing.assert_allclose(vectors.conj().T @ noise @ vectors, np.eye(8), atol=1e-13)
    lower = np.linalg.cholesky(noise)
    left = np.linalg.solve(lower, signal + noise)
    whitened = np.linalg.solve(lower, left.conj().T).conj().T
    np.testing.assert_allclose(values, np.linalg.eigvalsh(whitened), atol=1e-12)
    # 广义噪声向量与真实导向正交，恢复后的信号基才具有物理 ULA 平移关系。
    np.testing.assert_allclose(vectors[:, :6].conj().T @ a, 0, atol=1e-13)
    recovered = noise @ vectors[:, -2:]
    projection = a @ np.linalg.lstsq(a, recovered, rcond=None)[0]
    np.testing.assert_allclose(recovered, projection, atol=1e-12)
    estimate = estimate_source_count(covariance)
    assert estimate.n_sources == 2 and estimate.eigenvalue_unit == "noise_reference_ratio"
    assert "finite_noise_reference_requires_validation" in estimate.warnings


@pytest.mark.parametrize("algorithm", ["music", "root_music", "esprit"])
@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_colored_background_angles_with_original_physical_array(algorithm, convention):
    _, noise, signal = analytic(convention)
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    angles = np.linspace(-75, 75, 601)
    for factor in (1e-100, 1, 1e100):
        cov = with_noise_covariance(
            CovarianceResult((signal + noise) * factor, 128, 8, 0), noise * factor
        )
        result = angle_from_covariance(
            cov, array, 10e9, angles, algorithm=algorithm, n_sources=2, phase_convention=convention
        )
        np.testing.assert_allclose(result.estimated_angles_deg, [-20, 30], atol=1e-5)


def test_noise_reference_failure_and_same_power_products():
    _, noise, signal = analytic()
    cov = CovarianceResult(signal + noise, 128, 8, 0)
    corrected = with_noise_covariance(cov, noise)
    assert not corrected.noise_matrix.flags.writeable
    with pytest.raises(ValueError, match="重复"):
        with_noise_covariance(corrected, noise)
    for bad in (np.eye(7), np.zeros((8, 8)), np.diag([0] + [1] * 7), np.diag([1e-10] + [1] * 7)):
        with pytest.raises(ValueError):
            with_noise_covariance(cov, bad)
    with pytest.raises(ValueError, match="Hermitian"):
        with_noise_covariance(cov, noise + 1j * np.eye(8))
    for method in ("bartlett", "mvdr"):
        args = (UniformLinearArray(8, 299792458 / 10e9 / 2), 10e9, np.arange(-60, 61))
        plain = angle_from_covariance(cov, *args, algorithm=method, n_sources=2)
        referenced = angle_from_covariance(corrected, *args, algorithm=method, n_sources=2)
        np.testing.assert_array_equal(plain.power, referenced.power)
    pure = with_noise_covariance(replace(cov, matrix=noise), noise)
    assert estimate_source_count(pure).n_sources == 0


def test_finite_training_reference_independent_validation():
    """训练与验证独立，噪声验证数据不能拿来估自己的背景后声称完美白化。"""
    _, noise, _ = analytic()
    lower = np.linalg.cholesky(noise)
    corrected = []
    for seed in range(128):
        rng = np.random.default_rng(seed)
        x = lower @ (rng.normal(size=(8, 256)) + 1j * rng.normal(size=(8, 256))) / np.sqrt(2)
        train = lower @ (rng.normal(size=(8, 2048)) + 1j * rng.normal(size=(8, 2048))) / np.sqrt(2)
        reference = train @ train.conj().T / 2048
        cov = CovarianceResult(x @ x.conj().T / 256, 256, 8, 0)
        assert estimate_source_count(cov).n_sources != 0
        corrected.append(estimate_source_count(with_noise_covariance(cov, reference)).n_sources)
    assert sum(k == 0 for k in corrected) >= 120
