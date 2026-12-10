"""源数准则的独立公式、统计实验和失效条件；不使用待测导向函数生成样本。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    CovarianceResult,
    SourceCountEstimate,
    estimate_covariance,
    estimate_source_count,
)


@pytest.mark.parametrize("method", ["mdl", "aic"])
def test_independent_formula_loading_units_and_basis(method):
    values = np.array([19, 8, 1.2, 1.1, 1, 0.9])
    n, m = 128, len(values)
    covariance = CovarianceResult(np.diag(values).astype(complex), n, m, 0)
    got = estimate_source_count(covariance, method=method, assume_iid_white=True)
    expected = []
    for k in range(m):
        geometric = np.prod(values[k:]) ** (1 / (m - k))
        arithmetic = sum(values[k:]) / (m - k)
        likelihood = -n * (m - k) * np.log(geometric / arithmetic)
        expected.append(
            likelihood + k * (2 * m - k) * np.log(n) / 2
            if method == "mdl"
            else 2 * likelihood + 2 * k * (2 * m - k)
        )
    np.testing.assert_allclose(got.scores, expected, atol=1e-10)
    assert got.n_sources == 2 and got.warnings == ()
    q = np.linalg.qr(np.random.default_rng(3).normal(size=(m, m)))[0]
    for scale in (1e-150, 1, 1e150):
        shifted = CovarianceResult(
            scale * (q @ np.diag(values) @ q.T + 3 * np.eye(m)), n, m, 3 * scale
        )
        result = estimate_source_count(shifted, method=method)
        assert result.n_sources == got.n_sources
        np.testing.assert_allclose(result.scores, got.scores, atol=1e-9)


def test_zero_insufficient_singular_and_capped_estimates():
    for matrix, n, status in [
        (np.zeros((4, 4)), 64, "no_energy"),
        (np.eye(4), 3, "insufficient_snapshots"),
        (np.diag([9, 4, 0, 0]), 64, "singular_covariance"),
    ]:
        result = estimate_source_count(CovarianceResult(matrix, n, 4, 0))
        assert result.n_sources is None and result.status == status and result.scores == ()
    white = CovarianceResult(np.eye(4), 64, 4, 0)
    assert estimate_source_count(white).n_sources == 0
    capped = estimate_source_count(
        CovarianceResult(np.diag([50, 20, 1, 1]), 256, 4, 0), max_sources=1
    )
    assert capped.n_sources == 1 and capped.status == "upper_bound_selected"
    for opts in [
        {"max_sources": 4},
        {"max_sources": True},
        {"sample_count": 65},
        {"sample_count": 0},
        {"method": "guess"},
    ]:
        with pytest.raises(ValueError):
            estimate_source_count(white, **opts)
    with pytest.raises(ValueError):
        SourceCountEstimate(2, "estimated", "custom", (4, 3, 2, 1), (0, 1), (1, 2), 64, 64)


def samples(seed, count, *, coherent=False):
    rng = np.random.default_rng(seed)
    m, n = 8, 256
    a = np.exp(1j * np.pi * np.arange(m)[:, None] * np.sin(np.deg2rad([-20, 30])))
    s = (rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))) / np.sqrt(2)
    if coherent:
        s[1] = s[0]
    noise = (rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))) / np.sqrt(2)
    return a[:, :count] @ s[:count] + noise


@pytest.mark.parametrize("count", [0, 1, 2])
def test_independent_complex_gaussian_trials(count):
    """固定维度的独立白背景模型：将漏估与多估一起纳入 128 次分母。"""
    results = [
        estimate_source_count(
            estimate_covariance(samples(seed, count)), assume_iid_white=True
        ).n_sources
        for seed in range(128)
    ]
    assert sum(k == count for k in results) >= 122


def test_coherent_rank_smoothing_and_effective_samples_are_disclosed():
    x = samples(4, 2, coherent=True)
    assert estimate_source_count(estimate_covariance(x)).n_sources == 1
    cov = estimate_covariance(x, smoothing_elements=6, forward_backward=True)
    result = estimate_source_count(cov, assume_iid_white=True, sample_count=100)
    assert result.n_sources == 2 and result.n_samples == 256 and result.sample_count_used == 100
    assert "spatial_smoothing_is_not_independent_data" in result.warnings
    assert "forward_backward_is_not_independent_data" in result.warnings
    assert "effective_sample_count_is_user_supplied" in result.warnings
    cell = replace(cov, metadata={"snapshots": {"scope": "rdm_neighborhood"}})
    assert "doppler_columns_are_not_iid_snapshots" in estimate_source_count(cell).warnings


def test_colored_noise_is_not_identifiable_as_signal_without_noise_model():
    """强相关纯噪声与信号加白噪声可具有相同二阶矩；不能声称自动区分。"""
    covariance = np.eye(8) + 4 * np.ones((8, 8))
    result = estimate_source_count(CovarianceResult(covariance, 256, 8, 0))
    assert result.n_sources == 1
    assert "iid_white_model_not_asserted" in result.warnings
    native = replace(
        result,
        n_sources=np.int64(1),
        n_samples=np.int64(256),
        orders=tuple(np.int64(k) for k in result.orders),
    )
    import json

    assert json.loads(json.dumps(native.describe()))["n_sources"] == 1
