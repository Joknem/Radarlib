"""几何反射、共轭中心投影及不满足背景假设时的偏差。"""

import numpy as np
import pytest

from radarforge import centrosymmetric_permutation, forward_backward_covariance


def test_unordered_translated_planar_geometry_uses_actual_pairs():
    """几何配对独立于文件通道顺序，中心阵元允许自配对。"""
    p = np.array([[0, 1, 2], [0, -1, -2], [0, 1, -2], [0, -1, 2], [0, 0, 0]], float) * 0.01
    order = np.array([2, 0, 1, 4, 3])
    positions = p[order] + [100000, 12, -6]
    exchange = centrosymmetric_permutation(positions)
    np.testing.assert_allclose(
        positions + positions[exchange],
        np.broadcast_to(2 * positions.mean(axis=0), positions.shape),
        rtol=0,
        atol=1e-10,
    )
    assert not np.array_equal(exchange, np.arange(5)[::-1])
    assert exchange[3] == 3 and not exchange.flags.writeable
    # 任意远场方向只差共同相位；不能把每个通道相位重新置零。
    direction = np.array([0.7, 0.2, 0.5])
    direction /= np.linalg.norm(direction)
    a = np.exp(1j * 190 * (positions - positions[0]) @ direction)
    ratio = a[exchange].conj() / a
    np.testing.assert_allclose(ratio, np.full(5, ratio[0]), atol=1e-8)


def test_forward_backward_preserves_psd_trace_permutation_and_idempotence():
    """与显式交换矩阵表达式对照，涵盖秩亏、复相关及通道重排。"""
    rng = np.random.default_rng(36)
    x = rng.normal(size=(6, 3)) + 1j * rng.normal(size=(6, 3))
    r = x @ x.conj().T / 3
    exchange = np.arange(6)[::-1]
    j = np.eye(6)[exchange]
    actual = forward_backward_covariance(r, exchange)
    np.testing.assert_allclose(actual, (r + j @ r.conj() @ j.T) / 2, atol=1e-14)
    assert np.linalg.eigvalsh(actual).min() > -1e-12
    assert np.trace(actual) == pytest.approx(np.trace(r))
    np.testing.assert_array_equal(forward_backward_covariance(actual, exchange), actual)
    order = np.array([2, 0, 5, 1, 4, 3])
    inverse = np.argsort(order)
    mapped = inverse[exchange[order]]
    np.testing.assert_allclose(
        forward_backward_covariance(r[np.ix_(order, order)], mapped), actual[np.ix_(order, order)]
    )
    assert not actual.flags.writeable


def test_symmetric_truth_projection_never_increases_frobenius_error():
    """真实矩阵位于该结构子空间时，正交投影的收缩性质逐次成立。"""
    m = 8
    delta = np.arange(m)[:, None] - np.arange(m)[None, :]
    truth = 0.85 ** abs(delta) * np.exp(0.6j * delta)
    root = np.linalg.cholesky(truth)
    exchange = np.arange(m)[::-1]
    rng = np.random.default_rng(2026)
    before, after = [], []
    for _ in range(200):
        x = root @ (rng.normal(size=(m, 12)) + 1j * rng.normal(size=(m, 12))) / np.sqrt(2)
        sample = x @ x.conj().T / 12
        projected = forward_backward_covariance(sample, exchange)
        before.append(np.linalg.norm(sample - truth) ** 2)
        after.append(np.linalg.norm(projected - truth) ** 2)
    assert np.all(np.asarray(after) <= np.asarray(before) + 1e-12)
    assert np.mean(after) < np.mean(before)


def test_asymmetric_background_remains_biased_even_with_exact_covariance():
    """几何中心对称不意味着通道功率对称；无采样误差仍会产生结构偏差。"""
    truth = np.diag([1.0, 2, 4, 8])
    projected = forward_backward_covariance(truth, [3, 2, 1, 0])
    np.testing.assert_array_equal(projected, np.diag([4.5, 3, 3, 4.5]))
    assert np.linalg.norm(projected - truth) > 0


@pytest.mark.parametrize(
    "positions",
    [
        [[0, 0, 0], [0, 1, 0], [0, 3, 0]],
        [[0, 0, 0], [0, 0, 0]],
        [[0, 0, float("nan")], [0, 1, 0]],
        [[0, 0, 0]],
        [[1 + 1j, 0, 0], [0, 1, 0]],
    ],
)
def test_unsupported_geometry_is_rejected(positions):
    with pytest.raises(ValueError):
        centrosymmetric_permutation(positions)


@pytest.mark.parametrize("exchange", [[1, 2, 0], [0, 0, 2], [True, False, True], [0.0, 1, 2]])
def test_invalid_exchange_is_not_a_geometry_mapping(exchange):
    with pytest.raises(ValueError):
        forward_backward_covariance(np.eye(3), exchange)


def test_invalid_covariance_and_large_finite_power():
    for value in (np.diag([1, -1]), np.array([[1, 1j], [1j, 1]]), np.full((2, 2), np.nan)):
        with pytest.raises(ValueError):
            forward_backward_covariance(value, [1, 0])
    np.testing.assert_array_equal(
        forward_backward_covariance(np.eye(2) * 1e308, [1, 0]), np.eye(2) * 1e308
    )
