"""联合统计的独立稠密矩阵、共轭方向、绝对创新索引与工作区验证。"""

import numpy as np
import pytest
from scipy.signal import convolve

from radarforge.joint_covariance import JointNoiseCovariance


def experiment(conjugate):
    """前向卷积/混合与反向统计使用不同的实现，覆盖三个轴及复权重。"""
    shape = (2, 3, 4)
    variance = np.linspace(0.5, 1.5, 24).reshape(shape)
    mixing = np.array([[1, 0.2j], [0.3 - 0.2j, 0.7]])
    slow = np.array([0.8, 0.3j])
    fast = np.array([0.2j, 0.6, 0.1])
    phase = np.exp(0.37j * np.arange(3))
    model = (
        JointNoiseCovariance.white(variance, shape)
        .matrix_transform(mixing)
        .fir(slow, axis=1)
        .select(1, 4, axis=1)
        .fir(fast)
        .select(1, 6, 2)
        .scale(phase, conjugate=conjugate)
        .fft()
        .scale(np.array([0.4, 1, 0.7])[None, :, None])
        .fft(axis=1, shift=True)
    )

    def forward(x):
        y = np.einsum("ij,jpn->ipn", mixing, x)
        y = convolve(y, slow[None, :, None], mode="full")[:, 1:4]
        y = convolve(y, fast[None, None, :], mode="full")[..., 1:6:2]
        y = phase * (y.conj() if conjugate else y)
        y = np.fft.fft(y, axis=-1) * np.array([0.4, 1, 0.7])[None, :, None]
        return np.fft.fftshift(np.fft.fft(y, axis=1), axes=1)

    basis = np.eye(24).reshape(24, *shape)
    matrix = np.stack([forward(b).ravel() for b in basis], axis=1)
    dense = (matrix * variance.ravel()) @ matrix.conj().T
    return model, dense, forward, variance


@pytest.mark.parametrize("conjugate", [False, True])
def test_three_axis_covariance_matches_dense_oracle(conjugate):
    """联合模型逐项核对跨通道、跨脉冲与跨距离的非对角复数项。"""
    model, dense, _, _ = experiment(conjugate)
    indices = np.array(list(np.ndindex(model.shape)))
    actual = model.covariance_at(indices)
    np.testing.assert_allclose(actual, dense, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(model.variance(), dense.diagonal().real.reshape(model.shape))
    assert np.max(abs(actual - np.diag(actual.diagonal()))) > 0.1


def test_beam_projection_and_monte_carlo_use_correct_conjugation():
    """波束 wᴴy 的权重明确取共轭；独立随机实现验证复协方差方向。"""
    model, dense, forward, variance = experiment(True)
    rng = np.random.default_rng(810)
    weights = rng.normal(size=(3, *model.shape)) + 1j * rng.normal(size=(3, *model.shape))
    matrix = weights.reshape(3, -1)
    expected = matrix @ dense @ matrix.conj().T
    np.testing.assert_allclose(model.project(weights), expected, atol=3e-13)
    samples = []
    for _ in range(8192):
        noise = np.sqrt(variance / 2) * (
            rng.normal(size=variance.shape) + 1j * rng.normal(size=variance.shape)
        )
        samples.append(matrix @ forward(noise).ravel())
    observations = np.asarray(samples).T
    measured = observations @ observations.conj().T / observations.shape[1]
    scale = np.sqrt(np.outer(expected.diagonal().real, expected.diagonal().real))
    assert np.max(abs(measured - expected) / scale) < 0.04


def test_continuous_join_retains_shared_innovations_and_compacts_history():
    """两个块重叠的创新不能当成独立；短历史不应引用越来越长的父树。"""
    left = JointNoiseCovariance.white(2, (2, 5), origin=0, stream="physical-clock")
    right = JointNoiseCovariance.white(2, (2, 4), origin=3, stream="physical-clock")
    joined = left.concatenate_time(right).fir([0.25j, 0.5, 0.25]).select(0, 9)
    embedding = np.zeros((18, 14))
    for channel in range(2):
        for i, instant in enumerate([0, 1, 2, 3, 4, 3, 4, 5, 6]):
            embedding[channel * 9 + i, channel * 7 + instant] = 1
    matrix = np.stack(
        [
            convolve(b.reshape(2, 9), np.array([0.25j, 0.5, 0.25])[None], "full")[:, :9].ravel()
            for b in embedding.T
        ],
        axis=1,
    )
    dense = 2 * matrix @ matrix.conj().T
    indices = np.array(list(np.ndindex(joined.shape)))
    np.testing.assert_allclose(joined.covariance_at(indices), dense, atol=1e-15)
    compact = joined.select(7, 9).compact()
    np.testing.assert_allclose(compact.variance(), joined.variance()[:, 7:9])
    assert compact.parent is None and compact.other is None
    assert compact.innovation_span()[2] - compact.innovation_span()[1] <= 4
    for start in range(7, 107, 5):
        next_block = JointNoiseCovariance.white(2, (2, 5), origin=start, stream="physical-clock")
        compact = compact.concatenate_time(next_block).select(5, 7).compact()
    assert compact.values.shape == (2, 2, 2, 2)


def test_query_budget_limits_output_and_working_space():
    """查询有限单元可复用大输入模型；过大的全图请求在创建查询数组前拒绝。"""
    model = JointNoiseCovariance.white(1, (2, 8, 16))
    assert model.project(np.ones(model.shape))[0, 0] == 256
    with pytest.raises(ValueError, match="工作区"):
        model.covariance_at([[0, 0, 0]], memory_budget_bytes=32)
    with pytest.raises(ValueError, match="max_outputs"):
        model.variance(max_outputs=10)
    with pytest.raises(ValueError, match="创新流"):
        model.reshape((2, 128)).concatenate_time(
            JointNoiseCovariance.white(1, (2, 128), stream="different")
        )


def test_time_convolution_uses_joint_not_only_pulse_marginals():
    """整 PRI 卷积后同一距离单元的跨脉冲项进入 Doppler，不能只传播对角线。"""
    model = JointNoiseCovariance.white(1, (1, 4, 4))
    model = model.reshape((1, 16)).fir(np.ones(6) / np.sqrt(6)).select(0, 16)
    model = model.reshape((1, 4, 4)).select(0, 1).fft(axis=1, shift=True)
    predicted = model.variance()[0, :, 0]
    assert predicted.max() - predicted.min() > 1
    h = np.ones(6) / np.sqrt(6)
    factor = np.stack([np.convolve(b, h)[:16] for b in np.eye(16)], axis=1)[::4]
    fourier = np.fft.fftshift(np.fft.fft(np.eye(4), axis=0), axes=0)
    expected = fourier @ factor
    np.testing.assert_allclose(predicted, np.sum(abs(expected) ** 2, axis=1), atol=2e-15)
