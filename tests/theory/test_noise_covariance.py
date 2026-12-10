"""以独立稠密线性代数验证惰性协方差传播，包括复数相位和有限窗口边缘。"""

import numpy as np
import pytest
from scipy.linalg import convolution_matrix

from radarforge.noise_covariance import FastTimeCovariance


@pytest.mark.parametrize("decimation", [1, 2, 3])
def test_complex_fir_select_fft_against_dense_covariance(decimation):
    """独立 A C Aᴴ 对照每个非对角元素，不只验证均值功率。"""
    n = 13
    variance = np.linspace(0.2, 2, n)
    w = np.exp(0.31j * np.arange(n)) * (1 + np.arange(n) / 20)
    h = np.array([0.2 + 0.1j, 0.7, -0.3j, 0.1])
    model = FastTimeCovariance.white(variance, n).scale(w, conjugate=True).fir(h)
    a = convolution_matrix(h, n, mode="full") @ np.diag(w)
    dense = a @ np.diag(variance) @ a.conj().T
    np.testing.assert_allclose(model.matrix(), dense, atol=2e-15)
    selected = model.select(2, n, decimation)
    dense = dense[2:n:decimation, 2:n:decimation]
    np.testing.assert_allclose(selected.matrix(), dense, atol=2e-15)
    # 彩色输入再共轭与调制，相关相位方向必须反转。
    v = np.exp(0.7j * np.arange(selected.samples))
    selected = selected.scale(v, conjugate=True)
    dense = v[:, None] * dense.conj() * v[None, :].conj()
    fourier = np.fft.fft(np.eye(selected.samples), axis=0)
    spectrum = selected.fft()
    expected = fourier @ dense @ fourier.conj().T
    np.testing.assert_allclose(spectrum.matrix(), expected, atol=2e-13)
    np.testing.assert_allclose(spectrum.variance(), expected.diagonal().real, atol=2e-13)


def test_masked_matched_filter_retains_cross_terms():
    """接收 FIR 后的脉压方差包含交叉项；只传播方差会产生可观偏差。"""
    n = 24
    h = np.array([0.25, 0.5, 0.25])
    template = np.exp(1j * np.arange(6) ** 2 / 7)
    kernel = template[::-1].conj()
    mask = np.ones(n)
    mask[:2] = 0
    receiver = convolution_matrix(h, n, mode="full")[:n]
    matched = convolution_matrix(kernel, n, mode="full") @ np.diag(mask)
    a = matched @ receiver
    expected = np.real(np.diag(a @ a.conj().T))
    model = FastTimeCovariance.white(1, n).fir(h).select(0, n).scale(mask).fir(kernel)
    np.testing.assert_allclose(model.variance(), expected, atol=5e-15)
    incorrect = np.abs(matched) ** 2 @ np.sum(abs(receiver) ** 2, axis=1)
    assert np.max(abs(expected - incorrect)) > 0.5


def test_broadcast_traces_and_large_matrix_guard():
    """前缀维可广播至通道/脉冲，不为每条重复统计分配完整矩阵。"""
    model = FastTimeCovariance.white(np.ones((2, 1, 1)), 4000).fir([0.25, 0.5, 0.25])
    assert model.shape == (2, 1, 4002)
    assert model.bandwidth == 2
    assert model.variance()[0, 0, 10] == pytest.approx(0.375)
    with pytest.raises(ValueError, match="max_samples"):
        model.matrix()


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_colored_receiver_range_variance_matches_independent_noise_trials(mode):
    """4096 个独立脉冲视为重复试验，接收 FIR 后真实噪声功率吻合解析方差。"""
    from radarforge import (
        FMCWRadar,
        FrontendPipeline,
        PulsedLFMRadar,
        ReceiverChain,
        ReceiverStage,
        Scene,
        SNRNoise,
    )

    radar = (
        PulsedLFMRadar(10e9, 1e6, 2e-6, 32e-6, 4096, 4e6, 64)
        if mode == "pd"
        else FMCWRadar(10e9, 2e6, 16e-6, 32e-6, 4096, 4e6)
    )
    result = radar.acquire(
        Scene([]),
        frontend=FrontendPipeline().with_step(
            "receiver", ReceiverStage(ReceiverChain(taps=(0.25, 0.5, 0.25)))
        ),
        noise=SNRNoise(snr_db=0, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=314,
    )
    part = result.components["range_compressed" if mode == "pd" else "range_fft"]
    predicted = np.broadcast_to(part.expected_noise_power, part.noise.shape).mean(axis=0)
    measured = np.mean(abs(part.noise) ** 2, axis=0)
    valid = result.range_profiles.validity[0].all(axis=0) & (predicted > 1e-10)
    np.testing.assert_allclose(measured[valid], predicted[valid], rtol=0.09)
    if mode == "fmcw":
        assert predicted[valid].max() / predicted[valid].min() > 100


def test_correlated_pulse_declaration_prevents_white_doppler_snr():
    """仅有快时间模型时，脉冲相关噪声不能套用独立噪声的 Doppler 增益。"""
    from dataclasses import replace

    from radarforge import FrontendPipeline, NoiseStage, PulsedLFMRadar, Scene

    def unknown_slow_correlation(block, context):
        observation = NoiseStage().process(block, None, context)
        part = observation.components
        model = FastTimeCovariance.white(
            part.expected_noise_power, block.data.shape[-1], independent_pulses=False
        )
        return replace(observation, components=replace(part, noise_covariance=model))

    radar = PulsedLFMRadar(10e9, 1e6, 2e-6, 32e-6, 16, 4e6, 64)
    result = radar.simulate(
        Scene([]), frontend=FrontendPipeline().with_step("noise", unknown_slow_correlation)
    )
    assert "rdm" not in result.snr_reports
    assert "脉冲间独立性" in result.metadata["unavailable_snr"]["rdm"]
