"""匹配滤波的物理卷积与传输块无关性，覆盖 SIMD 批处理路径变化。"""

import numpy as np
import pytest

from radarforge.processing import matched_filter


@pytest.mark.parametrize("window", [None, "hann"])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "fortran"])
def test_matched_filter_is_independent_of_pulse_batch_and_layout(window, layout):
    """相同脉冲无论批量、单脉冲或不规则分块均逐比特一致，轴及卷积物理正确。"""
    rng = np.random.default_rng(330)
    data = rng.normal(size=(3, 17, 128)) + 1j * rng.normal(size=(3, 17, 128))
    if layout == "strided":
        data = data[:, :, ::2]
    else:
        data = data[:, :, :64].copy(order="F" if layout == "fortran" else "C")
    template = rng.normal(size=16) + 1j * rng.normal(size=16)
    full, delays = matched_filter(data, template, 4e6, 20e-6, window)
    for boundaries in ((0, 1, 3, 8, 17), tuple(range(18))):
        joined = np.concatenate(
            [
                matched_filter(data[:, a:b], template, 4e6, 20e-6, window)[0]
                for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)
            ],
            axis=1,
        )
        np.testing.assert_array_equal(full, joined)
    weights = np.ones(16) if window is None else np.hanning(16)
    direct = np.convolve(data[1, 5], np.conj((template * weights)[::-1]))
    np.testing.assert_allclose(full[1, 5], direct, rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(delays, 20e-6 + (np.arange(79) - 15) / 4e6)


def test_template_impulse_preserves_complex_phase_and_delay():
    """单抽头复模板必须按共轭相乘，不能在稳定性修复中丢失幅相或移动时间轴。"""
    x = np.array([[1 + 2j, -3 + 0.5j, 0, 2 - 4j]])
    y, delay = matched_filter(x, np.array([2j]), 1e6, 5e-6)
    np.testing.assert_allclose(y, -2j * x, atol=1e-14)
    np.testing.assert_array_equal(delay, 5e-6 + np.arange(4) / 1e6)
