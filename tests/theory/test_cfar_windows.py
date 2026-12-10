"""CFAR 分离矩形求和与独立直接窗口、强保护值及有效区的对照。"""

import numpy as np
import pytest
from scipy.signal import convolve2d

from radarforge._cfar_windows import complete_window, training_sum
from radarforge.advanced import cfar_power_2d
from radarforge.processing import ca_cfar_2d


def direct(power, half, guard):
    """直接二维掩码卷积作为旧路径基准；不使用待测的四矩形分解。"""
    hv, hr = half
    gv, gr = guard
    kernel = np.ones((2 * hv + 1, 2 * hr + 1))
    kernel[hv - gv : hv + gv + 1, hr - gr : hr + gr + 1] = 0
    return convolve2d(power, kernel, mode="same"), kernel


@pytest.mark.parametrize(
    "half,guard",
    [((5, 5), (1, 1)), ((2, 7), (0, 3)), ((8, 3), (4, 0)), ((0, 5), (0, 2)), ((1, 1), (0, 0))],
)
@pytest.mark.parametrize("shape", [(1, 1), (3, 17), (29, 41)])
def test_training_and_complete_match_direct_at_edges_and_holes(half, guard, shape):
    """含窗口大于图像、奇偶训练宽度、距离向训练及任意有效性缺口。"""
    rng = np.random.default_rng(814)
    power = np.exp(rng.uniform(-30, 30, shape))
    expected, kernel = direct(power, half, guard)
    actual = training_sum(power, half, guard)
    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=0)
    validity = rng.random(shape) > 0.01
    expected_valid = (
        convolve2d(validity.astype(float), np.ones(kernel.shape), mode="same") == kernel.size
    )
    np.testing.assert_array_equal(complete_window(validity, half), expected_valid)
    np.testing.assert_array_equal(
        training_sum(np.ones(shape), half, guard), direct(np.ones(shape), half, guard)[0]
    )


@pytest.mark.parametrize("axis", ["both", "range"])
def test_strong_guard_and_remote_impulse_cannot_cancel_weak_background(axis):
    """保护区 1e300 强值和窗口之外的强值均不能抹掉单位训练功率。"""
    power = np.ones((35, 57))
    power[16:19, 27:30] = 1e300
    power[0, 0] = 1e300
    original = power.copy()
    result = cfar_power_2d(power, threshold_scale=4, training_axis=axis)
    assert result.background_power[17, 28] == 1
    assert result.threshold_power[17, 28] == 4
    assert result.detections[17, 28]
    np.testing.assert_array_equal(power, original)


def test_old_iq_api_and_power_api_use_the_same_window_semantics():
    """实际 IQ 模方、有效缺口和严格大于门限的行为保持一致。"""
    rng = np.random.default_rng(91)
    values = rng.normal(size=(41, 63)) + 1j * rng.normal(size=(41, 63))
    validity = np.ones(values.shape, bool)
    validity[4, 19] = False
    values[4, 19] = np.nan
    legacy = ca_cfar_2d(values, (3, 6), (2, 1), 4, validity=validity)
    modern = cfar_power_2d(
        abs(values) ** 2,
        training_cells=(3, 6),
        guard_cells=(2, 1),
        threshold_scale=4,
        validity=validity,
    )
    np.testing.assert_array_equal(legacy.threshold_power, modern.threshold_power)
    np.testing.assert_array_equal(legacy.detections, modern.detections)
    flat = cfar_power_2d(np.ones((21, 21)), threshold_scale=1)
    assert not flat.detections.any()


def test_os_background_and_validity_are_unchanged_by_complete_window():
    """OS 仍按训练秩选值；只替换完整窗口判定。"""
    power = np.arange(19 * 23, dtype=float).reshape(19, 23) + 1
    valid = np.ones(power.shape, bool)
    valid[5, 6] = False
    result = cfar_power_2d(
        power,
        training_cells=(2, 3),
        guard_cells=(1, 0),
        method="os",
        rank=9,
        threshold_scale=2,
        validity=valid,
    )
    _, kernel = direct(power, (3, 3), (1, 0))
    complete = convolve2d(valid.astype(float), np.ones(kernel.shape), mode="same") == kernel.size
    np.testing.assert_array_equal(np.isfinite(result.threshold_power), complete)
    for row, column in np.argwhere(complete):
        window = power[row - 3 : row + 4, column - 3 : column + 4]
        assert result.background_power[row, column] == np.sort(window[kernel.astype(bool)])[8]
