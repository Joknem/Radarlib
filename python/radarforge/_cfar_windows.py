"""CFAR 矩形窗口的内部计算核；保护区不参与训练求和。"""

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.signal import convolve2d


def complete_window(validity, half_widths):
    """整幅外窗均有效才允许检测；图外视为无效，不循环跨越边界。"""
    shape = tuple(2 * int(value) + 1 for value in half_widths)
    return minimum_filter(validity, size=shape, mode="constant", cval=False)


def _add_shifted(output, full, offset, axis):
    """把 full[p+offset] 加到输出；全卷积之外为零，保留边缘部分训练和。"""
    begin_out, begin_in = max(0, -offset), max(0, offset)
    length = min(output.shape[axis] - begin_out, full.shape[axis] - begin_in)
    if length <= 0:
        return
    destination, source = [slice(None)] * 2, [slice(None)] * 2
    destination[axis] = slice(begin_out, begin_out + length)
    source[axis] = slice(begin_in, begin_in + length)
    output[tuple(destination)] += full[tuple(source)]


def training_sum(power, half_widths, guard_widths):
    """求外矩形去掉中心保护矩形后的功率和。

    上下条带跨完整距离窗，左右条带只跨保护区的慢时间高度。四个矩形
    互不重叠，仅用非负加法和一维直接卷积；不作外窗减内窗或累计和相减，
    避免保护区强目标和远处强值污染弱训练背景。求和次序与二维卷积不同，
    允许 float64 舍入差异。部分窗的背景值仍保留，检测有效性由调用者另定。
    """
    hv, hr = (int(x) for x in half_widths)
    gv, gr = (int(x) for x in guard_widths)
    result = np.zeros_like(power, dtype=np.float64)
    if hv > gv:
        rows = convolve2d(power, np.ones((1, 2 * hr + 1)), mode="same")
        strips = convolve2d(rows, np.ones((hv - gv, 1)), mode="full")
        _add_shifted(result, strips, -gv - 1, 0)
        _add_shifted(result, strips, hv, 0)
        del rows, strips
    if hr > gr:
        columns = power if gv == 0 else convolve2d(power, np.ones((2 * gv + 1, 1)), mode="same")
        strips = convolve2d(columns, np.ones((1, hr - gr)), mode="full")
        _add_shifted(result, strips, -gr - 1, 1)
        _add_shifted(result, strips, hr, 1)
    return result
