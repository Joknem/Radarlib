"""PD/FMCW 的基础数字信号处理。

本模块只消费已经生成的接收数据，不重新实现传播和目标物理。所有函数
优先保持清晰的时间轴和物理单位，性能优化留到基准测试之后。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, get_window

from .propagation import SPEED_OF_LIGHT_MPS
from .results import CFARResult, RDMResult


def _window(kind: str | None, length: int) -> np.ndarray:
    """创建处理窗；None 表示矩形窗。"""
    if kind is None or kind == "rect":
        return np.ones(length, dtype=np.float64)
    if kind not in {"hann", "hamming", "blackman"}:
        raise ValueError("window 只支持 None、rect、hann、hamming、blackman")
    return get_window(kind, length, fftbins=False).astype(np.float64)


def matched_filter(
    rx_baseband: np.ndarray,
    tx_reference: np.ndarray,
    fs_adc_hz: float,
    fast_time_start_s: float = 0.0,
    window: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """对每个 PD 脉冲执行时域匹配滤波。

    返回 `(range_compressed, delay_axis_s)`。使用 full 卷积，因此输出快时间
    长度为 `n_fast + n_reference - 1`，延迟轴已经扣除模板长度造成的偏移。
    """
    data = np.asarray(rx_baseband, dtype=np.complex128)
    template = np.asarray(tx_reference, dtype=np.complex128)
    if data.ndim != 2:
        raise ValueError("rx_baseband 必须是二维数组 (n_pulses, n_fast_samples)")
    if template.ndim != 1 or template.size == 0:
        raise ValueError("tx_reference 必须是非空一维数组")
    if fs_adc_hz <= 0:
        raise ValueError("fs_adc_hz 必须大于 0")
    template = template * _window(window, template.size)
    kernel = np.conj(template[::-1])
    compressed = np.stack([fftconvolve(row, kernel, mode="full") for row in data])
    sample_offsets = np.arange(compressed.shape[1], dtype=np.float64) - (template.size - 1)
    delay_axis = fast_time_start_s + sample_offsets / fs_adc_hz
    return compressed, delay_axis


def pd_range_doppler(
    range_compressed: np.ndarray,
    pri_s: float,
    fc_hz: float,
    range_axis_m: np.ndarray,
    slow_window: str | None = "hann",
) -> RDMResult:
    """沿 PD 慢时间执行 Doppler FFT，并把频率映射为径向速度。

    本项目约定远离为正速度。传播复基带的远离目标多普勒为负频率，
    因此速度轴使用 `v=-fd*lambda/2`。
    """
    data = np.asarray(range_compressed, dtype=np.complex128)
    if data.ndim != 2:
        raise ValueError("range_compressed 必须是二维数组")
    if pri_s <= 0 or fc_hz <= 0:
        raise ValueError("pri_s 和 fc_hz 必须大于 0")
    if range_axis_m.size != data.shape[1]:
        raise ValueError("range_axis_m 长度必须匹配快时间长度")
    weighted = data * _window(slow_window, data.shape[0])[:, None]
    spectrum = np.fft.fftshift(np.fft.fft(weighted, axis=0), axes=0)
    doppler_hz = np.fft.fftshift(np.fft.fftfreq(data.shape[0], d=pri_s))
    wavelength_m = SPEED_OF_LIGHT_MPS / fc_hz
    velocity_axis = -doppler_hz * wavelength_m / 2.0
    return RDMResult(spectrum, np.asarray(range_axis_m), velocity_axis)


def fmcw_range_doppler(
    dechirped_if: np.ndarray,
    fs_adc_hz: float,
    chirp_period_s: float,
    slope_hz_per_s: float,
    fc_hz: float,
    fast_window: str | None = "hann",
    slow_window: str | None = "hann",
) -> RDMResult:
    """对 FMCW IF 执行 Range FFT 和 Doppler FFT。

    当前使用 `tx * conj(rx)`，静止目标的正拍频对应正距离；该 Dechirp
    方向下，慢时间正频率映射为远离速度。
    """
    data = np.asarray(dechirped_if, dtype=np.complex128)
    if data.ndim != 2:
        raise ValueError("dechirped_if 必须是二维数组")
    if fs_adc_hz <= 0 or chirp_period_s <= 0 or slope_hz_per_s <= 0 or fc_hz <= 0:
        raise ValueError("FMCW 采样率、周期、斜率和载频必须大于 0")
    n_fast = data.shape[1]
    fast_weighted = data * _window(fast_window, n_fast)[None, :]
    range_fft = np.fft.fft(fast_weighted, axis=1)
    freq_axis = np.fft.fftfreq(n_fast, d=1.0 / fs_adc_hz)
    positive = (freq_axis >= 0.0) & (freq_axis < fs_adc_hz / 2.0)
    range_fft = range_fft[:, positive]
    beat_hz = freq_axis[positive]
    range_axis = beat_hz * SPEED_OF_LIGHT_MPS / (2.0 * slope_hz_per_s)

    slow_weighted = range_fft * _window(slow_window, data.shape[0])[:, None]
    spectrum = np.fft.fftshift(np.fft.fft(slow_weighted, axis=0), axes=0)
    doppler_hz = np.fft.fftshift(np.fft.fftfreq(data.shape[0], d=chirp_period_s))
    wavelength_m = SPEED_OF_LIGHT_MPS / fc_hz
    velocity_axis = doppler_hz * wavelength_m / 2.0
    return RDMResult(spectrum, range_axis, velocity_axis)


def ca_cfar_2d(
    rdm_data: np.ndarray,
    training_cells: tuple[int, int] = (4, 4),
    guard_cells: tuple[int, int] = (1, 1),
    threshold_scale: float = 5.0,
) -> CFARResult:
    """执行基础二维 Cell-Averaging CFAR。

    `threshold_scale` 是噪声训练单元平均功率的倍数。边缘无法形成完整
    训练窗的位置保持为未检测，后续版本再增加边缘策略和有序统计 CFAR。
    """
    data = np.asarray(rdm_data, dtype=np.complex128)
    if data.ndim != 2:
        raise ValueError("rdm_data 必须是二维数组")
    train_v, train_r = training_cells
    guard_v, guard_r = guard_cells
    if min(train_v, train_r) <= 0 or min(guard_v, guard_r) < 0:
        raise ValueError("训练单元必须为正，保护单元不能为负")
    if threshold_scale <= 0:
        raise ValueError("threshold_scale 必须大于 0")
    power = np.abs(data) ** 2
    threshold = np.full_like(power, np.inf, dtype=np.float64)
    detections = np.zeros(power.shape, dtype=bool)
    half_v = train_v + guard_v
    half_r = train_r + guard_r
    for row in range(half_v, power.shape[0] - half_v):
        for col in range(half_r, power.shape[1] - half_r):
            outer = power[row - half_v : row + half_v + 1, col - half_r : col + half_r + 1]
            training = outer.copy()
            v0 = train_v
            r0 = train_r
            training[v0 - guard_v : v0 + guard_v + 1, r0 - guard_r : r0 + guard_r + 1] = np.nan
            noise_power = float(np.nanmean(training))
            threshold[row, col] = threshold_scale * noise_power
            detections[row, col] = power[row, col] > threshold[row, col]
    return CFARResult(detections, threshold)
