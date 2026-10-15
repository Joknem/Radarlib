"""双程时延、传播相位和 PD 原始接收窗口的参考实现。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import PointTarget, Scene
from .reference import LFMPulseTrain, LFMWaveform

SPEED_OF_LIGHT_MPS = 299_792_458.0


def two_way_delay_seconds(range_m: float | np.ndarray) -> float | np.ndarray:
    """将单站雷达距离转换为双程传播时延 `τ=2R/c`。"""
    ranges = np.asarray(range_m, dtype=np.float64)
    delays = 2.0 * ranges / SPEED_OF_LIGHT_MPS
    if ranges.ndim == 0:
        return float(delays.item())
    return delays


def simulate_point_target_echo(
    waveform: LFMWaveform | LFMPulseTrain,
    target: PointTarget,
    times_s: float | np.ndarray,
    fc_hz: float,
) -> complex | np.ndarray:
    """计算一个点目标的复基带回波。

    采用时变距离模型：

    `y(t) = a * u(t - τ(t)) * exp(-j 2π fc τ(t))`

    其中 `a` 是归一化复散射系数。当前阶段不加入 RCS、`1/R²` 幅度衰减、
    噪声和天线方向图，避免把多个物理因素混在同一个黑盒里。
    """
    if fc_hz < 0:
        raise ValueError("fc_hz 不能为负数")
    times = np.asarray(times_s, dtype=np.float64)
    ranges = target.range_at(times)
    delays = two_way_delay_seconds(ranges)
    transmitted = waveform.evaluate(times - delays)
    carrier_phase = np.exp(-1j * 2.0 * np.pi * fc_hz * delays)
    values = target.complex_scattering * transmitted * carrier_phase
    if times.ndim == 0:
        return complex(values.item())
    return values


def simulate_scene_echo(
    waveform: LFMWaveform | LFMPulseTrain,
    scene: Scene,
    times_s: float | np.ndarray,
    fc_hz: float,
) -> complex | np.ndarray:
    """计算场景中所有点目标的相干复数叠加回波。"""
    times = np.asarray(times_s, dtype=np.float64)
    total = np.zeros_like(times, dtype=np.complex128)
    for target in scene.targets:
        total += simulate_point_target_echo(waveform, target, times, fc_hz)
    if times.ndim == 0:
        return complex(total.item())
    return total


@dataclass(frozen=True, slots=True)
class PDReceiveWindow:
    """PD 原始接收窗口及其时间元数据。

    `rx_baseband` 的 shape 为 `(n_pulses, n_fast_samples)`，此时仍是
    匹配滤波之前的时域复基带数据。
    """

    fast_times_s: np.ndarray
    sweep_start_times_s: np.ndarray
    absolute_times_s: np.ndarray
    rx_baseband: np.ndarray


def simulate_pd_receive(
    waveform: LFMPulseTrain,
    scene: Scene,
    fc_hz: float,
    n_fast_samples: int,
    fs_adc_hz: float,
    fast_time_start_s: float = 0.0,
) -> PDReceiveWindow:
    """生成 PD 的原始复基带接收窗口，不执行脉冲压缩。

    每个脉冲的快时间窗口从 `fast_time_start_s` 开始，慢时间由脉冲串
    的 PRI 决定。返回的数据最后一维是连续快时间，便于后续匹配滤波。
    """
    if n_fast_samples <= 0:
        raise ValueError("n_fast_samples 必须大于 0")
    if fs_adc_hz <= 0:
        raise ValueError("fs_adc_hz 必须大于 0")
    fast_times = fast_time_start_s + np.arange(n_fast_samples, dtype=np.float64) / fs_adc_hz
    sweep_starts = np.arange(waveform.config.n_pulses, dtype=np.float64) * waveform.config.pri_s
    absolute_times = sweep_starts[:, None] + fast_times[None, :]
    rx_baseband = simulate_scene_echo(waveform, scene, absolute_times, fc_hz)
    return PDReceiveWindow(fast_times, sweep_starts, absolute_times, rx_baseband)
