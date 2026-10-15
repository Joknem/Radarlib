"""双程时延、传播相位和 PD 原始接收窗口的参考实现。"""

from __future__ import annotations

import numpy as np

from .models import PointTarget, Scene
from .results import FMCWReceiveWindow, PDReceiveWindow
from .waveforms import FMCWConfig, FMCWWaveform, LFMPulseTrain, LFMWaveform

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


def simulate_fmcw_receive(
    waveform: FMCWWaveform,
    scene: Scene,
    fc_hz: float,
) -> FMCWReceiveWindow:
    """生成 FMCW 接收复基带和 `tx * conj(rx)` Dechirp IF 数据。"""
    config: FMCWConfig = waveform.config
    n_fast = int(np.ceil(config.chirp_duration_s * config.fs_hz))
    fast_times = np.arange(n_fast, dtype=np.float64) / config.fs_hz
    chirp_starts = np.arange(config.n_chirps, dtype=np.float64) * config.chirp_period_s
    absolute_times = chirp_starts[:, None] + fast_times[None, :]
    tx = waveform.evaluate(absolute_times)
    rx = simulate_scene_echo(waveform, scene, absolute_times, fc_hz)
    dechirped_if = tx * np.conj(rx)
    return FMCWReceiveWindow(fast_times, chirp_starts, absolute_times, rx, dechirped_if)
