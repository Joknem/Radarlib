"""RadarForge 的 Python 高精度参考模型。

本模块只实现最小的连续时间 LFM 复基带波形评价器。它刻意不依赖离散采样
插值，因此可以在任意时间点直接计算理论值，作为后续 Rust 和 GPU 后端的
数值真值。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class LFMConfig:
    """理想线性调频复基带波形参数。

    参数
    ----
    bandwidth_hz:
        扫频带宽，单位 Hz。允许为正值或负值，负值表示下扫。
    duration_s:
        有效脉冲持续时间，单位 s，必须为正。
    fs_hz:
        推荐离散采样率，单位 Hz。评价连续时间函数时不强制使用它，
        但采样接口会依据它生成时间轴。
    start_frequency_hz:
        基带起始瞬时频率，单位 Hz。
    amplitude:
        有效区间内的复包络幅度，必须为非负实数。
    phase_rad:
        t=0 时的初始相位，单位 rad。
    """

    bandwidth_hz: float
    duration_s: float
    fs_hz: float
    start_frequency_hz: float = 0.0
    amplitude: float = 1.0
    phase_rad: float = 0.0

    def __post_init__(self) -> None:
        """验证参数，尽早阻止产生物理含义不清的时间轴。"""
        if self.duration_s <= 0:
            raise ValueError("duration_s 必须大于 0")
        if self.fs_hz <= 0:
            raise ValueError("fs_hz 必须大于 0")
        if self.amplitude < 0:
            raise ValueError("amplitude 不能为负数")


class LFMWaveform:
    """可在任意时间点评价的理想 LFM 复基带波形。

    对有效时间区间 `0 <= t < duration_s`，波形定义为：

    `u(t) = amplitude * exp(j * (2π f0 t + π S t² + phase_rad))`

    其中 `S = bandwidth_hz / duration_s`。有效区间外波形为零；这表示
    脉冲已经关断，而不是把相位公式无限延伸到整个时间轴。
    """

    def __init__(self, config: LFMConfig) -> None:
        self.config = config

    @property
    def slope_hz_per_s(self) -> float:
        """返回瞬时频率斜率，单位 Hz/s。"""
        return self.config.bandwidth_hz / self.config.duration_s

    def evaluate(self, t_seconds: float | np.ndarray) -> complex | np.ndarray:
        """计算一个或多个绝对时间点的复包络值。

        参数
        ----
        t_seconds:
            标量或任意形状的 NumPy 数组，单位 s。时间零点是脉冲开始。

        返回
        ----
        complex 或 numpy.ndarray
            与输入形状一致的复数值。脉冲有效区间外返回 `0j`。
        """
        times = np.asarray(t_seconds, dtype=np.float64)
        active = (times >= 0.0) & (times < self.config.duration_s)
        phase = (
            2.0 * np.pi * self.config.start_frequency_hz * times
            + np.pi * self.slope_hz_per_s * times**2
            + self.config.phase_rad
        )
        values = np.where(active, self.config.amplitude * np.exp(1j * phase), 0.0j)
        if times.ndim == 0:
            return complex(values.item())
        return values

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        """按 `fs_hz` 采样，返回 `(时间轴, 复包络)`。

        采样点使用 `0 <= t < duration_s` 的左闭右开约定，因此不会额外
        生成一个位于脉冲关断边界上的重复样本。
        """
        sample_count = int(np.ceil(self.config.duration_s * self.config.fs_hz))
        times = np.arange(sample_count, dtype=np.float64) / self.config.fs_hz
        return times, self.evaluate(times)
