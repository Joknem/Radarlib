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


@dataclass(frozen=True, slots=True)
class LFMPulseTrainConfig:
    """理想 LFM 脉冲串的时序参数。

    每个脉冲都使用同一个 `LFMConfig`，相位默认在脉冲开始时受控复位。
    这种约定先服务于 PD 接收链的时序验证；连续相位发射将在后续单独加入。
    """

    pulse: LFMConfig
    pri_s: float
    n_pulses: int

    def __post_init__(self) -> None:
        """验证脉冲宽度不能超过 PRI，避免脉冲在时间上重叠。"""
        if self.pri_s < self.pulse.duration_s:
            raise ValueError("pri_s 不能小于脉冲持续时间")
        if self.n_pulses <= 0:
            raise ValueError("n_pulses 必须大于 0")


class LFMPulseTrain:
    """按固定 PRI 重复发送 LFM 脉冲的连续时间评价器。"""

    def __init__(self, config: LFMPulseTrainConfig) -> None:
        self.config = config
        self.pulse = LFMWaveform(config.pulse)

    def evaluate(self, t_seconds: float | np.ndarray) -> complex | np.ndarray:
        """计算脉冲串在绝对时间轴上的复包络值。

        时间轴从第一个脉冲的发射时刻开始。第 `k` 个脉冲的有效区间是
        `[k * PRI, k * PRI + duration)`，每个脉冲的 LFM 相位从同一个
        `phase_rad` 开始。
        """
        times = np.asarray(t_seconds, dtype=np.float64)
        total_duration = self.config.n_pulses * self.config.pri_s
        active_train = (times >= 0.0) & (times < total_duration)
        pulse_index = np.floor(np.maximum(times, 0.0) / self.config.pri_s)
        local_time = times - pulse_index * self.config.pri_s
        # 浮点数可能把理论上的边界 110 μs 算成 109.999999999 μs；
        # 用极小容差把它仍然视为关断边界，避免产生“多一个采样点”的假脉冲。
        at_end_boundary = np.isclose(
            local_time,
            self.config.pulse.duration_s,
            rtol=0.0,
            atol=1e-15,
        )
        active_pulse = active_train & (local_time < self.config.pulse.duration_s) & ~at_end_boundary
        values = np.where(active_pulse, self.pulse.evaluate(local_time), 0.0j)
        if times.ndim == 0:
            return complex(values.item())
        return values

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        """按单脉冲配置的采样率采样整个脉冲串。"""
        count = int(np.ceil(self.config.n_pulses * self.config.pri_s * self.config.pulse.fs_hz))
        times = np.arange(count, dtype=np.float64) / self.config.pulse.fs_hz
        return times, self.evaluate(times)


@dataclass(frozen=True, slots=True)
class FMCWConfig:
    """FMCW Chirp 序列参数。

    `chirp_duration_s` 是有效扫频时间 `T_on`，`chirp_period_s` 是 Chirp
    重复周期 `T_c`。二者可以不同，空闲区间会被明确置零。
    """

    bandwidth_hz: float
    chirp_duration_s: float
    chirp_period_s: float
    n_chirps: int
    fs_hz: float
    start_frequency_hz: float = 0.0
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        """验证 FMCW 时序和采样参数。"""
        if self.bandwidth_hz <= 0:
            raise ValueError("bandwidth_hz 必须大于 0")
        if self.chirp_duration_s <= 0:
            raise ValueError("chirp_duration_s 必须大于 0")
        if self.chirp_period_s < self.chirp_duration_s:
            raise ValueError("chirp_period_s 不能小于 chirp_duration_s")
        if self.n_chirps <= 0:
            raise ValueError("n_chirps 必须大于 0")
        if self.fs_hz <= 0:
            raise ValueError("fs_hz 必须大于 0")
        if self.amplitude < 0:
            raise ValueError("amplitude 不能为负数")


class FMCWWaveform:
    """按 Chirp 周期重复的上扫 FMCW 复基带波形。"""

    def __init__(self, config: FMCWConfig) -> None:
        self.config = config

    @property
    def slope_hz_per_s(self) -> float:
        """返回有效扫频时间内的频率斜率 `S=B/T_on`。"""
        return self.config.bandwidth_hz / self.config.chirp_duration_s

    def evaluate(self, t_seconds: float | np.ndarray) -> complex | np.ndarray:
        """计算绝对时间轴上的 Chirp 复包络，空闲区返回 `0j`。"""
        times = np.asarray(t_seconds, dtype=np.float64)
        total_duration = self.config.n_chirps * self.config.chirp_period_s
        active_train = (times >= 0.0) & (times < total_duration)
        chirp_index = np.floor(np.maximum(times, 0.0) / self.config.chirp_period_s)
        local_time = times - chirp_index * self.config.chirp_period_s
        active_chirp = active_train & (local_time < self.config.chirp_duration_s)
        phase = (
            2.0 * np.pi * self.config.start_frequency_hz * local_time
            + np.pi * self.slope_hz_per_s * local_time**2
        )
        values = np.where(active_chirp, self.config.amplitude * np.exp(1j * phase), 0.0j)
        if times.ndim == 0:
            return complex(values.item())
        return values

    def sample_fast_time(self) -> tuple[np.ndarray, np.ndarray]:
        """返回单个 Chirp 有效区间的快时间采样。"""
        n_samples = int(np.ceil(self.config.chirp_duration_s * self.config.fs_hz))
        times = np.arange(n_samples, dtype=np.float64) / self.config.fs_hz
        return times, self.evaluate(times)
