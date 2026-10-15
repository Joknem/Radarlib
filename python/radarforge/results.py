"""RadarForge 的结果数据协议。

结果对象只描述数据和时间元数据，不负责生成波形或执行 DSP。这样后续
脉冲压缩、Doppler FFT 和 GPU 后端可以共享同一输出协议。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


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


@dataclass(frozen=True, slots=True)
class FMCWReceiveWindow:
    """FMCW 的接收复基带和 Dechirp 后 IF 数据。"""

    fast_times_s: np.ndarray
    chirp_start_times_s: np.ndarray
    absolute_times_s: np.ndarray
    rx_baseband: np.ndarray
    dechirped_if: np.ndarray


@dataclass(frozen=True, slots=True)
class RDMResult:
    """距离-速度图及其物理坐标轴。"""

    data: np.ndarray
    range_axis_m: np.ndarray
    velocity_axis_mps: np.ndarray

    @property
    def power_db(self) -> np.ndarray:
        """返回以最大功率归一化的 dB 图，便于绘图和检测。"""
        power = np.abs(self.data) ** 2
        peak = max(float(np.max(power)), np.finfo(np.float64).tiny)
        return 10.0 * np.log10(np.maximum(power, np.finfo(np.float64).tiny) / peak)


@dataclass(frozen=True, slots=True)
class CFARResult:
    """二维 CA-CFAR 的检测掩码和估计阈值。"""

    detections: np.ndarray
    threshold_power: np.ndarray


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """PD/FMCW 共用的仿真结果协议。

    不同处理阶段使用不同字段，避免把原始复基带、FMCW IF 和 RDM 混称为
    “IQ”。未产生的阶段保持为 `None`。
    """

    mode: str
    backend: str
    fast_times_s: np.ndarray
    slow_times_s: np.ndarray
    rx_baseband: np.ndarray | None = None
    dechirped_if: np.ndarray | None = None
    range_compressed: np.ndarray | None = None
    rdm: RDMResult | None = None
    metadata: dict[str, Any] | None = None
