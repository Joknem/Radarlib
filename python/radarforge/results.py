"""RadarForge 的结果数据协议。

结果对象只描述数据和时间元数据，不负责生成波形或执行 DSP。这样后续
脉冲压缩、Doppler FFT 和 GPU 后端可以共享同一输出协议。
"""

from __future__ import annotations

from dataclasses import dataclass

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
