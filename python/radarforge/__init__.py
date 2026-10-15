"""RadarForge 公共 Python 接口。

当前版本先提供高精度的 LFM 参考波形。后续阶段将在此处逐步加入场景、
PD/FMCW 接收链以及 Rust 计算后端。
"""

from .reference import LFMConfig, LFMWaveform

__all__ = ["LFMConfig", "LFMWaveform"]
