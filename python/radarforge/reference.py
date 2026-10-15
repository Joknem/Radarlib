"""高精度参考模型的兼容入口。

波形定义已经归档到 :mod:`radarforge.waveforms`，传播和接收窗口位于
:mod:`radarforge.propagation`。本文件保留旧版导入路径，避免教学笔记和
外部实验代码因为模块整理而失效。
"""

from .propagation import (
    PDReceiveWindow,
    simulate_pd_receive,
    simulate_point_target_echo,
    simulate_scene_echo,
    two_way_delay_seconds,
)
from .waveforms import LFMConfig, LFMPulseTrain, LFMPulseTrainConfig, LFMWaveform

__all__ = [
    "LFMConfig",
    "LFMPulseTrain",
    "LFMPulseTrainConfig",
    "LFMWaveform",
    "PDReceiveWindow",
    "simulate_pd_receive",
    "simulate_point_target_echo",
    "simulate_scene_echo",
    "two_way_delay_seconds",
]
