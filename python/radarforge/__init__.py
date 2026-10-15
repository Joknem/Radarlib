"""RadarForge 公共 Python 接口。

当前版本提供 LFM/PD/FMCW 的 NumPy 参考仿真、统一场景与结果协议、
距离-多普勒处理和基础 CFAR。
"""

from .models import PointTarget, Scene
from .propagation import (
    simulate_fmcw_receive,
    simulate_pd_receive,
    simulate_point_target_echo,
    simulate_scene_echo,
    two_way_delay_seconds,
)
from .radar import FMCWRadar, PulsedLFMRadar, Radar
from .results import CFARResult, FMCWReceiveWindow, PDReceiveWindow, RDMResult, SimulationResult
from .waveforms import (
    FMCWConfig,
    FMCWWaveform,
    LFMConfig,
    LFMPulseTrain,
    LFMPulseTrainConfig,
    LFMWaveform,
)

__all__ = [
    "LFMConfig",
    "FMCWConfig",
    "FMCWWaveform",
    "LFMPulseTrain",
    "LFMPulseTrainConfig",
    "LFMWaveform",
    "FMCWRadar",
    "PulsedLFMRadar",
    "Radar",
    "CFARResult",
    "FMCWReceiveWindow",
    "PDReceiveWindow",
    "RDMResult",
    "SimulationResult",
    "PointTarget",
    "Scene",
    "simulate_fmcw_receive",
    "simulate_pd_receive",
    "simulate_point_target_echo",
    "simulate_scene_echo",
    "two_way_delay_seconds",
]
