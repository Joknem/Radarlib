"""RadarForge 公共 Python 接口。

当前版本提供 LFM 参考波形、点目标场景、双程时延、传播相位和
PD 匹配滤波前的原始复基带接收窗口。
"""

from .models import PointTarget, Scene
from .propagation import (
    simulate_pd_receive,
    simulate_point_target_echo,
    simulate_scene_echo,
    two_way_delay_seconds,
)
from .results import PDReceiveWindow
from .waveforms import LFMConfig, LFMPulseTrain, LFMPulseTrainConfig, LFMWaveform

__all__ = [
    "LFMConfig",
    "LFMPulseTrain",
    "LFMPulseTrainConfig",
    "LFMWaveform",
    "PDReceiveWindow",
    "PointTarget",
    "Scene",
    "simulate_pd_receive",
    "simulate_point_target_echo",
    "simulate_scene_echo",
    "two_way_delay_seconds",
]
