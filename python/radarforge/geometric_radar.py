"""三维几何前端：完整传播与接收后仍输出同一个 RangeProfileBlock。"""

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import ArrayGeometry, RigidMotion, solve_path
from .noise import SNRNoise, ThermalNoise
from .processing import doppler_fft
from .receiver import ReceiverChain
from .waveforms import (
    SampledWaveform,
)


@dataclass(frozen=True)
class GeometricRadar:
    """将现有 PD/FMCW 时序与三维场景、阵列、平台及接收机组合。

    基础接收时间仍由 radar 描述。几何模型、接收非理想与执行后端分开：
    本类是 NumPy 参考，不把宽带几何精度与 dtype 精度混为一谈。
    """

    radar: object
    rx_array: ArrayGeometry
    platform: RigidMotion = field(default_factory=RigidMotion)
    tx_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    model: str = "wideband"
    receiver: ReceiverChain = field(default_factory=ReceiverChain)
    tx_positions_m: tuple[tuple[float, float, float], ...] | None = None
    event_tx_indices: tuple[int, ...] | None = None
    event_times_s: tuple[float, ...] | None = None
    cycle_tx_indices: tuple[int, ...] | None = None
    noise_correlation: tuple[tuple[complex, ...], ...] | None = None
    pulse_waveform: SampledWaveform | None = None

    def acquire(self, scene, **options):
        """经共同前端节点生成三维回波、真实接收和复数距离像。"""
        from .frontend import acquire_frontend

        return acquire_frontend(self, scene, **options)

    def _noise_power(self, signal, noise, scene, budget, *, fs_hz, fc_hz):
        if noise is None:
            return 0.0
        if isinstance(noise, ThermalNoise):
            if budget is None:
                raise ValueError("物理热噪声需要雷达方程")
            return noise.power_w(fs_hz)
        if not isinstance(noise, SNRNoise):
            raise TypeError("噪声必须为 ThermalNoise 或 SNRNoise")
        if noise.reference in {"window", "mask"}:
            if noise.reference == "mask" and noise.reference_mask.shape != signal.shape:
                raise ValueError("噪声参考 mask 必须与接收数据同形")
            reference = np.mean(
                abs(signal if noise.reference == "window" else signal[noise.reference_mask]) ** 2
            )
        elif noise.reference == "fixed":
            if noise.power_unit != ("W" if budget is not None else "normalized"):
                raise ValueError("固定噪声参考单位与仿真单位不符")
            reference = noise.reference_power
        else:
            if budget is None or noise.target_index >= len(scene.scatterers):
                raise ValueError("target_t0 需要合法散射点及雷达方程")
            target = scene.scatterers[noise.target_index]
            path = solve_path(
                np.array([0.0]),
                target,
                self.platform,
                self.tx_local_m,
                self.rx_array.positions_m[0],
            )
            reference = float(
                budget.received_power_w(
                    np.sqrt(path.tx_range_m * path.rx_range_m), target.rcs_m2, fc_hz
                )[0]
            )
        return noise.power_for_reference(float(reference))

    def simulate(self, scene, *, slow_window="hann", **options):
        """兼容便利入口：几何前端后调用共同 Doppler 核。"""
        result = self.acquire(scene, **options)
        block = result.range_profiles
        rdm = doppler_fft(
            block.data,
            block.pulse_times_s,
            block.range_axis_m,
            fc_hz=block.acquisition["fc_hz"],
            phase_convention=block.phase_convention,
            slow_window=slow_window,
        )
        return replace(result, rdm=rdm)
