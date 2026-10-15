"""面向用户的 PD/FMCW 雷达配置和仿真入口。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .models import Scene
from .processing import fmcw_range_doppler, matched_filter, pd_range_doppler
from .propagation import simulate_fmcw_receive, simulate_pd_receive
from .results import SimulationResult
from .waveforms import (
    FMCWConfig,
    FMCWWaveform,
    LFMConfig,
    LFMPulseTrain,
    LFMPulseTrainConfig,
)

BackendName = Literal["reference", "cpu", "auto"]


def _validate_backend(backend: BackendName) -> str:
    """验证 MVP 阶段可用的后端名称。"""
    if backend not in {"reference", "cpu", "auto"}:
        raise ValueError("MVP 当前只支持 backend='reference'、'cpu' 或 'auto'")
    return "numpy-reference" if backend in {"reference", "auto"} else "numpy-cpu"


@dataclass(frozen=True, slots=True)
class PulsedLFMRadar:
    """脉冲多普勒 LFM 雷达配置。"""

    fc_hz: float
    bandwidth_hz: float
    pulse_width_s: float
    pri_s: float
    n_pulses: int
    fs_adc_hz: float
    n_fast_samples: int
    fast_time_start_s: float = 0.0

    def simulate(
        self,
        scene: Scene,
        backend: BackendName = "reference",
        precision: Literal["accurate", "balanced"] = "accurate",
        range_window: str | None = None,
        slow_window: str | None = "hann",
    ) -> SimulationResult:
        """生成 PD 原始 IQ、脉冲压缩结果和距离-速度图。"""
        backend_name = _validate_backend(backend)
        if precision not in {"accurate", "balanced"}:
            raise ValueError("precision 只支持 accurate 或 balanced")
        pulse = LFMConfig(
            bandwidth_hz=self.bandwidth_hz,
            duration_s=self.pulse_width_s,
            fs_hz=self.fs_adc_hz,
            start_frequency_hz=-self.bandwidth_hz / 2.0,
        )
        train = LFMPulseTrain(LFMPulseTrainConfig(pulse, self.pri_s, self.n_pulses))
        receive = simulate_pd_receive(
            train,
            scene,
            self.fc_hz,
            n_fast_samples=self.n_fast_samples,
            fs_adc_hz=self.fs_adc_hz,
            fast_time_start_s=self.fast_time_start_s,
        )
        _, tx_reference = train.pulse.sample()
        compressed, delay_axis = matched_filter(
            receive.rx_baseband,
            tx_reference,
            self.fs_adc_hz,
            self.fast_time_start_s,
            window=range_window,
        )
        rdm = pd_range_doppler(
            compressed,
            self.pri_s,
            self.fc_hz,
            delay_axis * 299_792_458.0 / 2.0,
            slow_window=slow_window,
        )
        return SimulationResult(
            mode="pd",
            backend=backend_name,
            fast_times_s=delay_axis,
            slow_times_s=receive.sweep_start_times_s,
            rx_baseband=receive.rx_baseband,
            range_compressed=compressed,
            rdm=rdm,
            metadata={
                "fc_hz": self.fc_hz,
                "bandwidth_hz": self.bandwidth_hz,
                "pulse_width_s": self.pulse_width_s,
                "pri_s": self.pri_s,
                "precision": precision,
            },
        )


@dataclass(frozen=True, slots=True)
class FMCWRadar:
    """上扫 FMCW 雷达配置。"""

    fc_hz: float
    bandwidth_hz: float
    chirp_duration_s: float
    chirp_period_s: float
    n_chirps: int
    fs_adc_hz: float

    def simulate(
        self,
        scene: Scene,
        backend: BackendName = "reference",
        precision: Literal["accurate", "balanced"] = "accurate",
        fast_window: str | None = "hann",
        slow_window: str | None = "hann",
    ) -> SimulationResult:
        """生成 FMCW 接收基带、Dechirp IF 和距离-速度图。"""
        backend_name = _validate_backend(backend)
        if precision not in {"accurate", "balanced"}:
            raise ValueError("precision 只支持 accurate 或 balanced")
        config = FMCWConfig(
            bandwidth_hz=self.bandwidth_hz,
            chirp_duration_s=self.chirp_duration_s,
            chirp_period_s=self.chirp_period_s,
            n_chirps=self.n_chirps,
            fs_hz=self.fs_adc_hz,
        )
        waveform = FMCWWaveform(config)
        receive = simulate_fmcw_receive(waveform, scene, self.fc_hz)
        rdm = fmcw_range_doppler(
            receive.dechirped_if,
            self.fs_adc_hz,
            self.chirp_period_s,
            waveform.slope_hz_per_s,
            self.fc_hz,
            fast_window=fast_window,
            slow_window=slow_window,
        )
        return SimulationResult(
            mode="fmcw",
            backend=backend_name,
            fast_times_s=receive.fast_times_s,
            slow_times_s=receive.chirp_start_times_s,
            rx_baseband=receive.rx_baseband,
            dechirped_if=receive.dechirped_if,
            rdm=rdm,
            metadata={
                "fc_hz": self.fc_hz,
                "bandwidth_hz": self.bandwidth_hz,
                "chirp_duration_s": self.chirp_duration_s,
                "chirp_period_s": self.chirp_period_s,
                "precision": precision,
            },
        )


class Radar:
    """用户侧雷达工厂，提供统一的 `Radar.pulsed_lfm`/`Radar.fmcw` API。"""

    @classmethod
    def pulsed_lfm(cls, **kwargs: float | int) -> PulsedLFMRadar:
        """创建脉冲多普勒 LFM 雷达。"""
        return PulsedLFMRadar(**kwargs)

    @classmethod
    def fmcw(cls, **kwargs: float | int) -> FMCWRadar:
        """创建上扫 FMCW 雷达。"""
        return FMCWRadar(**kwargs)
