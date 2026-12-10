"""PD/FMCW 完整前端与兼容仿真入口；后端可从复数距离像独立开始。"""

from dataclasses import asdict, dataclass
from typing import Literal

from .arrays import UniformLinearArray
from .models import Scene
from .noise import ThermalNoise, snr_db
from .results import SimulationResult

BackendName = Literal["reference", "cpu", "cuda", "wgpu", "auto"]


@dataclass(frozen=True, slots=True)
class PulsedLFMRadar:
    """PD 前端参数；无阵列的旧接口返回二维，新协议始终保留通道轴。"""

    fc_hz: float
    bandwidth_hz: float
    pulse_width_s: float
    pri_s: float
    n_pulses: int
    fs_adc_hz: float
    n_fast_samples: int
    fast_time_start_s: float = 0.0
    rx_array: UniformLinearArray | None = None

    def acquire(self, scene: Scene, **options) -> SimulationResult:
        """生成接收、脉压和标准距离像，不执行 Doppler 或检测。

        options 与 simulate 的接收/距离选项相同；真值分量仅保存在返回的
        评估字段，range_profiles 中只有实际观测与合法采集描述。
        """
        return _simulate(self, scene, process_doppler=False, **options)

    def simulate(
        self,
        scene: Scene,
        backend="reference",
        precision="accurate",
        range_window=None,
        slow_window="hann",
        *,
        link_budget=None,
        noise=None,
        noise_seed=None,
        retain_components=True,
        frontend=None,
        retain_frontend=False,
    ) -> SimulationResult:
        """兼容入口：完整 PD 前端加共用 Doppler 核，保留既有字段和 SNR 报告。"""
        return _simulate(
            self,
            scene,
            backend=backend,
            precision=precision,
            range_window=range_window,
            slow_window=slow_window,
            link_budget=link_budget,
            noise=noise,
            noise_seed=noise_seed,
            retain_components=retain_components,
            frontend=frontend,
            retain_frontend=retain_frontend,
        )


@dataclass(frozen=True, slots=True)
class FMCWRadar:
    """上扫 FMCW 前端，IF 使用 tx*conj(rx)，保留共轭空间相位。"""

    fc_hz: float
    bandwidth_hz: float
    chirp_duration_s: float
    chirp_period_s: float
    n_chirps: int
    fs_adc_hz: float
    rx_array: UniformLinearArray | None = None

    def acquire(self, scene: Scene, **options) -> SimulationResult:
        """生成接收、IF、距离 FFT 和标准距离像，不执行 Doppler。"""
        return _simulate(self, scene, process_doppler=False, **options)

    def simulate(
        self,
        scene: Scene,
        backend="reference",
        precision="accurate",
        fast_window="hann",
        slow_window="hann",
        *,
        link_budget=None,
        noise=None,
        noise_seed=None,
        retain_components=True,
        frontend=None,
        retain_frontend=False,
    ) -> SimulationResult:
        """兼容入口：FMCW 距离 FFT 与共用慢时间核分别执行。"""
        return _simulate(
            self,
            scene,
            backend=backend,
            precision=precision,
            fast_window=fast_window,
            slow_window=slow_window,
            link_budget=link_budget,
            noise=noise,
            noise_seed=noise_seed,
            retain_components=retain_components,
            frontend=frontend,
            retain_frontend=retain_frontend,
        )


class Radar:
    """兼容的雷达配置工厂。"""

    @classmethod
    def pulsed_lfm(cls, **kwargs):
        """创建 PD 雷达。"""
        return PulsedLFMRadar(**kwargs)

    @classmethod
    def fmcw(cls, **kwargs):
        """创建 FMCW 雷达。"""
        return FMCWRadar(**kwargs)


def _simulate(
    radar,
    scene,
    *,
    backend="reference",
    precision="accurate",
    range_window=None,
    fast_window="hann",
    slow_window="hann",
    link_budget=None,
    noise=None,
    noise_seed=None,
    retain_components=True,
    process_doppler=True,
    pulse_start=0,
    pulse_count=None,
    noise_stream=None,
    frontend=None,
    retain_frontend=False,
):
    """兼容参数转交统一前端；实际观测和独立评估由同一会话管理。"""
    from .frontend import acquire_frontend

    return acquire_frontend(
        radar,
        scene,
        backend=backend,
        precision=precision,
        range_window=range_window,
        fast_window=fast_window,
        slow_window=slow_window,
        link_budget=link_budget,
        noise=noise,
        noise_seed=noise_seed,
        retain_components=retain_components,
        process_doppler=process_doppler,
        pulse_start=pulse_start,
        pulse_count=pulse_count,
        noise_stream=noise_stream,
        frontend=frontend,
        retain_frontend=retain_frontend,
    )


def _array_metadata(array, mode):
    """记录空间相位方向和每阵元功率语义，使下游测角不依赖猜测。"""
    return {
        "rx_array": None
        if array is None
        else {
            "geometry": "ula_y",
            "n_elements": array.n_elements,
            "spacing_m": array.spacing_m,
            "positions_m": array.positions_m.tolist(),
            "propagation_model": "far_field_narrowband",
        },
        "input_data_axes": ["channel", "slow_time", "fast_time"]
        if array is not None
        else ["slow_time", "fast_time"],
        "spatial_phase_conventions": {
            "rx_baseband": "receive",
            **(
                {"range_compressed": "receive", "rdm": "receive"}
                if mode == "pd"
                else {"dechirped_if": "conjugated", "rdm": "conjugated"}
            ),
        },
        "input_power_scope": "每个接收阵元，未包含数字波束成形增益",
        "receiver_noise_spatial_model": "independent_channels",
    }


def _power_metadata(scene, fc_hz, fs_hz, link_budget, noise, seed, noise_metadata):
    """记录输入端预算；逐目标数值按 t=0 开启期计算，不是整场景 SNR。"""
    noise_power = noise_metadata["expected_input_noise_power"]
    targets = []
    if link_budget is not None:
        for target in scene.targets:
            power = float(link_budget.received_power_w(target.range_m, target.rcs_m2, fc_hz))
            targets.append(
                {
                    "range_m_at_t0": target.range_m,
                    "rcs_m2": target.rcs_m2,
                    "received_power_w_at_t0": power,
                    "input_snr_db_at_t0": float(snr_db(power, noise_power))
                    if power > 0 or noise_power > 0
                    else None,
                }
            )
    return {
        "amplitude_model": "radar_equation" if link_budget is not None else "normalized",
        "iq_unit": "sqrt(W)" if link_budget is not None else "normalized",
        "fs_adc_hz": fs_hz,
        "link_budget": asdict(link_budget) if link_budget is not None else None,
        "noise": asdict(noise)
        if isinstance(noise, ThermalNoise)
        else (
            {"snr_db": noise.snr_db, "reference": noise.reference} if noise is not None else None
        ),
        "noise_seed": seed,
        "noise_power_w": noise_power if link_budget is not None else None,
        "noise_bandwidth_hz": fs_hz if noise is not None else None,
        "noise_stage": "receiver_input_equivalent_before_dsp" if noise is not None else None,
        "target_link_budgets_at_t0": targets,
        **noise_metadata,
    }
