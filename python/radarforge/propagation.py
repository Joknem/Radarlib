"""双程时延、传播相位和 PD 原始接收窗口的参考实现。"""

from __future__ import annotations

import numpy as np

from .arrays import UniformLinearArray
from .models import PointTarget, Scene
from .noise import SNRNoise, ThermalNoise, complex_white_noise, indexed_complex_noise
from .power import SPEED_OF_LIGHT_MPS, RadarEquation
from .results import FMCWReceiveWindow, PDReceiveWindow, SignalComponents
from .waveforms import FMCWConfig, FMCWWaveform, LFMPulseTrain, LFMWaveform


def two_way_delay_seconds(range_m: float | np.ndarray) -> float | np.ndarray:
    """将单站雷达距离转换为双程传播时延 `τ=2R/c`。"""
    ranges = np.asarray(range_m, dtype=np.float64)
    delays = 2.0 * ranges / SPEED_OF_LIGHT_MPS
    if ranges.ndim == 0:
        return float(delays.item())
    return delays


def simulate_point_target_echo(
    waveform: LFMWaveform | LFMPulseTrain | FMCWWaveform,
    target: PointTarget,
    times_s: float | np.ndarray,
    fc_hz: float,
    *,
    link_budget: RadarEquation | None = None,
) -> complex | np.ndarray:
    """计算一个点目标的复基带回波。

    采用时变距离模型：

    `y(t) = a * u(t - τ(t)) * exp(-j 2π fc τ(t))`

    link_budget=None 保留归一化复散射。启用时波形有效区间幅度须为 1，
    目标须提供 RCS 和单位模复散射相位，IQ 幅度为 sqrt(Pr(t))，单位 √W。
    时延仍采用接收时刻距离近似，不求解精确迟滞时间。
    """
    if fc_hz < 0:
        raise ValueError("fc_hz 不能为负数")
    times = np.asarray(times_s, dtype=np.float64)
    ranges = target.range_at(times)
    delays = two_way_delay_seconds(ranges)
    transmitted = waveform.evaluate(times - delays)
    carrier_phase = np.exp(-1j * 2.0 * np.pi * fc_hz * delays)
    values = target.complex_scattering * transmitted * carrier_phase
    if link_budget is not None:
        _validate_physical_target(target)
        amplitude = waveform_peak_amplitude(waveform)
        if amplitude != 1.0:
            raise ValueError("功率标定模式要求波形 amplitude=1，发射功率由 link_budget 指定")
        values *= np.sqrt(link_budget.received_power_w(ranges, target.rcs_m2, fc_hz))
    if times.ndim == 0:
        return complex(values.item())
    return values


def simulate_scene_echo(
    waveform: LFMWaveform | LFMPulseTrain | FMCWWaveform,
    scene: Scene,
    times_s: float | np.ndarray,
    fc_hz: float,
    *,
    link_budget: RadarEquation | None = None,
    rx_array: UniformLinearArray | None = None,
) -> complex | np.ndarray:
    """计算逐目标的相干回波，可附加远场窄带 ULA 接收通道轴。

    无阵列时与 times_s 同形；有阵列时为 (M, *times_s.shape)。使用
    L_m≈2R-y_m sinθ，因此各通道载频响应 exp(+j2π y_m sinθ/λ)。
    包络时延和雷达方程仍按阵元 0 计算，适用 R≫2D²/λ、B*D/c≪1，
    D 为孔径；不表示近场球面传播或宽带空间时延模型。
    """
    times = np.asarray(times_s, dtype=np.float64)
    if rx_array is not None and not isinstance(rx_array, UniformLinearArray):
        raise TypeError("rx_array 必须是 UniformLinearArray 或 None")
    shape = times.shape if rx_array is None else (rx_array.n_elements, *times.shape)
    total = np.zeros(shape, dtype=np.complex128)
    for target in scene.targets:
        echo = simulate_point_target_echo(waveform, target, times, fc_hz, link_budget=link_budget)
        if rx_array is not None:
            steering = rx_array.steering_vector(target.azimuth_deg, fc_hz)
            echo = steering.reshape((-1,) + (1,) * times.ndim) * echo
        total += echo
    if times.ndim == 0 and rx_array is None:
        return complex(total.item())
    return total


def simulate_pd_receive(
    waveform: LFMPulseTrain,
    scene: Scene,
    fc_hz: float,
    n_fast_samples: int,
    fs_adc_hz: float,
    fast_time_start_s: float = 0.0,
    *,
    link_budget: RadarEquation | None = None,
    noise: ThermalNoise | SNRNoise | None = None,
    noise_seed: int | None = None,
    rx_array: UniformLinearArray | None = None,
    echo_backend=None,
    pulse_start=0,
    pulse_count=None,
    noise_stream=None,
) -> PDReceiveWindow:
    """生成 PD 的原始复基带接收窗口，不执行脉冲压缩。

    每个脉冲的快时间窗口从 `fast_time_start_s` 开始，慢时间由脉冲串
    的 PRI 决定。返回的数据最后一维是连续快时间，便于后续匹配滤波。
    link_budget 标定 IQ 为 √W；ThermalNoise 仅允许在此模式启用。
    SNRNoise 可用于标定或归一化模式，但必须给出参考范围。局部白噪声
    在场景相干叠加后加入整个窗口（包括无回波区），分量同时保留。
    rx_array 启用首位通道轴，噪声在通道之间独立，预算为每阵元功率。
    """
    if n_fast_samples <= 0:
        raise ValueError("n_fast_samples 必须大于 0")
    if fs_adc_hz <= 0:
        raise ValueError("fs_adc_hz 必须大于 0")
    fast_times = fast_time_start_s + np.arange(n_fast_samples, dtype=np.float64) / fs_adc_hz
    pulse_indices = _pulse_indices(waveform.config.n_pulses, pulse_start, pulse_count)
    sweep_starts = pulse_indices * waveform.config.pri_s
    absolute_times = sweep_starts[:, None] + fast_times[None, :]
    _validate_receiver(link_budget, noise, fc_hz)
    evaluator = simulate_scene_echo if echo_backend is None else echo_backend.scene_echo
    signal = evaluator(
        waveform, scene, absolute_times, fc_hz, link_budget=link_budget, rx_array=rx_array
    )
    part, metadata = _receive_components(
        signal,
        scene,
        fc_hz,
        fs_adc_hz,
        link_budget,
        noise,
        noise_seed,
        pulse_start=pulse_start,
        noise_stream=noise_stream,
    )
    return PDReceiveWindow(fast_times, sweep_starts, absolute_times, part.received, part, metadata)


def simulate_fmcw_receive(
    waveform: FMCWWaveform,
    scene: Scene,
    fc_hz: float,
    *,
    link_budget: RadarEquation | None = None,
    noise: ThermalNoise | SNRNoise | None = None,
    noise_seed: int | None = None,
    rx_array: UniformLinearArray | None = None,
    echo_backend=None,
    pulse_start=0,
    pulse_count=None,
    noise_stream=None,
) -> FMCWReceiveWindow:
    """生成 FMCW 基带和 IF，输入等效噪声在混频前加入。

    单位模 LO 保持噪声功率；这里是理想混频器的离散等效模型，fs 是 IF
    采样率，不代表先在这个低采样率下重建宽带 RF 波形。
    rx_array 启用首位通道轴；IF 的空间响应是原始接收响应的共轭。
    """
    _validate_receiver(link_budget, noise, fc_hz)
    if noise is not None and waveform.config.amplitude != 1.0:
        raise ValueError("噪声模型要求单位幅度的 FMCW 本振")
    config: FMCWConfig = waveform.config
    fast_times, _ = waveform.sample_fast_time()
    chirp_starts = _pulse_indices(config.n_chirps, pulse_start, pulse_count) * config.chirp_period_s
    absolute_times = chirp_starts[:, None] + fast_times[None, :]
    tx = waveform.evaluate(absolute_times)
    evaluator = simulate_scene_echo if echo_backend is None else echo_backend.scene_echo
    signal = evaluator(
        waveform, scene, absolute_times, fc_hz, link_budget=link_budget, rx_array=rx_array
    )
    part, metadata = _receive_components(
        signal,
        scene,
        fc_hz,
        config.fs_hz,
        link_budget,
        noise,
        noise_seed,
        pulse_start=pulse_start,
        noise_stream=noise_stream,
    )
    # Dechirp 对复数是共轭线性，但仍满足 T(s+n)=T(s)+T(n)。
    if_signal, if_noise = tx * np.conj(part.signal), tx * np.conj(part.noise)
    if_part = SignalComponents(
        "dechirped_if",
        if_signal,
        if_noise,
        tx * np.conj(part.received),
        part.expected_noise_power * np.abs(tx) ** 2,
        part.power_unit,
    )
    return FMCWReceiveWindow(
        fast_times,
        chirp_starts,
        absolute_times,
        part.received,
        if_part.received,
        part,
        if_part,
        metadata,
    )


def _validate_physical_target(target: PointTarget) -> None:
    if target.rcs_m2 is None:
        raise ValueError("功率标定模式要求每个目标显式指定 rcs_m2")
    if not np.isclose(abs(target.complex_scattering), 1.0, rtol=0, atol=1e-12):
        raise ValueError("功率标定模式的 complex_scattering 模长必须为 1，幅度由 RCS 决定")


def waveform_peak_amplitude(waveform):
    """读取波形显式峰值声明；自定义评价器不从有限采样猜测连续峰值。"""
    if hasattr(waveform, "peak_amplitude"):
        return waveform.peak_amplitude
    return (
        waveform.config.pulse.amplitude
        if isinstance(waveform, LFMPulseTrain)
        else waveform.config.amplitude
    )


def _validate_receiver(link_budget, noise, fc_hz) -> None:
    if not np.isfinite(fc_hz) or fc_hz <= 0:
        raise ValueError("fc_hz 必须是正有限数")
    if noise is not None and not isinstance(noise, (ThermalNoise, SNRNoise)):
        raise TypeError("noise 必须是单个 ThermalNoise、SNRNoise 或 None，两种模型互斥")
    if isinstance(noise, ThermalNoise) and link_budget is None:
        raise ValueError("热噪声单位为 W，须同时提供 link_budget，不能与归一化 IQ 混用")


def _pulse_indices(total, start, count):
    count = total - start if count is None else count
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (start, count)) or (
        start < 0 or count < 1 or start + count > total
    ):
        raise ValueError("脉冲切片超出完整发射时间表")
    return np.arange(start, start + count, dtype=float)


def _receive_noise_budget(signal, scene, fc_hz, fs_hz, link_budget, noise):
    """只解析同级噪声功率与参考范围，不抽样随机数。"""
    unit = "W" if link_budget is not None else "normalized"
    metadata = {"noise_model": "none", "noise_reference": None}
    power = 0.0
    if isinstance(noise, ThermalNoise):
        power = noise.power_w(fs_hz)
        metadata["noise_model"] = "thermal"
    elif isinstance(noise, SNRNoise):
        count = None
        if noise.reference in {"window", "mask"}:
            samples = signal
            if noise.reference == "mask":
                if noise.reference_mask.shape != signal.shape:
                    raise ValueError("reference_mask 必须与原始接收数组同形")
                samples = samples[noise.reference_mask]
            reference_power = float(np.mean(np.abs(samples) ** 2))
            count = samples.size
        elif noise.reference == "target_t0":
            if link_budget is None:
                raise ValueError("target_t0 需要 link_budget，以计算目标开启期物理功率")
            if noise.target_index >= len(scene.targets):
                raise ValueError("target_index 超出场景目标数量")
            target = scene.targets[noise.target_index]
            reference_power = float(
                link_budget.received_power_w(target.range_m, target.rcs_m2, fc_hz)
            )
        else:
            if noise.power_unit != unit:
                raise ValueError("fixed 参考功率的 power_unit 与当前 IQ 标定单位不一致")
            reference_power = noise.reference_power
        power = noise.power_for_reference(reference_power)
        metadata.update(
            {
                "noise_model": "specified_snr",
                "noise_reference": noise.reference,
                "requested_input_snr_db": noise.snr_db,
                "reference_signal_power": reference_power,
                "reference_power_unit": unit,
                "reference_sample_count": count,
                "reference_target_index": noise.target_index,
                "reference_stage": "rx_baseband",
                "reference_scope": {
                    "window": "完整原始接收窗口，场景相干总信号，包含关断区",
                    "mask": "用户指定原始接收样本选区，场景相干总信号",
                    "target_t0": "指定目标 t=0 开启期物理预算，不保证回波位于接收窗口",
                    "fixed": "外部固定参考功率，不随当前场景重新标定",
                }[noise.reference],
                "reference_mask_shape": list(noise.reference_mask.shape)
                if noise.reference_mask is not None
                else None,
            }
        )
    metadata.update({"expected_input_noise_power": power, "noise_power_unit": unit})
    return power, unit, metadata


def _receive_components(
    signal, scene, fc_hz, fs_hz, link_budget, noise, seed, *, pulse_start=0, noise_stream=None
):
    """统一解析接收端噪声预算；每个接收窗口只加入一个噪声过程。"""
    power, unit, metadata = _receive_noise_budget(signal, scene, fc_hz, fs_hz, link_budget, noise)
    realization = (
        complex_white_noise(signal.shape, power, seed)
        if noise_stream is None or power == 0
        else indexed_complex_noise(
            signal.shape, power, seed, pulse_start=pulse_start, stream=noise_stream
        )
    )
    metadata["random_algorithm"] = "PCG64-legacy" if noise_stream is None else "Philox-pulse-v1"
    metadata["random_stream"] = noise_stream
    metadata.update({"expected_input_noise_power": power, "noise_power_unit": unit})
    part = SignalComponents("rx_baseband", signal, realization, signal + realization, power, unit)
    return part, metadata
