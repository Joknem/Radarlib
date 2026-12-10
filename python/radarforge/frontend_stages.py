"""前端内置物理与距离处理节点；正常观测和独立分量评估分开。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import convolve

from .data import ChannelDescriptor, RangeProfileBlock
from .frontend_data import SampledIQBlock, TransmissionPlan, _base, _mode
from .noise_covariance import FastTimeCovariance
from .power import SPEED_OF_LIGHT_MPS
from .processing import (
    _window,
    fmcw_range_fft,
    matched_filter,
)
from .receiver import ReceiverChain
from .results import SignalComponents
from .stages import StatelessStage
from .waveforms import (
    FMCWConfig,
    FMCWWaveform,
    LFMConfig,
    LFMPulseTrain,
    LFMPulseTrainConfig,
    SampledPulseTrain,
    SampledWaveform,
)


@dataclass(frozen=True)
class WaveformStage(StatelessStage):
    """解析 LFM/FMCW 或用户离散 PD 脉冲；时刻始终来自完整发射表。"""

    samples: tuple[complex, ...] | None = None
    sample_rate_hz: float | None = None
    interpolation: str = "linear"
    amplitude: float = 1.0
    start_frequency_hz: float | None = None
    sample_full_period: bool = False

    def describe(self):
        """声明波形节点只生成发射与采样计划。"""
        return {
            **super().describe(),
            "contract": {"input": "radar_config", "output": "transmission_plan"},
        }

    def process(self, radar, state, context):
        """构造当前绝对脉冲切片的计划，评价器仍包含整个发射序列。"""
        from .propagation import _pulse_indices

        base, mode = _base(radar), _mode(radar)
        if mode == "pd":
            pulse = getattr(radar, "pulse_waveform", None)
            if self.samples is not None:
                if self.sample_rate_hz is None:
                    raise ValueError("离散波形需要 sample_rate_hz")
                pulse = SampledWaveform(
                    np.asarray(self.samples), self.sample_rate_hz, self.interpolation
                )
            if pulse is None:
                pulse_config = LFMConfig(
                    base.bandwidth_hz,
                    base.pulse_width_s,
                    base.fs_adc_hz,
                    -base.bandwidth_hz / 2
                    if self.start_frequency_hz is None
                    else self.start_frequency_hz,
                    amplitude=self.amplitude,
                )
                train = LFMPulseTrain(LFMPulseTrainConfig(pulse_config, base.pri_s, base.n_pulses))
                pulse = train.pulse
                peak = self.amplitude
            else:
                if not np.isclose(pulse.duration_s, base.pulse_width_s, rtol=1e-9, atol=0):
                    raise ValueError("离散波形时长与 PD 脉宽声明不一致")
                train = SampledPulseTrain(pulse, base.pri_s, base.n_pulses)
                peak = float(np.max(abs(pulse.samples)))
            total, period, duration = base.n_pulses, base.pri_s, base.pulse_width_s
            fast = base.fast_time_start_s + np.arange(base.n_fast_samples) / base.fs_adc_hz
            slope = None
        else:
            if self.samples is not None or getattr(radar, "pulse_waveform", None) is not None:
                raise ValueError("默认 FMCW 距离映射需要解析 Chirp；离散脉冲用于 PD")
            train = FMCWWaveform(
                FMCWConfig(
                    base.bandwidth_hz,
                    base.chirp_duration_s,
                    base.chirp_period_s,
                    base.n_chirps,
                    base.fs_adc_hz,
                    start_frequency_hz=self.start_frequency_hz or 0.0,
                    amplitude=self.amplitude,
                )
            )
            fast, _ = train.sample_fast_time()
            total, period, duration = base.n_chirps, base.chirp_period_s, base.chirp_duration_s
            pulse, peak, slope = None, self.amplitude, train.slope_hz_per_s
        indices = _pulse_indices(total, context.get("pulse_start", 0), context.get("pulse_count"))
        event_times = getattr(radar, "event_times_s", None)
        event_indices = getattr(radar, "event_tx_indices", None)
        if event_times is not None:
            if event_indices is None:
                raise ValueError("非周期 TDM 必须同时提供 event_times_s 和 event_tx_indices")
            event_times = np.asarray(event_times, dtype=float)
            event_indices = np.asarray(event_indices, dtype=int)
            if (
                event_times.shape != (total,)
                or event_indices.shape != (total,)
                or not np.isfinite(event_times).all()
                or event_times[0] < 0
                or np.any(np.diff(event_times) <= 0)
                or np.any(event_indices < -1)
            ):
                raise ValueError("事件表长度、时间递增性或 Tx 索引无效")
            pulse_times = event_times[indices.astype(int)]
        else:
            pulse_times = indices * period
        capture_start, capture_samples = None, None
        if self.sample_full_period:
            samples = int(round(period * base.fs_adc_hz))
            start = int(round(fast[0] * base.fs_adc_hz))
            if (
                not np.isclose(samples, period * base.fs_adc_hz, rtol=0, atol=1e-7)
                or not np.isclose(start, fast[0] * base.fs_adc_hz, rtol=0, atol=1e-7)
                or start < 0
                or start + len(fast) > samples
            ):
                raise ValueError("连续采样要求 PRI 与捕获起点位于 ADC 栅格，捕获窗位于一个 PRI 内")
            capture_start, capture_samples = float(fast[0]), len(fast)
            fast = np.arange(samples) / base.fs_adc_hz
        return TransmissionPlan(
            train,
            pulse,
            mode,
            fast,
            pulse_times,
            base.fs_adc_hz,
            duration,
            period,
            base.fc_hz,
            base.bandwidth_hz,
            slope,
            peak,
            capture_start,
            capture_samples,
            event_times if event_times is not None else None,
            event_indices if event_times is not None else None,
        )


@dataclass(frozen=True)
class PropagationStage(StatelessStage):
    """复用径向或三维传播核；该位置可以用用户物理模型替换。"""

    def describe(self):
        """声明无噪声传播输出与原始接收相位。"""
        return {
            **super().describe(),
            "contract": {"input": "transmission_plan", "output": "propagated_iq"},
        }

    def process(self, plan, state, context):
        """生成逐通道实际传播值；场景只提供给传播与噪声预算节点。"""
        from .geometry import geometric_echo
        from .propagation import simulate_scene_echo

        radar, scene, budget = context["radar"], context["scene"], context.get("link_budget")
        if budget is not None and not np.isclose(plan.peak_amplitude, 1, rtol=0, atol=1e-12):
            raise ValueError("物理发射峰值功率模式要求波形峰值幅度为 1")
        times = plan.pulse_times_s[:, None] + plan.fast_times_s
        schedule = None
        geometric = hasattr(radar, "platform")
        if geometric:
            paths = [(plan, radar.tx_local_m)]
            positions = radar.rx_array.positions_m
            if radar.tx_positions_m is not None:
                from .mimo import ScheduledWaveform

                tx = np.asarray(radar.tx_positions_m, float)
                events = (
                    np.asarray(plan.event_tx_indices)
                    if plan.event_tx_indices is not None
                    else np.asarray(radar.event_tx_indices)
                )
                event_times = (
                    None
                    if plan.event_times_s is None
                    else np.asarray(plan.event_times_s, dtype=float)
                )
                base = _base(radar)
                total = base.n_pulses if plan.mode == "pd" else base.n_chirps
                if (
                    tx.ndim != 2
                    or tx.shape[1] != 3
                    or not len(tx)
                    or not np.isfinite(tx).all()
                    or events.shape != (total,)
                    or events.dtype.kind not in "iu"
                    or np.any(events < -1)
                    or np.any(events >= len(tx))
                ):
                    raise ValueError("TDM 必须提供有效三维 Tx 坐标和每时隙发射索引")
                if event_times is None:
                    slots = np.rint(plan.pulse_times_s / plan.period_s).astype(int)
                    timing_ok = np.all((slots >= 0) & (slots < total)) and np.allclose(
                        plan.pulse_times_s,
                        slots * plan.period_s,
                        rtol=1e-10,
                        atol=1e-14,
                    )
                else:
                    slots = np.searchsorted(event_times, plan.pulse_times_s)
                    timing_ok = bool(
                        np.all(slots < len(event_times))
                        and np.array_equal(event_times[slots], plan.pulse_times_s)
                    )
                if not timing_ok:
                    raise ValueError("TDM 事件时间与当前发射计划不一致")
                cycle = (
                    np.asarray(radar.cycle_tx_indices, dtype=int)
                    if radar.cycle_tx_indices is not None
                    else events[: len(tx)]
                )
                active = cycle[cycle >= 0]
                fixed_cycle = (
                    cycle.ndim != 1
                    or len(cycle) < len(tx)
                    or cycle.dtype.kind not in "iu"
                    or np.any(cycle < -1)
                    or np.any(cycle >= len(tx))
                    or not np.array_equal(np.sort(active), np.arange(len(tx)))
                    or total % len(cycle)
                    or not np.array_equal(
                        events.reshape(-1, len(cycle)),
                        np.tile(cycle, (total // len(cycle), 1)),
                    )
                )
                if event_times is None and fixed_cycle:
                    raise ValueError(
                        "TDM 循环必须显式包含每个 Tx 一次；含空时隙时请提供 cycle_tx_indices"
                    )
                # 事件表覆盖整次采集；当前计划只是接收切片。传播会按延迟后的
                # 实际发射时刻查表，不能只保存本块事件而丢掉跨块到达的回波。
                schedule = {
                    "tx_positions_m": tx.tolist(),
                    "event_tx_indices": events.tolist(),
                    "slot_period_s": plan.period_s,
                    **(
                        {
                            "event_times_s": event_times.tolist(),
                            "schedule_kind": "nonuniform",
                        }
                        if event_times is not None
                        else {"schedule_kind": "fixed_cycle"}
                    ),
                    # 记录循环中的实际 Tx 顺序和 -1 空时隙；TDMDemultiplexer 会据此
                    # 计算每个虚拟通道相对于循环起点的真实时间偏移。
                    "cycle_tx_indices": cycle.tolist(),
                }
                paths = [
                    (
                        ScheduledWaveform(
                            plan, events, plan.period_s, i, event_times_s=event_times
                        ),
                        position,
                    )
                    for i, position in enumerate(tx)
                ]
            signal = np.zeros((len(positions), *times.shape), complex)
            for transmitted, position in paths:
                signal += geometric_echo(
                    transmitted,
                    scene,
                    times,
                    plan.fc_hz,
                    radar.rx_array,
                    platform=radar.platform,
                    tx_local_m=position,
                    link_budget=budget,
                    model=radar.model,
                )
            model = radar.model
        else:
            engine = context["engine"]
            evaluator = (
                simulate_scene_echo if engine.requested == "reference" else engine.scene_echo
            )
            signal = evaluator(
                plan, scene, times, plan.fc_hz, link_budget=budget, rx_array=radar.rx_array
            )
            if signal.ndim == 2:
                signal = signal[None]
            positions = None if radar.rx_array is None else radar.rx_array.positions_m
            model = "far_field_narrowband"
        channels = tuple(
            ChannelDescriptor(
                str(i),
                "rx",
                None if positions is None else tuple(positions[i]),
                positions is not None,
            )
            for i in range(signal.shape[0])
        )
        timing = (
            {"pri_s": plan.period_s, "pulse_width_s": plan.duration_s}
            if plan.mode == "pd"
            else {"chirp_period_s": plan.period_s, "chirp_duration_s": plan.duration_s}
        )
        return SampledIQBlock(
            signal,
            plan.fast_times_s,
            plan.pulse_times_s,
            channels,
            plan.fs_hz,
            "receive",
            {
                "fc_hz": plan.fc_hz,
                "bandwidth_hz": plan.bandwidth_hz,
                "fs_adc_hz": plan.fs_hz,
                "mode": plan.mode,
                **timing,
                **({"tdm_schedule": schedule} if schedule is not None else {}),
                **(
                    {
                        "receiver_capture": {
                            "start_s": plan.capture_start_s,
                            "samples": plan.capture_samples,
                        }
                    }
                    if plan.capture_start_s is not None
                    else {}
                ),
            },
            {
                "iq_unit": "sqrt(W)" if budget is not None else "normalized",
                "time_delay_s": 0.0,
                "array_model": model,
                "noise_channel_model": "independent_equal_power",
            },
            stage="propagated_iq",
            provenance={"source": "simulation", "backend": context["engine"].actual},
        )


@dataclass(frozen=True)
class NoiseObservation:
    """噪声节点的观测输出和可选独立评估附件；下游仅接收 block。"""

    block: SampledIQBlock
    components: SignalComponents | None = None
    metadata: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class NoiseStage(StatelessStage):
    """复用显式 SNR/热噪声预算；每次采样只产生一次噪声实现。"""

    def describe(self):
        """声明观测输出；评估附件不会传入接收和距离插件。"""
        return {
            **super().describe(),
            "contract": {"input": "propagated_iq", "output": "receiver_iq"},
        }

    def process(self, signal, state, context):
        """用既有随机算法生成噪声，保持旧二维和多通道种子行为。"""
        from .noise import complex_white_noise, indexed_complex_noise
        from .propagation import _receive_components, _validate_receiver
        from .receiver import spatial_correlated_noise

        radar, scene = context["radar"], context["scene"]
        _validate_receiver(
            context.get("link_budget"), context.get("noise"), signal.acquisition["fc_hz"]
        )
        if not signal.validity.all():
            raise ValueError("默认噪声节点需要完整传播窗口；缺样传播请同时提供对应噪声节点")
        if hasattr(radar, "platform"):
            power = radar._noise_power(
                signal.data,
                context.get("noise"),
                scene,
                context.get("link_budget"),
                fs_hz=signal.fs_hz,
                fc_hz=signal.acquisition["fc_hz"],
            )
            noise = (
                indexed_complex_noise(
                    signal.data.shape,
                    power,
                    context.get("noise_seed"),
                    pulse_start=context.get("pulse_start", 0),
                    stream=context["noise_stream"],
                )
                if context.get("noise_stream") is not None
                else complex_white_noise(signal.data.shape, power, context.get("noise_seed"))
            )
            if radar.noise_correlation is not None:
                matrix = np.asarray(radar.noise_correlation, complex)
                if (
                    matrix.shape != (signal.data.shape[0],) * 2
                    or not np.isfinite(matrix).all()
                    or not np.allclose(matrix, matrix.conj().T, rtol=1e-12, atol=0)
                    or not np.allclose(np.diag(matrix), 1)
                ):
                    raise ValueError("noise_correlation 必须匹配通道数且对角为 1")
                if context.get("noise_stream") is None:
                    noise = spatial_correlated_noise(
                        matrix * power,
                        int(np.prod(signal.data.shape[1:])),
                        seed=context.get("noise_seed"),
                    ).reshape(signal.data.shape)
                else:
                    values, vectors = np.linalg.eigh(matrix)
                    if values.min() < -1e-12:
                        raise ValueError("noise_correlation 必须半正定")
                    noise = np.einsum(
                        "ij,jpn->ipn", vectors * np.sqrt(np.maximum(values, 0)), noise
                    )
            unit = "W" if context.get("link_budget") is not None else "normalized"
            part = SignalComponents(
                "rx_baseband", signal.data, noise, signal.data + noise, power, unit
            )
            metadata = {
                "expected_input_noise_power": power,
                "noise_power_unit": unit,
                "random_algorithm": "PCG64-legacy"
                if context.get("noise_stream") is None
                else "Philox-pulse-v1",
            }
        else:
            legacy = signal.data[0] if radar.rx_array is None else signal.data
            part, metadata = _receive_components(
                legacy,
                scene,
                signal.acquisition["fc_hz"],
                signal.fs_hz,
                context.get("link_budget"),
                context.get("noise"),
                context.get("noise_seed"),
                pulse_start=context.get("pulse_start", 0),
                noise_stream=context.get("noise_stream"),
            )
            if part.received.ndim == 2:
                part = replace(
                    part,
                    signal=part.signal[None],
                    noise=part.noise[None],
                    received=part.received[None],
                )
        independent_channels = getattr(radar, "noise_correlation", None) is None
        block = signal.with_data(
            part.received,
            operation="noise",
            stage="receiver_iq",
            statistics={
                "independent_fast_time": True,
                "independent_pulses": True,
                "independent_channels": independent_channels,
                "input_noise_power": metadata["expected_input_noise_power"],
            },
            calibration={
                **signal.calibration,
                "noise_channel_model": "independent_equal_power"
                if independent_channels
                else "specified_correlation_or_gain",
            },
        )
        return NoiseObservation(
            block,
            replace(
                part,
                received=block.data,
                noise_covariance=FastTimeCovariance.white(
                    part.expected_noise_power, block.data.shape[-1]
                ),
            ),
            metadata,
        )


@dataclass(frozen=True)
class MixingStage(StatelessStage):
    """PD 原样通过，FMCW 使用 tx*conj(rx)，显式改变相位约定。"""

    def describe(self):
        """声明理想离散等效混频器，不声称在 IF 采样率下重建 RF。"""
        return {
            **super().describe(),
            "contract": {"input": "receiver_iq", "output": "processing_iq"},
        }

    def process(self, block, state, context):
        """只混频真实观测；本振由绝对时刻评价，空闲区仍为零。"""
        plan = context["transmission"]
        if block.phase_convention != "receive":
            raise ValueError("默认混频器需要 receive 相位输入")
        data = block.data
        if plan.mode == "fmcw":
            tx = plan.evaluate(block.pulse_times_s[:, None] + block.fast_times_s)
            data = tx * np.conj(data)
        return block.with_data(
            data,
            operation="dechirp" if plan.mode == "fmcw" else "pd_baseband",
            stage="processing_iq",
            phase_convention="conjugated" if plan.mode == "fmcw" else "receive",
        )

    def evaluate_components(self, part, before, after, context):
        """独立传播线性/共轭线性分量；不用于生成正常接收输出。"""
        if context["transmission"].mode == "pd":
            return replace(part, received=after.data)
        tx = context["transmission"].evaluate(before.pulse_times_s[:, None] + before.fast_times_s)
        return SignalComponents(
            "dechirped_if",
            tx * np.conj(part.signal),
            tx * np.conj(part.noise),
            after.data,
            part.expected_noise_power * abs(tx) ** 2,
            part.power_unit,
            None
            if part.noise_covariance is None
            else part.noise_covariance.scale(tx, conjugate=True),
            None
            if part.joint_covariance is None
            else part.joint_covariance.scale(tx, conjugate=True),
        )


@dataclass(frozen=True)
class ReceiverStage(StatelessStage):
    """接收 FIR、抽取、通道失配和 ADC；默认是恒等接收机。"""

    chain: ReceiverChain = field(default_factory=ReceiverChain)

    def describe(self):
        """声明接收处理及每窗口零初始状态，未伪装成连续模拟接收机。"""
        return {
            **super().describe(),
            "contract": {"input": "processing_iq", "output": "receiver_samples"},
            "window_state": "zero_initial",
        }

    def process(self, block, state, context):
        """对真实观测直接滤波，按卷积支持传播丢样/启动区掩码。"""
        observed = self.chain.observe(np.where(block.validity, block.data, 0), block.fs_hz)
        length, decimation = len(self.chain.taps), self.chain.decimation
        support = (
            convolve(
                block.validity.astype(np.int64), np.ones((1, 1, length), np.int64), mode="full"
            )[..., : block.data.shape[-1] : decimation]
            == length
        )
        channels = (
            block.channels
            if self.chain.channel_gains is None
            else tuple(replace(c, calibrated=False) for c in block.channels)
        )
        delay = block.calibration["time_delay_s"]
        delay = (
            None
            if delay is None or observed.group_delay_s is None
            else delay + observed.group_delay_s
        )
        return block.with_data(
            observed.received,
            operation="receiver",
            stage="receiver_samples",
            fast_times_s=block.fast_times_s[::decimation],
            fs_hz=observed.fs_hz,
            channels=channels,
            validity=observed.validity & support,
            acquisition={**block.acquisition, "fs_adc_hz": observed.fs_hz},
            calibration={
                **block.calibration,
                "time_delay_s": delay,
                "receiver_delay_s": delay,
                "receiver_linear": observed.linear,
                "noise_channel_model": block.calibration.get("noise_channel_model", "unknown")
                if self.chain.channel_gains is None
                else "specified_correlation_or_gain",
            },
            statistics={
                **block.statistics,
                "independent_fast_time": block.statistics.get("independent_fast_time", False)
                and decimation >= length,
                "receiver_linear": observed.linear,
                "receiver_saturation_fraction": observed.input_saturation_fraction,
            },
        )

    def evaluate_components(self, part, before, after, context):
        """仅在线性接收机下返回独立噪声分量；非线性参考放在独立附件。"""
        if self.chain.adc_bits is not None:
            return None
        covariance = _covariance_input(part, before)
        joint = _joint_input(part, before)
        if covariance is None and joint is None:
            return None
        if self.chain.channel_gains is not None:
            weights = np.asarray(self.chain.channel_gains)[:, None, None]
            covariance = None if covariance is None else covariance.scale(weights)
            joint = None if joint is None else joint.scale(weights)
        covariance = (
            None
            if covariance is None
            else covariance.fir(self.chain.taps).select(
                0, before.data.shape[-1], self.chain.decimation
            )
        )
        joint = (
            None
            if joint is None
            else joint.fir(self.chain.taps).select(0, before.data.shape[-1], self.chain.decimation)
        )
        variance = covariance.variance() if covariance is not None else joint.variance()
        if (
            len(self.chain.taps) == 1
            and self.chain.decimation == 1
            and self.chain.channel_gains is None
            and before.validity.all()
        ):
            variance = part.expected_noise_power * abs(self.chain.taps[0]) ** 2
        return SignalComponents(
            "receiver_samples",
            self.chain._linear(np.where(before.validity, part.signal, 0)),
            self.chain._linear(np.where(before.validity, part.noise, 0)),
            after.data,
            variance,
            part.power_unit,
            covariance,
            joint,
        )


@dataclass(frozen=True)
class MatchedFilterStage(StatelessStage):
    """PD 匹配滤波；支持未归一化和单位目标幅度两种增益约定。"""

    window: str | None = None
    normalization: str = "none"

    def __post_init__(self):
        _window(self.window, 8)
        if self.normalization not in {"none", "unit_response"}:
            raise ValueError("匹配滤波归一化只支持 none 或 unit_response")

    def describe(self):
        """声明输入阶段及 PD 接收相位，避免重复脉压。"""
        return {
            **super().describe(),
            "version": "2",
            "contract": {"input": "receiver_samples", "output": "range_profile"},
            "mode": "pd",
            "phase": "receive",
        }

    def _reference(self, block, context):
        if context["transmission"].mode != "pd" or block.phase_convention != "receive":
            raise ValueError("matched_filter 需要 PD receive 相位的接收样本")
        template = context["transmission"].reference(block.fs_hz)
        gain = (
            float(np.sum(abs(template) ** 2 * _window(self.window, template.size)))
            if self.normalization == "unit_response"
            else 1.0
        )
        if gain <= 0:
            raise ValueError("匹配参考能量为零，无法归一化")
        return template, gain

    def process(self, block, state, context):
        """距离零点扣除模板卷积偏移和已知接收延迟；只有完整覆盖区有效。"""
        template, gain = self._reference(block, context)
        delay = block.calibration["time_delay_s"]
        if delay is None:
            raise ValueError(
                "PD 距离零点需要已知接收群延迟，或使用包含实际接收响应的自定义距离节点"
            )
        data, times = matched_filter(
            np.where(block.validity, block.data, 0),
            template,
            block.fs_hz,
            block.fast_times_s[0] - delay,
            self.window,
        )
        support = convolve(
            block.validity.astype(np.int64), np.ones((1, 1, len(template)), np.int64), mode="full"
        )
        valid = (support == len(template)) & (times >= 0)
        return _range_block(
            block,
            data / gain,
            times * SPEED_OF_LIGHT_MPS / 2,
            valid,
            "matched_filter",
            self.window,
            gain,
            {"template_samples": len(template), "range_zero_delay_s": float(delay)},
        )

    def evaluate_components(self, part, before, after, context):
        """传播完整快时间协方差，保留接收 FIR 与抽取引入的交叉项。"""
        covariance = _covariance_input(part, before)
        joint = _joint_input(part, before)
        if covariance is None and joint is None:
            return None
        template, gain = self._reference(before, context)

        def apply(x):
            return (
                matched_filter(
                    np.where(before.validity, x, 0),
                    template,
                    before.fs_hz,
                    before.fast_times_s[0] - before.calibration["time_delay_s"],
                    self.window,
                )[0]
                / gain
            )

        kernel = np.conj((template * _window(self.window, len(template)))[::-1]) / gain
        covariance = None if covariance is None else covariance.fir(kernel)
        joint = None if joint is None else joint.fir(kernel)
        return SignalComponents(
            "range_compressed",
            apply(part.signal),
            apply(part.noise),
            after.data,
            covariance.variance() if covariance is not None else joint.variance(),
            part.power_unit,
            covariance,
            joint,
        )


@dataclass(frozen=True)
class RangeFFTStage(StatelessStage):
    """FMCW 距离 FFT；实际裁剪窗口决定频率间隔，相位参考时刻显式保留。"""

    window: str | None = "hann"
    normalization: str = "none"

    def __post_init__(self):
        _window(self.window, 8)
        if self.normalization not in {"none", "unit_response"}:
            raise ValueError("距离 FFT 归一化只支持 none 或 unit_response")

    def describe(self):
        """声明共轭 IF 输入，不隐式修改混频相位或速度符号。"""
        return {
            **super().describe(),
            "contract": {"input": "receiver_samples", "output": "range_profile"},
            "mode": "fmcw",
            "phase": "conjugated",
        }

    def _interval(self, block, context):
        if context["transmission"].mode != "fmcw" or block.phase_convention != "conjugated":
            raise ValueError("range_fft 需要 FMCW conjugated IF")
        if block.calibration.get("receiver_time_model") == "continuous":
            # 连续 FIR 仅首次启动不完整，但所有 Chirp 必须使用同一 FFT 门。
            # 固定裁掉启动所需的前缀，而不是由当前传输块的有效掩码决定距离网格。
            start = block.calibration["receiver_startup_samples"]
            valid = np.arange(block.data.shape[-1]) >= start
            if not np.all(block.validity[..., start:]):
                raise ValueError("连续接收的固定 Range FFT 窗内存在无效样本；不能静默改变距离网格")
        else:
            valid = np.all(block.validity, axis=(0, 1))
        indices = np.flatnonzero(valid)
        if len(indices) < 2 or np.any(np.diff(indices) != 1):
            raise ValueError("Range FFT 需要至少两个连续且全部通道/脉冲有效的快时间样本")
        interval = slice(int(indices[0]), int(indices[-1]) + 1)
        gain = (
            float(np.sum(_window(self.window, len(indices))))
            if self.normalization == "unit_response"
            else 1.0
        )
        if gain <= 0:
            raise ValueError("距离窗相干增益为零，无法归一化")
        return interval, gain

    def process(self, block, state, context):
        """裁去启动区，保留输出复数值及当前 fs/斜率对应的距离轴。"""
        interval, gain = self._interval(block, context)
        values, ranges = fmcw_range_fft(
            block.data[..., interval],
            block.fs_hz,
            context["transmission"].slope_hz_per_s,
            self.window,
        )
        return _range_block(
            block,
            values / gain,
            ranges,
            np.ones(values.shape, bool),
            "range_fft",
            self.window,
            gain,
            {
                "fast_reference_start_s": float(block.fast_times_s[interval.start]),
                "range_input_samples": interval.stop - interval.start,
            },
        )

    def evaluate_components(self, part, before, after, context):
        """FFT 输出逐频点方差由完整协方差决定；有色噪声不再使用平坦底噪。"""
        covariance = _covariance_input(part, before)
        joint = _joint_input(part, before)
        if covariance is None and joint is None:
            return None
        interval, gain = self._interval(before, context)

        def apply(x):
            return (
                fmcw_range_fft(
                    x[..., interval],
                    before.fs_hz,
                    context["transmission"].slope_hz_per_s,
                    self.window,
                )[0]
                / gain
            )

        def transform(model):
            return (
                None
                if model is None
                else (
                    model.select(interval.start, interval.stop)
                    .scale(_window(self.window, interval.stop - interval.start) / gain)
                    .fft()
                    .select(0, after.data.shape[-1])
                )
            )

        covariance, joint = transform(covariance), transform(joint)
        return SignalComponents(
            "range_fft",
            apply(part.signal),
            apply(part.noise),
            after.data,
            covariance.variance() if covariance is not None else joint.variance(),
            part.power_unit,
            covariance,
            joint,
        )


def _covariance_input(part, before):
    """评估专用输入模型；未知相关性不能自动降为独立样本。"""
    covariance = part.noise_covariance
    if covariance is None:
        if not before.statistics.get("independent_fast_time", False):
            return None
        covariance = FastTimeCovariance.white(
            part.expected_noise_power,
            before.data.shape[-1],
            independent_pulses=before.statistics.get("independent_pulses", False),
        )
    if covariance.samples != before.data.shape[-1]:
        raise ValueError("噪声协方差与实际快时间轴不一致")
    return covariance if before.validity.all() else covariance.scale(before.validity)


def _joint_input(part, before):
    """独立联合统计与实际有效区同步；缺失样本按真实处理中的零权重传播。"""
    model = part.joint_covariance
    if model is None:
        return None
    if model.shape != before.data.shape:
        raise ValueError("联合统计模型与实际观测形状不一致")
    return model if before.validity.all() else model.scale(before.validity)


def _range_block(before, data, ranges, validity, method, window, gain, extra):
    return RangeProfileBlock(
        data,
        ranges,
        before.pulse_times_s,
        before.channels,
        before.phase_convention,
        before.pulse_coherent,
        before.channel_coherent,
        {**before.acquisition, "range_method": method},
        {
            **before.calibration,
            "range_window": window,
            "range_gain": "unnormalized" if gain == 1 else "unit_response",
            "range_normalization_divisor": gain,
            **extra,
        },
        time_reference=before.time_reference,
        provenance={
            **before.provenance,
            "history": [*before.provenance.get("history", ()), method],
        },
        validity=validity,
    )
