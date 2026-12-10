"""完整仿真的命名顺序链、节点生命周期和兼容结果装配。"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

from .backends import EchoBackend
from .continuous_receiver import ContinuousReceiverStage
from .data import RangeProfileBlock, plain, readonly
from .frontend_data import FrontendCapture, SampledIQBlock, TransmissionPlan, _mode
from .frontend_stages import (
    MatchedFilterStage,
    MixingStage,
    NoiseObservation,
    NoiseStage,
    PropagationStage,
    RangeFFTStage,
    ReceiverStage,
    WaveformStage,
)
from .power import SPEED_OF_LIGHT_MPS
from .processing import (
    _window,
    doppler_fft,
)
from .receiver import ReceiverChain
from .results import SignalComponents, SimulationResult
from .stages import StatelessStage

_CONTRACTS = {
    "waveform": ("radar_config", "transmission_plan"),
    "propagation": ("transmission_plan", "propagated_iq"),
    "noise": ("propagated_iq", "receiver_iq"),
    "mixing": ("receiver_iq", "processing_iq"),
    "receiver": ("processing_iq", "receiver_samples"),
    "range": ("receiver_samples", "range_profile"),
}


@dataclass(frozen=True)
class FrontendFunction(StatelessStage):
    """轻量纯函数前端插件；输入为该命名位置的对象，返回相应协议对象。"""

    fn: object
    position: str

    def describe(self):
        """函数身份和阶段固定在插入位置；纯函数不能依赖隐藏的跨块状态。"""
        before, after = _CONTRACTS[self.position]
        return {
            "implementation": f"{self.fn.__module__}:{self.fn.__qualname__}",
            "version": "1",
            "stateful": False,
            "contract": {"input": before, "output": after},
        }

    def process(self, value, state, context):
        """只把合法阶段输入和只读上下文交给用户函数。"""
        return self.fn(value, context)


@dataclass(frozen=True)
class FrontendPipeline:
    """可共享的前端配置；每次 session 独占节点状态和后端资源。

    默认节点由雷达体制决定。with_step 返回新配置，不修改正在运行的链。
    传播/噪声可以读取场景；混频/接收/距离节点只收到观测和发射参考。
    """

    steps: Mapping = field(default_factory=dict)

    def __post_init__(self):
        """固定命名位置，拒绝不完整的生命周期实现。"""
        normalized = {}
        for name, stage in self.steps.items():
            if name not in _CONTRACTS:
                raise ValueError(f"未知前端步骤 {name}")
            if callable(stage) and not hasattr(stage, "process"):
                stage = FrontendFunction(stage, name)
            if not all(
                callable(getattr(stage, method, None))
                for method in ("describe", "prepare", "process", "finish")
            ):
                raise TypeError(f"前端步骤 {name} 必须实现 describe/prepare/process/finish")
            normalized[name] = stage
        object.__setattr__(self, "steps", MappingProxyType(normalized))

    def with_step(self, name, stage):
        """替换一个步骤，其他默认节点仍按实际雷达和距离窗解析。"""
        return FrontendPipeline({**self.steps, name: stage})

    def describe(self):
        """记录用户覆盖项；运行结果另存完整解析链身份。"""
        return {"frontend_version": 1, "steps": {n: s.describe() for n, s in self.steps.items()}}

    def resolved_steps(self, radar, *, range_window=None, fast_window="hann", **options):
        """形成一次运行的完整命名顺序链。"""
        return {
            "waveform": WaveformStage(),
            "propagation": PropagationStage(),
            "noise": NoiseStage(),
            "mixing": MixingStage(),
            "receiver": ReceiverStage(getattr(radar, "receiver", ReceiverChain())),
            "range": MatchedFilterStage(range_window)
            if _mode(radar) == "pd"
            else RangeFFTStage(fast_window),
            **self.steps,
        }

    def preflight(self, radar, *, streaming=False, **options):
        """计算前检查阶段/体制/分块契约，数据依赖项明确列为待检查。"""
        allowed = {
            "backend",
            "precision",
            "range_window",
            "fast_window",
            "slow_window",
            "link_budget",
            "noise",
            "noise_seed",
            "noise_stream",
            "retain_components",
            "retain_frontend",
        }
        if set(options) - allowed:
            raise ValueError(f"未知前端选项：{sorted(set(options) - allowed)}")
        mode = _mode(radar)
        steps = self.resolved_steps(radar, **options)
        waveform, receiver = steps["waveform"], steps["receiver"]
        if isinstance(waveform, WaveformStage) and (
            waveform.sample_full_period or isinstance(receiver, ContinuousReceiverStage)
        ):
            if (
                waveform.sample_full_period
                and receiver.describe().get("window_state") != "continuous_sample_clock"
            ):
                raise ValueError("全 PRI 采样需要连续接收节点，以在滤波后截取捕获窗口")
            # 内置时钟条件在传播前确认，避免生成巨量数据后才报抽取错误。
            from .frontend_data import _base

            base = _base(radar)
            period = base.pri_s if mode == "pd" else base.chirp_period_s
            samples = int(round(period * base.fs_adc_hz))
            if not np.isclose(samples, period * base.fs_adc_hz, rtol=0, atol=1e-7):
                raise ValueError("连续采样的 PRI 必须位于 ADC 栅格")
            capture_start = base.fast_time_start_s if mode == "pd" else 0.0
            capture_count = (
                base.n_fast_samples
                if mode == "pd"
                else int(np.ceil(base.chirp_duration_s * base.fs_adc_hz))
            )
            coordinate = capture_start * base.fs_adc_hz
            if waveform.sample_full_period and (
                not np.isclose(round(coordinate), coordinate, rtol=0, atol=1e-7)
                or coordinate < 0
                or round(coordinate) + capture_count > samples
            ):
                raise ValueError("连续采样的捕获窗必须位于 PRI 内且起点对齐 ADC 栅格")
            if not waveform.sample_full_period and capture_count != samples:
                raise ValueError("连续接收不能跳过 PRI 空闲区；请启用 sample_full_period")
            if (
                isinstance(receiver, ContinuousReceiverStage)
                and samples % receiver.chain.decimation
            ):
                raise ValueError("连续接收的 PRI 样本数必须能被抽取率整除")
        for name, stage in steps.items():
            description = stage.describe()
            if (
                not description.get("implementation")
                or not description.get("version")
                or not isinstance(description.get("stateful"), bool)
            ):
                raise ValueError(f"前端 {name} 必须声明实现、版本和布尔 stateful 能力")
            before, after = _CONTRACTS[name]
            if description.get("contract") != {"input": before, "output": after}:
                raise ValueError(f"前端 {name} 契约必须为 {before} → {after}")
            if description.get("mode", mode) != mode:
                raise ValueError(f"前端 {name} 不支持当前 {mode} 模式")
            if (
                streaming
                and description.get("stateful", False)
                and not description.get("partition_invariant", False)
            ):
                raise ValueError(f"有状态前端 {name} 必须声明 partition_invariant 才能分块运行")
        if hasattr(radar, "platform") and options.get("backend", "reference") not in {
            "reference",
            "auto",
        }:
            raise ValueError("三维几何前端当前只支持 reference；不能把径向原生核当作几何核")
        return {
            "frontend_version": 1,
            "mode": mode,
            "steps": {name: stage.describe() for name, stage in steps.items()},
            "pending_checks": ["实际采样轴、单位、群延迟及有效区", "节点输出阶段与复数维度"],
        }

    def session(self, radar, scene, *, checkpoint=None, **options):
        """创建独占会话；调用者应使用 with 或在 finally 中 close。"""
        return FrontendSession(self, radar, scene, options, checkpoint=checkpoint)

    def resume(self, capture, **options):
        """从真实观测记录继续；未覆盖节点恢复原配置，不重新传播或生成噪声。"""
        with FrontendResumeSession(capture, self) as session:
            return session.resume(**options)

    def resume_session(self, capture):
        """续算连续观测块；第一块恢复状态，随后 resume(capture=...) 保留状态。

        各块必须连续、采用相同采集语义和前端定义。有状态替换节点只能从
        原采集起点初始化；中途换节点需要由用户先构造有依据的状态。
        """
        return FrontendResumeSession(capture, self, streaming=True)


class FrontendSession:
    """同一次采集跨传输块保留节点状态；退出和失败都结束已准备节点。"""

    def __init__(self, pipeline, radar, scene, options, *, checkpoint=None):
        """先完成整链契约检查，再准备任何有副作用的节点。"""
        self.radar, self.scene, self.options = radar, scene, dict(options)
        self.mode = _mode(radar)
        self.completed_blocks = 0
        self.description = pipeline.preflight(radar, **options)
        self.steps = pipeline.resolved_steps(radar, **options)
        requested = options.get("backend", "reference")
        self.engine = EchoBackend(
            "reference" if hasattr(radar, "platform") else requested,
            precision=options.get("precision", "accurate"),
        )
        if hasattr(radar, "platform") and requested == "auto":
            self.engine.fallbacks.append("三维几何传播使用 numpy-reference")
        self.states, self.closed = {}, False
        snapshots = None
        if checkpoint is not None:
            from .checkpoint import configuration_identity
            from .frontend_stream import _hash_value

            required = {name for name, step in self.steps.items() if step.describe()["stateful"]}
            if (
                type(checkpoint.get("schema_version")) is not int
                or checkpoint["schema_version"] != 1
                or _hash_value(configuration_identity(checkpoint["description"]))
                != _hash_value(configuration_identity(self.description))
                or set(checkpoint["states"]) != required
                or checkpoint["actual_backend"] != self.engine.actual
                or type(checkpoint["completed_blocks"]) is not int
                or checkpoint["completed_blocks"] < 0
            ):
                raise ValueError("前端检查点版本、节点配置、状态或实际后端不匹配")
            snapshots = checkpoint["states"]
            for name in required:
                stage = self.steps[name]
                if not stage.describe().get("checkpoint") or not callable(
                    getattr(stage, "restore", None)
                ):
                    raise ValueError(f"前端 {name} 缺少直接恢复契约")
            self.completed_blocks = checkpoint["completed_blocks"]
        self._prepare_states(snapshots)

    def snapshot(self):
        """保存全部实际采集节点的块后状态，评估分量不进入正常恢复链。"""
        from .checkpoint import configuration_identity

        if self.closed:
            raise RuntimeError("前端会话已经关闭")
        states = {}
        for name, stage in self.steps.items():
            if stage.describe()["stateful"]:
                if not stage.describe().get("checkpoint") or not all(
                    callable(getattr(stage, attr, None)) for attr in ("snapshot", "restore")
                ):
                    raise ValueError(f"前端 {name} 缺少直接恢复契约")
                states[name] = copy.deepcopy(stage.snapshot(self.states[name]))
        return {
            "schema_version": 1,
            "description": configuration_identity(self.description),
            "states": states,
            "completed_blocks": self.completed_blocks,
            "actual_backend": self.engine.actual,
        }

    def _prepare_states(self, snapshots=None):
        try:
            for name, stage in self.steps.items():
                # restore 负责重建自己的资源；避免先 prepare 再覆盖导致资源泄漏。
                self.states[name] = (
                    stage.restore(copy.deepcopy(snapshots[name]))
                    if snapshots is not None and name in snapshots
                    else stage.prepare(self._context(name))
                )
        except BaseException:
            self.close()
            raise

    def _context(self, name, plan=None, pulse_start=0, pulse_count=None):
        context = {
            "mode": self.mode,
            "stage": name,
            "pulse_start": pulse_start,
            "pulse_count": pulse_count,
        }
        if plan is not None:
            context["transmission"] = plan
        if name in {"propagation", "noise"}:
            context.update(radar=self.radar, scene=self.scene, engine=self.engine)
            context.update(
                {
                    k: self.options.get(k)
                    for k in ("link_budget", "noise", "noise_seed", "noise_stream")
                }
            )
        return MappingProxyType(context)

    def __enter__(self):
        """进入已准备的前端会话。"""
        if self.closed:
            raise RuntimeError("前端会话已经关闭")
        return self

    def __exit__(self, exc_type, exc, traceback):
        """按相反顺序释放所有节点。"""
        self.close()

    def close(self):
        """结束节点；一个 finish 失败也不会跳过其他资源释放。"""
        if self.closed:
            return
        self.closed = True
        failures = []
        for name in reversed(self.states):
            try:
                self.steps[name].finish(self.states[name], self._context(name))
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise ExceptionGroup("前端节点释放失败", failures)

    def acquire(
        self,
        *,
        pulse_start=0,
        pulse_count=None,
        process_doppler=False,
        slow_window="hann",
        retain_components=True,
        retain_frontend=False,
    ):
        """生成一个绝对时间切片；任何插件失败都会使当前会话结束。"""
        if self.closed:
            raise RuntimeError("前端会话已经关闭")
        try:
            return self._acquire(
                pulse_start,
                pulse_count,
                process_doppler,
                slow_window,
                retain_components,
                retain_frontend,
            )
        except BaseException:
            self.close()
            raise

    def _acquire(
        self,
        start,
        count,
        process_doppler,
        slow_window,
        retain_components,
        retain_frontend,
        initial=None,
    ):
        plan, value, part = None, self.radar, None
        checkpoints, parts, evaluations, missing, noise_metadata = {}, {}, {}, {}, {}
        captures = {}
        prior_states = self._capture_states() if retain_frontend else {}
        prior_evaluation = (
            {
                name: stage.snapshot_evaluation(self.states[name])
                for name, stage in self.steps.items()
                if callable(getattr(stage, "snapshot_evaluation", None))
            }
            if retain_frontend and retain_components
            else {}
        )
        if initial is not None:
            plan, value, part = initial.transmission, initial.block, initial.components
            checkpoints[initial.boundary] = value
            captures[initial.boundary] = initial
            if part is not None and initial.boundary in {"noise", "mixing"}:
                label = "rx_baseband" if initial.boundary == "noise" else "dechirped_if"
                if initial.boundary == "noise" or plan.mode == "fmcw":
                    parts[label] = replace(part, stage=label, received=value.data)
        for name, stage in self.steps.items():
            context = self._context(name, plan, start, count)
            before = value
            value = stage.process(value, self.states[name], context)
            if name == "waveform":
                if not isinstance(value, TransmissionPlan) or value.mode != _mode(self.radar):
                    raise TypeError("waveform 必须返回与雷达体制一致的 TransmissionPlan")
                plan = value
                continue
            if name == "noise":
                if isinstance(value, NoiseObservation):
                    part, noise_metadata, value = (
                        value.components,
                        dict(value.metadata),
                        value.block,
                    )
                else:
                    part = None
            expected = _CONTRACTS[name][1]
            if name == "range":
                if not isinstance(value, RangeProfileBlock):
                    raise TypeError("range 必须返回 RangeProfileBlock 并更新距离轴与标定")
            elif not isinstance(value, SampledIQBlock) or value.stage != expected:
                raise TypeError(f"{name} 必须返回阶段为 {expected} 的 SampledIQBlock")
            checkpoints[name] = value
            if name in {"mixing", "receiver", "range"} and part is not None:
                # 实际输出已经算完。评估钩子单独运行，不向正常节点暴露分量。
                if name == "receiver" and isinstance(stage, ReceiverStage) and retain_components:
                    reference = stage.chain._adc(
                        stage.chain._linear(np.where(before.validity, part.signal, 0))
                    )
                    # 残差始终相对已经产生的真实输出定义，不重复处理两分量之和。
                    from .receiver import ReceiverOutput

                    evaluations["receiver"] = ReceiverOutput(
                        value.data,
                        readonly(reference),
                        readonly(value.data - reference),
                        value.fs_hz,
                        value.validity,
                        value.calibration["receiver_linear"],
                        value.calibration["receiver_delay_s"],
                        value.statistics["receiver_saturation_fraction"],
                    )
                evaluate_state = getattr(stage, "evaluate_state", None)
                if evaluate_state is not None:
                    part, reference_output = evaluate_state(
                        part, before, value, self.states[name], context
                    )
                    if retain_components and reference_output is not None:
                        evaluations[name] = reference_output
                else:
                    evaluate = getattr(stage, "evaluate_components", None)
                    part = None if evaluate is None else evaluate(part, before, value, context)
            label = {
                "noise": "rx_baseband",
                "mixing": "dechirped_if",
                "range": "range_compressed" if plan.mode == "pd" else "range_fft",
            }.get(name)
            if name == "mixing" and plan.mode == "pd":
                label = None
            if label is not None:
                if part is None:
                    missing[label] = "当前节点未提供适用的解析分量/方差传播；不报告精确 SNR"
                else:
                    if part.received.shape != value.data.shape or not np.allclose(
                        part.received, value.data, equal_nan=True
                    ):
                        raise ValueError(f"{name} 评估附件与实际观测不一致")
                    part = replace(part, stage=label, received=value.data)
                    parts[label] = part
            if retain_frontend and name in {"noise", "mixing", "receiver"}:
                later = list(_CONTRACTS)[list(_CONTRACTS).index(name) + 1 :]
                captures[name] = FrontendCapture(
                    name,
                    value,
                    plan,
                    self.description,
                    {n: s for n, s in prior_states.items() if n in later},
                    part if retain_components else None,
                    start,
                    {n: s for n, s in prior_evaluation.items() if n in later},
                )
        evaluations["_captures"] = captures
        self.completed_blocks += 1
        return self._result(
            plan,
            checkpoints,
            parts,
            evaluations,
            missing,
            noise_metadata,
            process_doppler,
            slow_window,
            retain_components,
            retain_frontend,
        )

    def _capture_states(self):
        """保存本块开始前状态；无恢复契约的节点明确标为不可独立续算。"""
        states = {}
        for name, stage in self.steps.items():
            info = stage.describe()
            if not info["stateful"]:
                continue
            if info.get("checkpoint") and all(
                callable(getattr(stage, m, None)) for m in ("snapshot", "restore")
            ):
                states[name] = {
                    "mode": "snapshot",
                    "value": copy.deepcopy(stage.snapshot(self.states[name])),
                }
            elif self.completed_blocks == 0 and info.get("replay_safe"):
                states[name] = {"mode": "initial"}
            else:
                states[name] = {"mode": "unavailable"}
        return states

    def _result(
        self,
        plan,
        checkpoints,
        parts,
        evaluations,
        missing,
        noise_metadata,
        process_doppler,
        slow_window,
        retain_components,
        retain_frontend,
    ):
        from .radar import _array_metadata, _power_metadata

        block = checkpoints["range"]
        block = replace(block, provenance={**block.provenance, "frontend": self.description})
        checkpoints["range"] = block
        raw, mixed = checkpoints.get("noise"), checkpoints.get("mixing")
        squeeze = (
            self.radar is not None
            and not hasattr(self.radar, "platform")
            and self.radar.rx_array is None
        )

        def legacy(data):
            return data[0] if squeeze else data

        actual = {
            "rx_baseband": None if raw is None else legacy(raw.data),
            "dechirped_if": None if mixed is None else legacy(mixed.data),
            "range_compressed" if plan.mode == "pd" else "range_fft": legacy(block.data),
        }
        rdm = None
        if process_doppler:

            def slow(data):
                return doppler_fft(
                    data,
                    block.pulse_times_s,
                    block.range_axis_m,
                    fc_hz=block.acquisition.get("fc_hz"),
                    phase_convention=block.phase_convention,
                    slow_window=slow_window,
                )

            rdm = slow(legacy(block.data))
            actual["rdm"] = rdm.data
            label = "range_compressed" if plan.mode == "pd" else "range_fft"
            p = parts.get(label)
            joint = None if p is None else p.joint_covariance
            if joint is not None:
                joint = joint.scale(_window(slow_window, block.data.shape[1])[None, :, None]).fft(
                    axis=1, shift=True
                )
            if (
                label in parts
                and parts[label].noise_covariance is not None
                and parts[label].noise_covariance.independent_pulses
            ):
                variance = np.asarray(p.expected_noise_power)
                weights = _window(slow_window, block.data.shape[1]) ** 2
                if variance.ndim < 2:
                    variance = variance * np.sum(weights)
                else:
                    variance = np.sum(variance * weights[:, None], axis=-2, keepdims=True)
            elif joint is not None:
                variance = joint.variance()
            else:
                variance = None
                missing["rdm"] = "距离处理输出缺少解析协方差或未声明脉冲间独立性"
            if variance is not None:
                parts["rdm"] = SignalComponents(
                    "rdm",
                    slow(p.signal).data,
                    slow(p.noise).data,
                    slow(block.data).data,
                    variance,
                    p.power_unit,
                    joint_covariance=joint,
                )
        for name, p in parts.items():
            variance = np.asarray(p.expected_noise_power)
            parts[name] = replace(
                p,
                signal=legacy(p.signal),
                noise=legacy(p.noise),
                received=actual[name],
                expected_noise_power=variance[0] if squeeze and variance.ndim == 3 else variance,
                noise_covariance=p.noise_covariance.without_single_channel()
                if squeeze and p.noise_covariance is not None
                else p.noise_covariance,
            )
        metadata = {
            "fc_hz": plan.fc_hz,
            "bandwidth_hz": plan.bandwidth_hz,
            "precision": self.options.get("precision", "accurate"),
            "effective_precision": "float32_echo_complex128_dsp"
            if self.engine.actual == "wgpu-hybrid"
            else "complex128",
            "echo_backend": self.engine.report(),
            "frontend": self.description,
            "unavailable_snr": missing,
            "iq_unit": block.calibration["iq_unit"],
        }
        if hasattr(self.radar, "platform"):
            metadata.update(
                geometry_model=self.radar.model,
                receiver_linear=block.calibration.get("receiver_linear"),
            )
        elif self.radar is not None:
            metadata.update(_array_metadata(self.radar.rx_array, plan.mode))
            metadata["spatial_phase_conventions"].update(
                {
                    "rx_baseband": raw.phase_convention,
                    "dechirped_if": mixed.phase_convention,
                    "range_compressed"
                    if plan.mode == "pd"
                    else "range_fft": block.phase_convention,
                    "rdm": block.phase_convention,
                }
            )
            if "expected_input_noise_power" in noise_metadata:
                metadata.update(
                    _power_metadata(
                        self.scene,
                        plan.fc_hz,
                        plan.fs_hz,
                        self.options.get("link_budget"),
                        self.options.get("noise"),
                        self.options.get("noise_seed"),
                        noise_metadata,
                    )
                )
        metadata.update(
            {
                k: v
                for k, v in block.acquisition.items()
                if k in {"pri_s", "pulse_width_s", "chirp_period_s", "chirp_duration_s"}
            }
        )
        return SimulationResult(
            plan.mode,
            self.engine.actual,
            block.range_axis_m * 2 / SPEED_OF_LIGHT_MPS
            if plan.mode == "pd"
            else (
                mixed.fast_times_s if mixed is not None else checkpoints["receiver"].fast_times_s
            ),
            block.pulse_times_s,
            rx_baseband=actual["rx_baseband"],
            dechirped_if=actual["dechirped_if"] if plan.mode == "fmcw" else None,
            range_compressed=actual.get("range_compressed"),
            range_fft=actual.get("range_fft"),
            rdm=rdm,
            metadata=metadata,
            components=parts if retain_components else {},
            snr_reports={name: p.snr_report() for name, p in parts.items()},
            input_fast_times_s=None if raw is None else raw.fast_times_s,
            range_profiles=block,
            frontend_captures=MappingProxyType(evaluations.pop("_captures")),
            evaluation=evaluations,
            frontend_checkpoints=MappingProxyType(checkpoints)
            if retain_frontend
            else MappingProxyType({}),
        )


def acquire_frontend(
    radar,
    scene,
    *,
    frontend=None,
    process_doppler=False,
    slow_window="hann",
    retain_components=True,
    retain_frontend=False,
    pulse_start=0,
    pulse_count=None,
    **options,
):
    """有限采集的共同入口；PD/FMCW、径向和几何模型都执行相同节点链。"""
    pipeline = FrontendPipeline() if frontend is None else frontend
    if not isinstance(pipeline, FrontendPipeline):
        raise TypeError("frontend 必须是 FrontendPipeline")
    with pipeline.session(radar, scene, **options) as session:
        return session.acquire(
            pulse_start=pulse_start,
            pulse_count=pulse_count,
            process_doppler=process_doppler,
            slow_window=slow_window,
            retain_components=retain_components,
            retain_frontend=retain_frontend,
        )


def _resume_steps(capture, overrides):
    """只重建明确支持的内置节点；记录中的模块名字不会自动导入执行。"""
    ordered = list(_CONTRACTS)
    names = ordered[ordered.index(capture.boundary) + 1 :]
    registry = {
        f"{c.__module__}:{c.__qualname__}": c
        for c in (
            MixingStage,
            ReceiverStage,
            ContinuousReceiverStage,
            MatchedFilterStage,
            RangeFFTStage,
        )
    }
    steps = {}
    for name in names:
        if name in overrides.steps:
            stage = overrides.steps[name]
        else:
            info = capture.description["steps"][name]
            cls = registry.get(info["implementation"])
            if cls is None:
                raise ValueError(f"续算步骤 {name} 需要用户显式提供兼容插件")
            parameters = plain(info.get("parameters", {}))
            if cls in {ReceiverStage, ContinuousReceiverStage}:
                chain = parameters["chain"]
                for key in ("taps", "channel_gains"):
                    if chain.get(key) is not None:
                        chain[key] = tuple(
                            complex(*v) if isinstance(v, list) else complex(v) for v in chain[key]
                        )
                parameters = {"chain": ReceiverChain(**chain)}
            stage = cls(**parameters)
            if info["version"] != stage.describe()["version"]:
                raise ValueError(f"续算步骤 {name} 需要用户显式提供兼容插件")
        before, after = _CONTRACTS[name]
        info = stage.describe()
        if (
            info.get("contract") != {"input": before, "output": after}
            or info.get("mode", capture.transmission.mode) != capture.transmission.mode
        ):
            raise ValueError(f"续算步骤 {name} 的阶段/体制契约不兼容")
        steps[name] = stage
        if info.get("stateful") and info == plain(capture.description["steps"][name]):
            saved = capture.states.get(name, {"mode": "unavailable"})
            snapshot = (
                saved["mode"] == "snapshot"
                and info.get("checkpoint")
                and callable(getattr(stage, "restore", None))
            )
            initial = saved["mode"] == "initial" and info.get("replay_safe")
            if not (snapshot or initial):
                raise ValueError(f"步骤 {name} 缺少当前块开始前的可恢复状态")
    unused = set(overrides.steps) - set(names)
    if unused:
        raise ValueError(f"已完成步骤不能在续算时重复执行：{sorted(unused)}")
    return steps


def _stream_resume_checks(capture, steps):
    """流式会话需要分块不变性；中途换上游也会使下游旧状态失效。"""
    upstream_changed = False
    for name, stage in steps.items():
        info = stage.describe()
        changed = info != plain(capture.description["steps"][name])
        if info.get("stateful") and not info.get("partition_invariant"):
            raise ValueError(f"流式续算步骤 {name} 必须声明 partition_invariant")
        if info.get("stateful") and capture.pulse_start != 0 and (upstream_changed or changed):
            raise ValueError(f"中途记录不能为替换步骤 {name} 推断缺失的前缀状态")
        upstream_changed |= changed


class FrontendResumeSession(FrontendSession):
    """从保存边界继续剩余节点，复用正常链的执行和结果装配。"""

    def __init__(self, capture, overrides, *, streaming=False):
        """恢复当前块之前的状态；配置变化的节点明确从新状态开始。"""
        if not isinstance(capture, FrontendCapture):
            raise TypeError("前端续算需要 FrontendCapture")
        self.capture = capture
        self.radar = self.scene = None
        self.options = {}
        self.mode = capture.transmission.mode
        self.steps = _resume_steps(capture, overrides)
        self.streaming = streaming
        if streaming:
            from .frontend_stream import builtin_reference_signature, capture_signature

            self.input_signature = capture_signature(capture)
            self.reference_signature = builtin_reference_signature(capture)
            _stream_resume_checks(capture, self.steps)
        self.engine = EchoBackend("reference")
        self.description = plain(capture.description)
        self.description["resumed_from"] = capture.boundary
        self.description["steps"].update({n: s.describe() for n, s in self.steps.items()})
        self.states, self.closed, self.completed_blocks = {}, False, 0
        snapshots = {}
        for name, stage in self.steps.items():
            info = stage.describe()
            if not info["stateful"]:
                continue
            if info != plain(capture.description["steps"][name]):
                self.description.setdefault("reset_states", []).append(name)
            elif capture.states[name]["mode"] == "snapshot":
                snapshots[name] = capture.states[name]["value"]
        self._prepare_states(snapshots)
        try:
            for name, snapshot in capture.evaluation_states.items():
                if name in snapshots and callable(
                    getattr(self.steps[name], "restore_evaluation", None)
                ):
                    self.steps[name].restore_evaluation(self.states[name], snapshot)
        except BaseException:
            self.close()
            raise

    def _context(self, name, plan=None, pulse_start=None, pulse_count=None):
        """准备、处理及释放都保留该记录原有的绝对脉冲索引与参考。"""
        return super()._context(
            name,
            self.capture.transmission if plan is None else plan,
            self.capture.pulse_start if pulse_start is None else pulse_start,
            len(self.capture.block.pulse_times_s) if pulse_count is None else pulse_count,
        )

    def resume(
        self,
        *,
        capture=None,
        process_doppler=False,
        slow_window="hann",
        retain_components=True,
        retain_frontend=True,
    ):
        """处理实际输入；连续会话后续块不重复恢复旧节点状态。"""
        if self.closed or (self.completed_blocks and not self.streaming):
            raise RuntimeError("同一记录续算会话只能处理一次")
        try:
            if self.completed_blocks:
                from .frontend_stream import (
                    builtin_reference_signature,
                    capture_signature,
                    check_next_capture,
                )

                if capture is None:
                    raise ValueError("流式续算下一块必须显式提供 capture")
                check_next_capture(self.capture, capture)
                if (
                    capture_signature(capture) != self.input_signature
                    or builtin_reference_signature(capture) != self.reference_signature
                ):
                    raise ValueError("连续观测的参考、采集语义或前端定义改变")
                self.capture = capture
            elif capture is not None and capture is not self.capture:
                raise ValueError("首块必须是创建会话时的 capture")
            return self._acquire(
                self.capture.pulse_start,
                len(self.capture.block.pulse_times_s),
                process_doppler,
                slow_window,
                retain_components,
                retain_frontend,
                self.capture,
            )
        except BaseException:
            self.close()
            raise
