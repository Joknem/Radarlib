"""来源无关的脉压后处理链；真值和接收分量不进入算法上下文。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import numpy as np

from .association import AngleAssociation
from .candidates import CandidateSelection, CandidateSelector, validate_selection
from .data import RangeProfileBlock, freeze, plain, readonly
from .directions import DirectionAngleEstimator, directional_array_from_channels
from .power import SPEED_OF_LIGHT_MPS
from .processing import ca_cfar_2d, doppler_fft
from .results import AngleMapResult, BartlettResult, CFARResult, RDMResult
from .source_count import SourceCountEstimate
from .spatial import (
    CovarianceResult,
    SampleCovariance,
    SnapshotSelector,
    SpatialAngleEstimator,
    SpatialSnapshots,
    ula_from_channels,
)

BACKEND_STAGE_NAMES = frozenset(
    {
        "calibration",
        "clutter",
        "motion",
        "doppler",
        "detector",
        "candidates",
        "snapshots",
        "covariance",
        "source_count",
        "noise_reference",
        "angle",
        "association",
    }
)


def _array_for_stage(channels, stage):
    """按节点声明选择二维孔径或兼容 ULA，避免由数据来源决定算法。"""
    return (
        directional_array_from_channels
        if stage.describe().get("spatial_dimensions") == 2
        else ula_from_channels
    )(channels)


@runtime_checkable
class Stage(Protocol):
    """用户节点协议；输入输出由命名位置约束，元数据声明实现版本与状态能力。

    ``after_result(state, result, context)`` 是可选生命周期钩子：运行器在本
    CPI 的跟踪结果已经写入 ``ProcessingResult`` 后调用它。节点可以用该钩子
    更新下一 CPI 使用的因果状态，但不能把当前结果重新送回当前 CPI 的处理
    链。需要恢复的节点还应把这部分状态纳入 ``snapshot/restore``。
    """

    def describe(self) -> dict:
        """声明 implementation、version、stateful 及恢复能力和影响结果的参数。"""
        ...

    def prepare(self, context):
        """为一次运行创建独占状态。"""
        ...

    def process(self, value, state, context):
        """消费只读观测，返回该位置约定的数据产品。"""
        ...

    def finish(self, state, context):
        """结束运行并释放节点拥有的资源。"""
        ...


@dataclass(frozen=True, slots=True)
class FunctionStage:
    """纯函数插件；fn(value, context) 的输入输出由插入位置确定。

    名称可为 calibration、clutter、motion、doppler、detector、snapshots、covariance、
    source_count、angle、association、candidates。
    前三者输入输出 RangeProfileBlock；detector 输入复数二维检测通道，
    输出 CFARResult；candidates 输入 CFARResult，输出 CandidateSelection。
    旧 angle 输入空间快拍数组。新 angle 可用
    input_kind="spatial_covariance" 声明消费 CovarianceResult。
    context 只提供采集描述、配置和当前有效区，不包含场景真值。
    """

    fn: Callable
    version: str = "1"
    input_kind: str | None = None
    spatial_dimensions: int = 1

    def __post_init__(self):
        """二维回调须声明空间维度，让运行器提供三维阵元坐标和配对角度。"""
        if type(self.spatial_dimensions) is not int or self.spatial_dimensions not in {1, 2}:
            raise ValueError("spatial_dimensions 必须为 1 或 2")

    def describe(self):
        """用于清单和诊断的插件身份。"""
        result = {
            "implementation": f"{self.fn.__module__}:{self.fn.__qualname__}",
            "version": self.version,
            "stateful": False,
        }
        if self.input_kind is not None:
            result["contract"] = {"input": self.input_kind, "output": "angle_result"}
        if self.spatial_dimensions == 2:
            result["spatial_dimensions"] = 2
        return result

    def prepare(self, context):
        """纯函数无需状态；有状态插件实现相同生命周期并返回独立状态。"""
        return None

    def process(self, value, state, context):
        """运行纯函数，不修改共享输入。"""
        return self.fn(value, context)

    def finish(self, state, context):
        """纯函数没有尾部状态。"""


@dataclass(frozen=True, slots=True)
class ProcessorConfig:
    """后端配置；门限倍数不是目标 Pfa，角度单位为度。

    ``matrix_backend`` 只控制协方差、空间谱和 FFT 等矩阵节点；前端回波
    后端仍由仿真入口的 ``backend`` 参数控制。默认 ``auto`` 会优先选择
    CuPy/CUDA，缺少驱动或设备时回到 NumPy，并把实际路径写入空间结果。
    """

    slow_window: str | None = "hann"
    detector_channel: int = 0
    training_cells: tuple[int, int] = (4, 4)
    guard_cells: tuple[int, int] = (1, 1)
    threshold_scale: float = 5.0
    scan_angles_deg: tuple[float, ...] = tuple(np.linspace(-75, 75, 301))
    max_detections: int = 256
    group_detections: bool = False
    matrix_backend: str = "auto"
    matrix_precision: str = "accurate"

    def __post_init__(self):
        """配置构造时检查类型和范围，避免运行中产生半份结果。"""
        from .processing import _window

        _window(self.slow_window, 8)
        for name in ("detector_channel", "max_detections"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < (1 if name == "max_detections" else 0)
            ):
                raise ValueError(f"{name} 取值无效")
        for name, minimum in (("training_cells", 1), ("guard_cells", 0)):
            values = tuple(getattr(self, name))
            if len(values) != 2 or any(
                isinstance(v, bool) or not isinstance(v, int) or v < minimum for v in values
            ):
                raise ValueError(f"{name} 必须是两个有效整数")
            object.__setattr__(self, name, values)
        if not np.isfinite(self.threshold_scale) or self.threshold_scale <= 0:
            raise ValueError("threshold_scale 必须正有限")
        if self.matrix_backend not in {"auto", "reference", "cpu", "cuda"}:
            raise ValueError("matrix_backend 必须为 auto、reference、cpu 或 cuda")
        if self.matrix_precision not in {"accurate", "balanced"}:
            raise ValueError("matrix_precision 必须为 accurate 或 balanced")
        angles = np.asarray(self.scan_angles_deg)
        if (
            angles.ndim != 1
            or not angles.size
            or not np.isfinite(angles).all()
            or np.any(abs(angles) > 90)
            or np.any(np.diff(angles) <= 0)
        ):
            raise ValueError("scan_angles_deg 必须是 [-90,90] 内递增非空角度")
        object.__setattr__(self, "scan_angles_deg", tuple(float(a) for a in angles))


@dataclass(frozen=True, slots=True)
class Detection:
    """检测点迹；同一单元可有多个空间分量，原单元功率/门限仍保留。

    component_index 指向 azimuth_candidates_deg；component_power 是联合拟合系数
    模方，component_ratio_db 是分量/残差噪声尺度比，不能当作真值 SNR。
    原 power、threshold_power 和 background_ratio_db 始终属于父检测单元。
    """

    doppler_bin: int
    range_bin: int
    range_m: float
    doppler_hz: float
    velocity_mps: float | None
    azimuth_deg: float | None
    power: float
    threshold_power: float
    background_ratio_db: float | None
    angle_method: str | None = None
    azimuth_candidates_deg: tuple[float, ...] = ()
    association_status: str | None = None
    component_index: int | None = None
    component_power: float | None = None
    component_ratio_db: float | None = None
    elevation_deg: float | None = None
    direction_candidates_deg: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """一个 CPI 的共同结果；不含 Scene、纯噪声或真实目标列表。"""

    range_profiles: RangeProfileBlock
    rdm: RDMResult
    detection_power: np.ndarray
    cfar: CFARResult
    detections: tuple[Detection, ...]
    angle_spectra: tuple[BartlettResult | AngleMapResult | None, ...]
    quality_flags: tuple[str, ...]
    history: tuple[str, ...]
    tracks: tuple = ()
    input_block: RangeProfileBlock | None = None
    detection_channels: tuple[int, ...] = (0,)
    candidate_selection: CandidateSelection | None = None
    doppler_implementation: Mapping | None = None


class ProcessorSession:
    """一次运行的步骤状态；不能跨独立任务共享。"""

    def __init__(self, processor, *, resource_plan=None):
        """准备插件状态；部分准备失败时结束已经创建的状态。"""
        self.processor = processor
        processor.preflight()
        self.stages = processor.execution_steps()
        self.context = {"config": processor.config}
        from .cuda_backend import CudaComputeBackend

        # 每个处理会话独占设备上下文和计时，避免两个运行共享可变 CUDA 状态。
        self.matrix_backend = CudaComputeBackend(
            processor.config.matrix_backend,
            precision=processor.config.matrix_precision,
        )
        self.context["matrix_backend"] = self.matrix_backend
        self.resource_plan = resource_plan
        if resource_plan is not None:
            self.context["resource_plan"] = resource_plan
        self.states = {}
        self.closed = False
        try:
            for name, stage in self.stages.items():
                self.states[name] = stage.prepare(dict(self.context))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        """复用已准备的会话；关闭后不能重新进入或继续累积状态。"""
        if self.closed:
            raise ValueError("处理器会话已经关闭")
        return self

    def __exit__(self, exc_type, exc, traceback):
        """正常或异常离开 with 时释放全部已准备节点，不吞掉处理异常。"""
        self.close()

    def close(self):
        """结束插件生命周期，即使一个插件失败也释放其他插件。"""
        if not self.closed:
            self.closed = True
            errors = []
            for name, state in self.states.items():
                try:
                    self.stages[name].finish(state, dict(self.context))
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise RuntimeError("插件结束失败") from errors[0]

    def snapshot(self):
        """只保存显式支持恢复的节点，拒绝丢失隐含状态。"""
        states = {}
        for name, stage in self.stages.items():
            description = stage.describe()
            if description.get("stateful", True):
                if not description.get("checkpoint") or not all(
                    callable(getattr(stage, attr, None)) for attr in ("snapshot", "restore")
                ):
                    raise ValueError(f"步骤 {name} 未声明 checkpoint 能力")
                states[name] = stage.snapshot(self.states[name])
        return {"identity": self.processor.describe(), "states": states}

    def restore(self, saved):
        """身份、版本和参数完全一致时恢复节点状态。"""
        import json

        if json.dumps(saved["identity"], sort_keys=True) != json.dumps(
            self.processor.describe(), sort_keys=True
        ):
            raise ValueError("检查点处理器配置、插件参数或版本不匹配")
        required = {
            name for name, stage in self.stages.items() if stage.describe().get("stateful", True)
        }
        if set(saved["states"]) != required:
            raise ValueError("检查点缺少或多出了有状态节点，不能静默丢弃历史")
        for name, state in saved["states"].items():
            self.states[name] = self.stages[name].restore(state)


@dataclass(frozen=True, slots=True)
class RadarProcessor:
    """统一处理器；共享配置，每次 session 或 process 创建独立可变状态。"""

    config: ProcessorConfig = field(default_factory=ProcessorConfig)
    steps: Mapping = field(default_factory=dict)
    threshold_calibration: Mapping | None = None

    def __post_init__(self):
        """冻结注册表，防止 with_step 影响已启动的任务。"""
        object.__setattr__(self, "steps", MappingProxyType(dict(self.steps)))
        if self.threshold_calibration is not None:
            object.__setattr__(self, "threshold_calibration", freeze(self.threshold_calibration))

    @classmethod
    def from_config(cls, config: Mapping | ProcessorConfig | None = None):
        """从配置字典构建；未知字段由配置类型拒绝。"""
        return cls(
            config if isinstance(config, ProcessorConfig) else ProcessorConfig(**(config or {}))
        )

    def with_step(self, name: str, stage):
        """返回替换命名步骤的新处理器；传入纯函数或完整生命周期插件。"""
        if name not in BACKEND_STAGE_NAMES:
            raise ValueError(f"未知步骤 {name}")
        if callable(stage) and not hasattr(stage, "process"):
            stage = FunctionStage(stage)
        if not all(
            callable(getattr(stage, attr, None))
            for attr in ("describe", "prepare", "process", "finish")
        ):
            raise TypeError("步骤必须提供 describe/prepare/process/finish")
        return replace(self, steps={**self.steps, name: stage})

    def session(self, *, resource_plan=None):
        """创建运行独占的状态会话。"""
        return ProcessorSession(self, resource_plan=resource_plan)

    def execution_steps(self):
        """展开兼容配置；用户节点优先，每个运行获得相同的显式空间链。"""
        from .advanced import CovarianceAngleEstimator

        angle = self.steps.get("angle")
        spatial = (
            angle.spatial_steps()
            if isinstance(angle, CovarianceAngleEstimator)
            else {
                "snapshots": SnapshotSelector(),
                "covariance": SampleCovariance(),
                "angle": SpatialAngleEstimator(),
            }
        )
        explicit = {k: v for k, v in self.steps.items() if k not in spatial}
        for name in spatial:
            if name in self.steps and not (
                name == "angle" and isinstance(angle, CovarianceAngleEstimator)
            ):
                spatial[name] = self.steps[name]
        return {"candidates": CandidateSelector(), **explicit, **spatial}

    def preflight(self, block=None, *, cpi_pulses=None):
        """不执行插件，检查空间节点契约及已知的维度约束。

        未提供数据块时不猜测阵列和标定；返回 pending_checks。自定义选区
        或协方差的输出尺寸在该节点执行后再次验证，静态检查不伪装成已知。
        """
        if self.threshold_calibration is not None:
            from .calibration import check_component_calibration

            check_component_calibration(self)
        stages = self.execution_steps()
        from .adaptive_detection import AdaptiveEnergyDetector

        detector = stages.get("detector")
        if isinstance(detector, AdaptiveEnergyDetector) and block is not None:
            if max(detector.range_indices) >= block.data.shape[2]:
                raise ValueError("自适应检测参考距离索引超过距离轴范围")
            if not block.channel_coherent:
                raise ValueError("自适应能量检测要求已确认的通道相干性")
        if block is not None:
            from .spatial_noise import RangeNoiseReference

            reference = stages.get("noise_reference")
            if (
                isinstance(reference, RangeNoiseReference)
                and max(reference.range_indices) >= block.data.shape[2]
            ):
                raise ValueError("noise_reference.range_indices 超过距离轴范围")
        expected = {
            "candidates": ("cfar_result", "candidate_selection"),
            "snapshots": ("range_profile", "spatial_snapshots"),
            "covariance": ("spatial_snapshots", "spatial_covariance"),
            "angle": ("spatial_covariance", "angle_result"),
        }
        if "doppler" in stages:
            expected["doppler"] = ("range_profile", "rdm")
        if "association" in stages:
            expected["association"] = ("angle_result", "angle_association")
        if "source_count" in stages:
            expected["source_count"] = ("spatial_covariance", "source_count")
        if "noise_reference" in stages:
            expected["noise_reference"] = ("spatial_covariance", "spatial_covariance")
        for name, (input_kind, output_kind) in expected.items():
            contract = stages[name].describe().get("contract")
            if contract is not None and (
                contract.get("input") != input_kind or contract.get("output") != output_kind
            ):
                raise ValueError(f"{name} 节点契约不匹配；需要 {input_kind} → {output_kind}")
        # 旧 angle 回调接收 (M,K) 数组。显式协方差插件不能被它默默忽略。
        if "covariance" in self.steps and not stages["angle"].describe().get("contract"):
            raise ValueError("自定义 covariance 需要声明 spatial_covariance 输入的 angle 节点")
        selector, covariance, angle = (stages[n] for n in ("snapshots", "covariance", "angle"))
        from .spatial_history import HistorySnapshotSelector

        if selector.describe().get("cpi_observer") and not callable(
            getattr(selector, "observe", None)
        ):
            raise ValueError("snapshots 声明 cpi_observer 时必须实现 observe")
        if isinstance(selector, HistorySnapshotSelector):
            from .history_motion import MotionAlignedHistorySelector
            from .spatial_noise import RangeNoiseReference

            reference = stages.get("noise_reference")
            if isinstance(selector, MotionAlignedHistorySelector):
                if "motion" in self.steps:
                    raise ValueError("运动历史不能与前置 motion 同时启用，避免重复坐标补偿")
                if (
                    isinstance(reference, RangeNoiseReference)
                    and reference.guard_bins < selector.interpolation_half_width
                ):
                    raise ValueError("运动历史背景保护半宽必须至少覆盖插值半宽")
            if isinstance(reference, RangeNoiseReference) and not set(
                reference.range_indices
            ) <= set(selector.range_indices):
                raise ValueError("历史 ROI 必须包含 noise_reference 的训练距离索引")
            if block is not None and max(selector.range_indices) >= block.data.shape[2]:
                raise ValueError("历史 ROI 超过距离轴范围")
        if "noise_reference" in stages and not angle.describe().get("contract"):
            raise ValueError("noise_reference 需要消费协方差协议的 angle 节点")
        if isinstance(angle, (SpatialAngleEstimator, DirectionAngleEstimator)):
            if (angle.n_sources == "auto") != ("source_count" in stages):
                raise ValueError("source_count 与 angle.n_sources='auto' 必须同时配置")
        elif "source_count" in stages and not angle.describe().get("contract"):
            raise ValueError("source_count 需要声明 spatial_covariance 输入的 angle 节点")
        if "association" in stages and (
            angle.describe().get("spatial_dimensions", 1)
            != stages["association"].describe().get("spatial_dimensions", 1)
        ):
            raise ValueError("angle 与 association 的空间维度必须匹配，二维候选不能交给一维关联器")
        if (
            isinstance(angle, DirectionAngleEstimator)
            and isinstance(covariance, SampleCovariance)
            and (covariance.forward_backward or covariance.smoothing_elements is not None)
        ):
            raise ValueError("二维测角不能使用一维空间平滑或按通道倒序的前后向平均")
        pending = ["数据块的相干性、阵列、载频、有效区和实际尺寸"] if block is None else []
        if (
            block is None
            and isinstance(covariance, SampleCovariance)
            and isinstance(angle, (SpatialAngleEstimator, DirectionAngleEstimator))
            and angle.algorithm == "mvdr"
            and covariance.diagonal_loading == 0
        ):
            pending.append(
                "MVDR 未设置对角加载；取得观测后须确认有效快拍数不少于协方差孔径，"
                "否则请使用 diagonal_loading"
            )
        from .component_background import ComponentBackground

        background = getattr(stages.get("association"), "background", None)
        if isinstance(background, ComponentBackground):
            if block is not None and max(background.range_indices) >= block.data.shape[2]:
                raise ValueError("分量背景训练索引超过距离轴范围")
            pending.append("分量背景在当前 Doppler 层的训练数量、有效性及条件数")
        if isinstance(selector, SnapshotSelector):
            if selector.planar_smoothing_shape is not None and not isinstance(
                angle, DirectionAngleEstimator
            ):
                raise ValueError("planar_smoothing_shape 需要 direction_angle 二维测角节点")
            pulses = block.data.shape[1] if block is not None else cpi_pulses
            if (
                selector.pulse_indices is not None
                and pulses is not None
                and max(selector.pulse_indices) >= pulses
            ):
                raise ValueError("snapshots.pulse_indices 超过本 CPI 脉冲范围")
            if block is not None:
                from .spatial import _indices

                channels = _indices(
                    selector.channel_indices, block.data.shape[0], "snapshots.channel_indices"
                )
                if isinstance(background, ComponentBackground):
                    background.exchange_indices(tuple(block.channels[i] for i in channels))
                m = len(channels)
                available = (
                    block.channel_coherent
                    and block.acquisition.get("fc_hz") is not None
                    and _array_for_stage(tuple(block.channels[i] for i in channels), angle)
                    is not None
                )
                selected_array = _array_for_stage(tuple(block.channels[i] for i in channels), angle)
                if available and isinstance(angle, DirectionAngleEstimator):
                    selected_array.validate_scan(
                        angle.azimuth_scan_deg, angle.elevation_scan_deg, angle.planar_side
                    )
                effective_m = m
                smoothing_subarrays = 1
                if selector.planar_smoothing_shape is not None and available:
                    grid, _ = selector._planar_grid(tuple(block.channels[i] for i in channels))
                    rows, columns = selector.planar_smoothing_shape
                    if rows > grid.shape[0] or columns > grid.shape[1]:
                        raise ValueError("planar_smoothing_shape 不能超过实际阵列网格")
                    effective_m = rows * columns
                    smoothing_subarrays = (grid.shape[0] - rows + 1) * (grid.shape[1] - columns + 1)
                if (
                    available
                    and isinstance(angle, SpatialAngleEstimator)
                    and angle.algorithm in {"root_music", "esprit"}
                    and selected_array.spacing_m
                    > SPEED_OF_LIGHT_MPS / (2 * block.acquisition["fc_hz"]) * (1 + 1e-12)
                ):
                    raise ValueError("Root-MUSIC/ESPRIT 要求阵元间距不超过半波长")
                if (
                    available
                    and selector.mode == "range_pulses"
                    and "channel_time_offsets_s" in block.acquisition
                ):
                    raise ValueError("snapshots.range_pulses 不接受未同步的 TDM 通道")
                if isinstance(covariance, SampleCovariance):
                    length = covariance.smoothing_elements or effective_m
                    if length > effective_m:
                        raise ValueError("covariance 平滑长度超过选定通道数")
                    from .source_count import SourceCountEstimator

                    count_stage = stages.get("source_count")
                    if available and isinstance(count_stage, SourceCountEstimator):
                        k_count = (
                            (
                                len(selector.pulse_indices)
                                if selector.pulse_indices is not None
                                else pulses
                            )
                            if selector.mode == "range_pulses"
                            else 2 * selector.doppler_radius + 1
                        )
                        if isinstance(selector, HistorySnapshotSelector):
                            k_count *= selector.min_cpis
                        if (
                            count_stage.max_sources is not None
                            and count_stage.max_sources >= length
                        ):
                            raise ValueError("source_count.max_sources 必须小于有效阵元数")
                        if (
                            count_stage.sample_count is not None
                            and count_stage.sample_count > k_count
                        ):
                            raise ValueError("source_count.sample_count 不能超过原始快拍数")
                    if (
                        available
                        and isinstance(angle, (SpatialAngleEstimator, DirectionAngleEstimator))
                        and angle.algorithm != "bartlett"
                        and angle.n_sources != "auto"
                    ):
                        if angle.n_sources >= length:
                            raise ValueError("angle.n_sources 必须小于协方差有效阵元数")
                        k = (
                            (
                                len(selector.pulse_indices)
                                if selector.pulse_indices is not None
                                else pulses
                            )
                            if selector.mode == "range_pulses"
                            else 2 * selector.doppler_radius + 1
                        )
                        if isinstance(selector, HistorySnapshotSelector):
                            k *= selector.min_cpis
                        # 未加载 MVDR 必须先满足满秩条件；否则单元快拍 (M,1)
                        # 会把求逆失败推迟到实际 CPI，用户看不到可操作的配置原因。
                        if (
                            isinstance(angle, (SpatialAngleEstimator, DirectionAngleEstimator))
                            and angle.algorithm == "mvdr"
                            and covariance.diagonal_loading == 0
                            and k < length
                        ):
                            raise ValueError(
                                "MVDR 未设置对角加载时，有效快拍数必须不少于协方差孔径；"
                                "请使用 range_pulses/历史快拍，或配置 diagonal_loading"
                            )
                        rank_bound = min(
                            length,
                            k
                            * (smoothing_subarrays if selector.planar_smoothing_shape else 1)
                            * (effective_m - length + 1)
                            * (2 if covariance.forward_backward else 1),
                        )
                        if angle.n_sources > rank_bound:
                            raise ValueError(
                                "angle 源数超过所选快拍/平滑能够支持的秩；增加有效快拍"
                            )
        else:
            pending.append("用户 snapshots 输出的通道、快拍与关联语义")
        return {
            "spatial_steps": {n: stages[n].describe() for n in expected if n != "candidates"},
            "candidate_step": stages["candidates"].describe(),
            "pending_checks": pending,
        }

    def describe(self):
        """可复现处理身份；第三方节点须在 describe 中包含影响结果的参数。"""
        return {
            "pipeline_version": 2,
            **(
                {"threshold_calibration": plain(self.threshold_calibration)}
                if self.threshold_calibration is not None
                else {}
            ),
            "config": asdict(self.config),
            "steps": {name: stage.describe() for name, stage in self.steps.items()},
            "spatial_steps": {
                name: stage.describe()
                for name, stage in self.execution_steps().items()
                if name
                in {
                    "snapshots",
                    "covariance",
                    "noise_reference",
                    "source_count",
                    "angle",
                    "association",
                }
            },
        }

    def process(self, block: RangeProfileBlock, *, session=None) -> ProcessingResult:
        """处理完整 CPI；独立调用自动准备和释放插件，不读取来源或真值。"""
        if not isinstance(block, RangeProfileBlock):
            raise TypeError("后端仅接受 RangeProfileBlock")
        if self.threshold_calibration is not None:
            from .calibration import check_component_calibration

            check_component_calibration(self, block)
        own = session is None
        session = self.session() if own else session
        if session.closed or session.processor is not self:
            raise ValueError("会话已关闭或不属于本处理器")
        try:
            result = self._process(block, session)
            channels = (
                tuple(range(result.rdm.data.shape[0]))
                if getattr(self.steps.get("detector"), "sum_channels", False)
                or getattr(self.steps.get("detector"), "uses_all_channels", False)
                else (self.config.detector_channel,)
            )
            return replace(result, input_block=block, detection_channels=channels)
        finally:
            if own:
                session.close()

    def after_result(self, session, result: ProcessingResult):
        """在运行器完成可选跟踪后通知插件更新因果状态。

        这是一个窄的生命周期钩子：默认节点没有行为，在线运动先验等插件
        可以只读取已经完成的 `ProcessingResult`，把状态留给**下一** CPI。
        处理器不负责创建跟踪器，也不把 Scene 或仿真真值传给插件。
        """
        if not isinstance(session, ProcessorSession) or session.closed:
            raise ValueError("after_result 需要当前未关闭的 ProcessorSession")
        if not isinstance(result, ProcessingResult):
            raise TypeError("after_result 只接受 ProcessingResult")
        context = {"config": self.config}
        if session.resource_plan is not None:
            context["resource_plan"] = session.resource_plan
        for name, stage in session.stages.items():
            callback = getattr(stage, "after_result", None)
            if callback is not None:
                callback(session.states[name], result, context)

    def _process(self, block, session):
        config = self.config
        history = []

        def execute(name, value, expected, context):
            result = session.stages[name].process(value, session.states[name], context)
            if not isinstance(result, expected):
                names = (
                    "/".join(t.__name__ for t in expected)
                    if isinstance(expected, tuple)
                    else expected.__name__
                )
                raise TypeError(f"{name} 步骤应返回 {names}")
            from .resources import check_stage_resources

            check_stage_resources(name, value, result, session.resource_plan)
            history.append(f"{name}:{session.stages[name].describe()}")
            return result

        for name in ("calibration", "clutter", "motion"):
            if name in self.steps:
                block = execute(name, block, RangeProfileBlock, {"config": config})
        self.preflight(block)
        if not block.pulse_coherent or block.phase_convention == "unknown":
            raise ValueError("Doppler 需要已确认的脉冲相干性及相位约定")
        if config.detector_channel >= block.data.shape[0]:
            raise ValueError("detector_channel 超出接收通道数")
        # 部分缺失的距离单元不参与该 CPI FFT；禁止把缺失观测伪装为零回波。
        valid_ranges = np.all(block.validity, axis=1)
        if not np.all(np.any(block.validity, axis=(0, 2))):
            raise ValueError("CPI 存在整脉冲缺失，普通 FFT 拒绝处理")
        data = np.where(valid_ranges[:, None, :], block.data, 0)
        context = {
            "block": block,
            "config": config,
            "matrix_backend": session.matrix_backend,
            "valid_ranges": readonly(valid_ranges),
        }
        if "doppler" in self.steps:
            rdm = execute("doppler", block, RDMResult, context)
        else:
            rdm = doppler_fft(
                data,
                block.pulse_times_s,
                block.range_axis_m,
                fc_hz=block.acquisition.get("fc_hz"),
                phase_convention=block.phase_convention,
                slow_window=config.slow_window,
                backend=session.matrix_backend,
            )
            history.append("doppler_fft:1")
        if (
            rdm.data.ndim != 3
            or rdm.data.shape[0] != block.data.shape[0]
            or rdm.data.shape[2] != block.data.shape[2]
            or rdm.doppler_axis_hz is None
            or np.asarray(rdm.doppler_axis_hz).shape != (rdm.data.shape[1],)
        ):
            raise ValueError("Doppler 步骤必须返回 (M,D,R) 并提供与 D 匹配的 Hz 坐标")
        if block.acquisition.get("tdm_motion_compensation", False):
            from .mimo import compensate_tdm_rdm

            rdm = compensate_tdm_rdm(rdm, block)
            history.append("tdm_doppler_phase_compensation:1")
        valid = np.broadcast_to(valid_ranges[config.detector_channel], rdm.data.shape[1:])
        observed = readonly(rdm.data[config.detector_channel])
        context["validity"] = readonly(valid)
        context["rdm"] = rdm
        context["doppler_implementation"] = (
            session.stages["doppler"].describe()
            if "doppler" in session.stages
            else {"implementation": "doppler_fft", "window": config.slow_window}
        )
        if "detector" in self.steps:
            cfar = execute("detector", observed, CFARResult, context)
        else:
            cfar = ca_cfar_2d(
                observed,
                config.training_cells,
                config.guard_cells,
                config.threshold_scale,
                validity=valid,
            )
            history.append("ca_cfar_2d:2")
        if (
            cfar.detections.shape != observed.shape
            or cfar.threshold_power.shape != observed.shape
            or cfar.detections.dtype != bool
        ):
            raise ValueError("detector 返回的检测和阈值必须与 RDM 检测平面同形")
        if np.any(cfar.detections & ~valid):
            raise ValueError("detector 在无效单元生成了检测")
        power = (
            abs(observed) ** 2 if cfar.statistic_power is None else np.asarray(cfar.statistic_power)
        )
        if power.shape != observed.shape or not np.isfinite(power).all() or np.any(power < 0):
            raise ValueError("检测统计量必须为同形非负有限功率")
        # 旧检测器只返回门限时，其已知显式倍数足以恢复背景；用户检测器须自己提供。
        candidate_background = cfar.background_power
        if candidate_background is None and "detector" not in self.steps:
            candidate_background = np.where(
                np.isfinite(cfar.threshold_power), cfar.threshold_power / config.threshold_scale, 0
            )
        selection = execute(
            "candidates",
            CFARResult(
                readonly(cfar.detections),
                readonly(cfar.threshold_power),
                readonly(power),
                None if candidate_background is None else readonly(candidate_background),
                cfar.background_model,
                freeze(cfar.metadata),
            ),
            CandidateSelection,
            {**context, "detection_power": readonly(power)},
        )
        validate_selection(selection, cfar.detections, config.max_detections)
        candidates = selection.indices
        flags = []
        if cfar.metadata and cfar.metadata.get("statistic") == "adaptive_energy":
            flags.append(cfar.metadata["notice"])
            unavailable = (
                cfar.metadata["insufficient_cells"] + cfar.metadata["ill_conditioned_cells"]
            )
            if unavailable:
                flags.append(f"自适应检测有 {unavailable} 个单元因参考不足或病态矩阵不可用")
        if selection.truncated_count:
            metric = "功率" if selection.metric == "power" else selection.metric
            flags.append(f"检测记录按{metric}截断；完整检测掩码仍保留")
        selector = session.stages["snapshots"]
        angle_stage = session.stages["angle"]
        selected_channels = (
            selector.channel_indices
            if isinstance(selector, SnapshotSelector) and selector.channel_indices is not None
            else tuple(range(len(block.channels)))
        )
        array = (
            _array_for_stage(tuple(block.channels[i] for i in selected_channels), angle_stage)
            if block.channel_coherent
            else None
        )
        fc = block.acquisition.get("fc_hz")
        if array is None or fc is None:
            flags.append("阵列几何、通道标定或载频不足，方位估计缺失")
        elif hasattr(array, "spacing_m") and array.spacing_m > SPEED_OF_LIGHT_MPS / (2 * fc) * (
            1 + 1e-12
        ):
            flags.append("阵元间距超过半波长，扫描角度可能存在栅瓣歧义")
        if array is not None and angle_stage.describe().get("spatial_dimensions") == 2:
            flags.append("二维角度位于通道坐标系，采用远场窄带模型；网格检查不保证排除全部栅瓣")
            if array.rank == 2:
                flags.append("平面阵列前后镜像由配置的半空间先验排除；观测本身不能区分两侧")
        if array is not None and fc is not None and selector.describe().get("cpi_observer"):
            from .spatial_history import SpatialHistoryWindow

            window = selector.observe(block, session.states["snapshots"], context)
            if not isinstance(window, SpatialHistoryWindow):
                raise TypeError("snapshots.observe 必须返回只读 SpatialHistoryWindow")
            context["spatial_history"] = window
            history.append(f"snapshots.observe:{selector.describe()}")
            if len(window.frames) > 1:
                flags.append("跨 CPI 空间统计假设窗口内方向与背景稳定；列数不是独立样本数")
            if window.transition not in {"continuous", "initial"}:
                flags.append(f"空间历史已重置：{window.transition}")
        records, spectra = [], []
        for d, r in candidates:
            spectrum, angle = None, None
            elevation = None
            direction_candidates = ()
            association = None
            association_status = None
            angle_candidates = ()
            selected_valid = block.validity[np.asarray(selected_channels), :, r]
            if (
                isinstance(selector, SnapshotSelector)
                and selector.mode == "range_pulses"
                and selector.pulse_indices is not None
            ):
                selected_valid = selected_valid[:, selector.pulse_indices]
            if array is not None and fc is not None and selected_valid.all():
                angle_context = {
                    **context,
                    "array": array,
                    "doppler_bin": int(d),
                    "range_bin": int(r),
                    "fc_hz": fc,
                    "phase_convention": block.phase_convention,
                    # 历史选择器可用当前 RDM 的径向速度门区分多个运动先验；
                    # 缺少载频或速度轴时保留 None，不猜测速度符号。
                    "velocity_mps": (
                        None if rdm.velocity_axis_mps is None else float(rdm.velocity_axis_mps[d])
                    ),
                    "scan_angles_deg": np.asarray(config.scan_angles_deg),
                    "doppler_implementation": session.stages["doppler"].describe()
                    if "doppler" in session.stages
                    else {"implementation": "doppler_fft", "window": config.slow_window},
                }
                from .spatial_history import SpatialSnapshotsUnavailable

                try:
                    snapshots = execute("snapshots", block, SpatialSnapshots, angle_context)
                    selected_array = _array_for_stage(snapshots.channels, angle_stage)
                    if selected_array is None:
                        raise ValueError("angle 需要 snapshots 输出已标定且满足节点要求的阵列")
                    derived_channels = bool(
                        session.stages["snapshots"].describe().get("derived_channels", False)
                    )
                    if (
                        (
                            not derived_channels
                            and any(c not in block.channels for c in snapshots.channels)
                        )
                        or snapshots.phase_convention != block.phase_convention
                        or snapshots.fc_hz != fc
                        or snapshots.iq_unit != block.calibration["iq_unit"]
                    ):
                        raise ValueError("snapshots 不能静默改变载频、相位约定或 IQ 单位")
                    angle_context.update(array=selected_array, snapshots=snapshots)
                    covariance = execute("covariance", snapshots, CovarianceResult, angle_context)
                    if (
                        covariance.n_snapshots != snapshots.data.shape[1]
                        or covariance.effective_elements > snapshots.data.shape[0]
                    ):
                        raise ValueError("covariance 的快拍数或空间孔径与 snapshots 不一致")
                    angle_context["covariance"] = covariance
                    reference_failure = None
                    if "noise_reference" in session.stages:
                        from .spatial_noise import NoiseReferenceUnavailable

                        try:
                            referenced = execute(
                                "noise_reference", covariance, CovarianceResult, angle_context
                            )
                        except NoiseReferenceUnavailable as error:
                            reference_failure = {
                                "status": error.status,
                                "message": str(error),
                                "metadata": error.metadata,
                            }
                            history.append(f"noise_reference:unavailable:{reference_failure}")
                            message = f"空间噪声参考不可用：{error.status}；对应检测保留，方位缺失"
                            if message not in flags:
                                flags.append(message)
                        else:
                            if (
                                referenced.noise_matrix is None
                                or not np.array_equal(referenced.matrix, covariance.matrix)
                                or referenced.n_snapshots != covariance.n_snapshots
                                or referenced.effective_elements != covariance.effective_elements
                                or referenced.loading != covariance.loading
                            ):
                                raise ValueError(
                                    "noise_reference 必须附加背景矩阵并保留原观测协方差"
                                )
                            covariance = referenced
                            angle_context["covariance"] = covariance
                            screening = covariance.noise_metadata.get("screening")
                            if screening and screening.get("status") == "trimmed":
                                message = "空间背景已剔除不一致训练格；剩余区域是否同背景需独立验证"
                                if message not in flags:
                                    flags.append(message)
                    count = None
                    if "source_count" in session.stages and reference_failure is None:
                        angle_context["preprocessing_steps"] = tuple(
                            n for n in ("calibration", "clutter", "motion") if n in self.steps
                        )
                        count = execute(
                            "source_count", covariance, SourceCountEstimate, angle_context
                        )
                        if (
                            count.n_samples != covariance.n_snapshots
                            or len(count.eigenvalues) != covariance.effective_elements
                        ):
                            raise ValueError("source_count 返回的样本数或孔径与协方差不一致")
                        angle_context["source_count"] = count
                        messages = []
                        if count.status != "estimated" or count.n_sources == 0:
                            messages.append(f"源数估计：{count.status}，阶数={count.n_sources}")
                        if count.warnings:
                            messages.append("源数准则作为模型外诊断；请查看 source_count.warnings")
                        for message in messages:
                            if message not in flags:
                                flags.append(message)
                    angle_stage = session.stages["angle"]
                    value = covariance if angle_stage.describe().get("contract") else snapshots.data
                    if reference_failure is None:
                        spectrum = execute(
                            "angle", value, (BartlettResult, AngleMapResult), angle_context
                        )
                        if isinstance(spectrum, AngleMapResult) != (
                            angle_stage.describe().get("spatial_dimensions") == 2
                        ):
                            raise ValueError("angle 返回结果的空间维度与节点声明不一致")
                    else:
                        spectrum = BartlettResult(
                            np.array([]),
                            np.array([]),
                            snapshots.data.shape[1],
                            snapshots.phase_convention,
                            "spatial_unavailable",
                            "angles",
                            np.array([]),
                        )
                    if (
                        spectrum.n_snapshots != snapshots.data.shape[1]
                        or spectrum.phase_convention != snapshots.phase_convention
                    ):
                        raise ValueError("angle 返回的快拍数或相位约定与输入不一致")
                    spectrum = replace(
                        spectrum,
                        snapshot_scope=snapshots.scope,
                        spatial_metadata={
                            **spectrum.spatial_metadata,
                            "snapshots": snapshots.describe(),
                            "covariance": {
                                **covariance.describe(),
                                **(
                                    {"noise_reference": reference_failure}
                                    if reference_failure
                                    else {}
                                ),
                            },
                            **({"source_count": count.describe()} if count is not None else {}),
                        },
                    )
                    if isinstance(spectrum, AngleMapResult):
                        direction_candidates = tuple(
                            tuple(float(v) for v in pair)
                            for pair in spectrum.estimated_directions_deg
                        )
                        angle_candidates = tuple(pair[0] for pair in direction_candidates)
                        if len(direction_candidates) == 1 and not spectrum.spatial_metadata.get(
                            "aliased_candidate_indices"
                        ):
                            angle, elevation = direction_candidates[0]
                        elif spectrum.spatial_metadata.get("aliased_candidate_indices"):
                            flags.append("二维候选在扫描网格内存在等价阵列响应，不能输出唯一方向")
                    elif spectrum.estimated_angles_deg is not None:
                        angle_candidates = tuple(float(a) for a in spectrum.estimated_angles_deg)
                        angle = angle_candidates[0] if len(angle_candidates) == 1 else None
                    elif np.any(spectrum.power > 0):
                        angle = float(spectrum.scan_angles_deg[np.argmax(spectrum.power)])
                    if "association" in session.stages and reference_failure is None:
                        if not angle_candidates and angle is not None:
                            angle_candidates = (angle,)
                        angle_context["angle_candidates_deg"] = angle_candidates
                        association = execute(
                            "association", spectrum, AngleAssociation, angle_context
                        )
                        if association.candidate_angles_deg != angle_candidates:
                            raise ValueError("association 只能关联上游候选，不能静默替换测角结果")
                        if isinstance(
                            spectrum, AngleMapResult
                        ) and association.candidate_elevations_deg != tuple(
                            pair[1] for pair in direction_candidates
                        ):
                            raise ValueError("二维 association 必须保留上游方位／俯仰配对")
                        angle, association_status = association.azimuth_deg, association.status
                        elevation = association.elevation_deg
                        spectrum = replace(
                            spectrum,
                            spatial_metadata={
                                **spectrum.spatial_metadata,
                                "association": {
                                    **association.describe(),
                                    "doppler_bin": int(d),
                                    "range_bin": int(r),
                                    "doppler_hz": float(rdm.doppler_axis_hz[d]),
                                    "channels": [c.channel_id for c in snapshots.channels],
                                    "node": session.stages["association"].describe(),
                                },
                            },
                        )
                        if association_status not in {"associated", "resolved_multiple"}:
                            message = f"角度—Doppler 关联未确定：{association_status}"
                            if message not in flags:
                                flags.append(message)
                    elif not snapshots.doppler_associated:
                        if not angle_candidates and angle is not None:
                            angle_candidates = (angle,)
                        angle = None
                        elevation = None
                        message = "选区角度候选未绑定单个 Doppler 目标"
                        if message not in flags:
                            flags.append(message)
                except SpatialSnapshotsUnavailable as error:
                    spectrum = BartlettResult(
                        np.array([]),
                        np.array([]),
                        0,
                        block.phase_convention,
                        "spatial_unavailable",
                        "angles",
                        np.array([]),
                        snapshot_scope="history_unavailable",
                        spatial_metadata={
                            "snapshots": {
                                "status": error.status,
                                "message": str(error),
                                "selection": {"history": error.metadata},
                            }
                        },
                    )
                    message = f"空间快拍不可用：{error.status}；检测保留，方位缺失"
                    if message not in flags:
                        flags.append(message)
                    history.append(f"snapshots:unavailable:{error.status}")
            background = (
                cfar.threshold_power[d, r] / config.threshold_scale
                if "detector" not in self.steps
                else None
            )
            if cfar.background_power is not None:
                background = cfar.background_power[d, r]
            ratio = (
                float(10 * np.log10(power[d, r] / background))
                if background is not None and background > 0 and power[d, r] > 0
                else None
            )
            record = Detection(
                int(d),
                int(r),
                float(rdm.range_axis_m[r]),
                float(rdm.doppler_axis_hz[d]),
                None if rdm.velocity_axis_mps is None else float(rdm.velocity_axis_mps[d]),
                angle,
                float(power[d, r]),
                float(cfar.threshold_power[d, r]),
                ratio,
                None if spectrum is None else spectrum.method,
                angle_candidates,
                association_status,
                elevation_deg=elevation,
                direction_candidates_deg=direction_candidates,
            )
            if association is not None and association.component_indices:
                for index in association.component_indices:
                    records.append(
                        replace(
                            record,
                            azimuth_deg=angle_candidates[index],
                            elevation_deg=None
                            if association.candidate_elevations_deg is None
                            else association.candidate_elevations_deg[index],
                            component_index=index,
                            component_power=association.coefficient_power[index],
                            component_ratio_db=association.component_ratio_db[index],
                        )
                    )
                    spectra.append(spectrum)
                message = "空间分量功率来自联合拟合；分量残差比不是 SNR 或关联概率"
                if message not in flags:
                    flags.append(message)
            else:
                records.append(record)
                spectra.append(spectrum)
        if self.threshold_calibration is not None:
            receipt = plain(self.threshold_calibration)
            stats = receipt["statistics"]
            history.append(f"threshold_calibration:{receipt}")
            flags.append(
                f"分量门限已离线标定：声明场景内每独立 CPI 额外赋角率目标 "
                f"{stats['event_probability']:.2%}，标定置信水平 {stats['confidence']:.2%}；"
                "这不是 CFAR 单元 Pfa，背景分布适用性需核查标定报告"
            )
        frozen_rdm = RDMResult(
            readonly(rdm.data),
            readonly(rdm.range_axis_m),
            None if rdm.velocity_axis_mps is None else readonly(rdm.velocity_axis_mps),
            readonly(rdm.doppler_axis_hz),
        )
        return ProcessingResult(
            block,
            frozen_rdm,
            readonly(power),
            CFARResult(
                readonly(cfar.detections),
                readonly(cfar.threshold_power),
                None if cfar.statistic_power is None else readonly(cfar.statistic_power),
                None if cfar.background_power is None else readonly(cfar.background_power),
                cfar.background_model,
                freeze(cfar.metadata),
            ),
            tuple(records),
            tuple(spectra),
            tuple(flags),
            tuple(history),
            candidate_selection=selection,
            doppler_implementation=freeze(context["doppler_implementation"]),
        )


def _ula_from_block(block):
    """只对已标定、同时相干的 +y ULA 启用内置测角。"""
    return ula_from_channels(block.channels) if block.channel_coherent else None
