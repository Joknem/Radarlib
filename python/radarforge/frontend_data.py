"""距离处理之前的观测协议；采样坐标、参考面和真实有效区随 IQ 一起传递。"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from .data import ChannelDescriptor, freeze, readonly


@dataclass(frozen=True, slots=True)
class SampledIQBlock:
    """只读复数观测 (channel,pulse,fast_sample)，不携带纯信号/噪声。

    fast_times_s 是相对每次发射开始的秒制采样时刻，fs_hz 必须与步长一致。
    calibration 中的 time_delay_s 是可解释的接收链常数群延迟；未知时为
    None，距离节点不能擅自把它当成零。statistics 只放有依据的噪声描述。
    """

    data: np.ndarray
    fast_times_s: np.ndarray
    pulse_times_s: np.ndarray
    channels: tuple[ChannelDescriptor, ...]
    fs_hz: float
    phase_convention: str
    acquisition: Mapping
    calibration: Mapping
    stage: str = "receiver_iq"
    validity: np.ndarray | None = None
    statistics: Mapping = field(default_factory=dict)
    provenance: Mapping = field(default_factory=dict)
    time_reference: Mapping = field(default_factory=lambda: {"origin_s": 0.0, "clock": "relative"})
    pulse_coherent: bool = True
    channel_coherent: bool = True

    def __post_init__(self):
        """验证坐标和参考面，避免换步骤后仍沿用旧轴。"""
        data = np.asarray(self.data)
        fast, slow = np.asarray(self.fast_times_s, float), np.asarray(self.pulse_times_s, float)
        if (
            data.ndim != 3
            or 0 in data.shape
            or data.dtype not in (np.dtype("complex64"), np.dtype("complex128"))
        ):
            raise ValueError("前端 IQ 必须为非空 complex64/complex128 (M,P,N)")
        if not np.isfinite(self.fs_hz) or self.fs_hz <= 0:
            raise ValueError("前端采样率必须正有限")
        for axis, size in ((fast, data.shape[2]), (slow, data.shape[1])):
            if axis.shape != (size,) or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError("前端采样坐标必须有限、递增且与数据形状一致")
        if len(fast) > 1 and not np.allclose(np.diff(fast), 1 / self.fs_hz, rtol=1e-8, atol=1e-15):
            raise ValueError("fs_hz 与 fast_times_s 的实际采样间隔不一致")
        channels = tuple(self.channels)
        if (
            len(channels) != data.shape[0]
            or not all(isinstance(c, ChannelDescriptor) for c in channels)
            or len({c.channel_id for c in channels}) != len(channels)
        ):
            raise ValueError("前端通道描述必须与通道轴一一对应")
        valid = np.ones(data.shape, bool) if self.validity is None else np.asarray(self.validity)
        if valid.dtype != bool or valid.shape != data.shape or not np.isfinite(data[valid]).all():
            raise ValueError("前端有效掩码必须同形，有效 IQ 必须有限")
        if self.stage not in {"propagated_iq", "receiver_iq", "processing_iq", "receiver_samples"}:
            raise ValueError("前端阶段无效；已完成距离处理的数据不能重复进入前端")
        if self.phase_convention not in {"receive", "conjugated"}:
            raise ValueError("前端必须声明已知的复数相位约定")
        if not self.calibration.get("iq_unit") or "time_delay_s" not in self.calibration:
            raise ValueError("前端必须声明 IQ 单位和接收延迟参考")
        delay = self.calibration["time_delay_s"]
        if delay is not None and not np.isfinite(delay):
            raise ValueError("接收延迟必须有限或明确未知")
        origin = self.time_reference.get("origin_s")
        if (
            not isinstance(origin, (int, float))
            or not np.isfinite(origin)
            or not self.time_reference.get("clock")
        ):
            raise ValueError("前端需要有限秒制时间原点及 clock 标识")
        if "fs_adc_hz" in self.acquisition and not np.isclose(
            self.acquisition["fs_adc_hz"], self.fs_hz
        ):
            raise ValueError("采集描述的采样率与当前 IQ 采样率不一致")
        if not all(isinstance(v, bool) for v in (self.pulse_coherent, self.channel_coherent)):
            raise ValueError("前端相干状态必须为布尔值")
        for name, value in (
            ("data", data),
            ("fast_times_s", fast),
            ("pulse_times_s", slow),
            ("validity", valid),
        ):
            object.__setattr__(self, name, readonly(value))
        object.__setattr__(self, "channels", channels)
        for name in ("acquisition", "calibration", "statistics", "provenance", "time_reference"):
            object.__setattr__(self, name, freeze(getattr(self, name)))

    def with_data(self, data, *, operation, **changes):
        """生成新观测并记录处理历史；改尺寸时调用者必须同步更新坐标和掩码。"""
        history = [*self.provenance.get("history", ()), operation]
        return replace(
            self, data=data, provenance={**self.provenance, "history": history}, **changes
        )


@dataclass(frozen=True, slots=True)
class TransmissionPlan:
    """发射评价器及本次采样时间表；完整发射序列不随传输分块重新开始。

    waveform.evaluate 使用绝对时间；pulse 用于生成 PD 匹配参考。
    FMCW 距离映射需要显式 slope_hz_per_s。peak_amplitude 是物理功率标定
    所依据的包络峰值声明，自定义波形必须保持该声明真实。
    capture_start_s/capture_samples 成对指定全 PRI 滤波后保留的窗口；
    起点相对每次发射，样本数使用输入 fs_hz，None 表示保留全部输入。
    """

    waveform: object
    pulse: object | None
    mode: str
    fast_times_s: np.ndarray
    pulse_times_s: np.ndarray
    fs_hz: float
    duration_s: float
    period_s: float
    fc_hz: float
    bandwidth_hz: float
    slope_hz_per_s: float | None = None
    peak_amplitude: float = 1.0
    capture_start_s: float | None = None
    capture_samples: int | None = None
    event_times_s: np.ndarray | None = None
    event_tx_indices: np.ndarray | None = None

    def __post_init__(self):
        """检查波形协议与完整的采样参数。"""
        if self.mode not in {"pd", "fmcw"} or not callable(
            getattr(self.waveform, "evaluate", None)
        ):
            raise ValueError("发射计划需要 pd/fmcw 模式及连续时间 evaluate")
        if self.mode == "pd" and not callable(getattr(self.pulse, "evaluate", None)):
            raise ValueError("PD 发射计划必须提供匹配参考脉冲")
        for name in ("fs_hz", "duration_s", "period_s", "fc_hz", "bandwidth_hz"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"发射计划 {name} 必须正有限")
        if (
            self.duration_s > self.period_s
            or not np.isfinite(self.peak_amplitude)
            or self.peak_amplitude < 0
        ):
            raise ValueError("发射时长/周期或峰值幅度无效")
        if self.mode == "fmcw" and (
            self.slope_hz_per_s is None
            or not np.isfinite(self.slope_hz_per_s)
            or self.slope_hz_per_s <= 0
        ):
            raise ValueError("FMCW 默认距离映射需要显式正斜率")
        for name in ("fast_times_s", "pulse_times_s"):
            axis = np.asarray(getattr(self, name), float)
            if (
                axis.ndim != 1
                or not axis.size
                or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)
            ):
                raise ValueError("发射计划采样时刻必须非空、有限且递增")
            object.__setattr__(self, name, readonly(axis))
        if len(self.fast_times_s) > 1 and not np.allclose(
            np.diff(self.fast_times_s), 1 / self.fs_hz, rtol=1e-8, atol=1e-15
        ):
            raise ValueError("发射计划采样率与快时间轴不一致")
        if (self.event_times_s is None) != (self.event_tx_indices is None):
            raise ValueError("非周期事件必须同时提供 event_times_s 和 event_tx_indices")
        if self.event_times_s is not None:
            event_times = np.asarray(self.event_times_s, dtype=float)
            event_indices = np.asarray(self.event_tx_indices)
            if (
                event_times.ndim != 1
                or event_indices.ndim != 1
                or event_times.size != event_indices.size
                or not event_times.size
                or not np.isfinite(event_times).all()
                or event_times[0] < 0
                or np.any(np.diff(event_times) <= 0)
                or event_indices.dtype.kind not in "iu"
                or np.any(event_indices < -1)
                or np.any(np.diff(event_times) < self.duration_s)
            ):
                raise ValueError(
                    "事件时间必须递增且间隔不小于波形持续时间，Tx 索引必须为 -1 或整数"
                )
            object.__setattr__(self, "event_times_s", readonly(event_times))
            object.__setattr__(self, "event_tx_indices", readonly(event_indices.astype(int)))
        if (self.capture_start_s is None) != (self.capture_samples is None):
            raise ValueError("连续采样计划必须同时声明捕获起点与样本数")
        if self.capture_start_s is not None and (
            not np.isfinite(self.capture_start_s)
            or self.capture_start_s < 0
            or isinstance(self.capture_samples, bool)
            or not isinstance(self.capture_samples, int)
            or self.capture_samples < 1
        ):
            raise ValueError("捕获窗口必须为有限非负起点与正整数样本数")

    def evaluate(self, times):
        """转发绝对时间评价，同时供传播核读取显式峰值声明。"""
        values = np.asarray(self.waveform.evaluate(times), complex)
        if values.shape != np.shape(times) or not np.isfinite(values).all():
            raise ValueError("波形评价器必须返回同形有限复包络")
        return values

    def reference(self, fs_hz):
        """在当前接收采样率上评价 PD 匹配参考，不沿用抽取前的模板。"""
        if self.mode != "pd":
            raise ValueError("FMCW 参考由绝对时间本振提供，不使用 PD 匹配模板")
        times = np.arange(int(np.ceil(self.duration_s * fs_hz))) / fs_hz
        samples = np.asarray(self.pulse.evaluate(times[times < self.duration_s]), complex)
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
            raise ValueError("匹配参考必须是非空有限复数序列")
        return readonly(samples)


def _base(radar):
    return getattr(radar, "radar", radar)


@dataclass(frozen=True, slots=True)
class FrontendCapture:
    """距离处理前一个已完成节点的观测、发射参考和可选独立评估。

    boundary 支持 noise/mixing/receiver；不保存 Scene，也不在读取时抽取噪声。
    states 记录下游处理当前块之前的插件状态，不能拿块结束后的状态续算当前块。
    evaluation_states 单独携带可删除的纯分量历史，不进入正常观测记录。
    """

    boundary: str
    block: SampledIQBlock
    transmission: TransmissionPlan
    description: Mapping
    states: Mapping = field(default_factory=dict)
    components: object = None
    pulse_start: int = 0
    evaluation_states: Mapping = field(default_factory=dict)

    def __post_init__(self):
        """核对边界与采集时刻，避免把同形数组当作任意处理阶段。"""
        if (
            type(self.description.get("frontend_version")) is not int
            or self.description["frontend_version"] != 1
        ):
            raise ValueError("不支持的 frontend_version；前端执行约定必须为整数 1")
        expected = {
            "noise": "receiver_iq",
            "mixing": "processing_iq",
            "receiver": "receiver_samples",
        }
        if self.boundary not in expected or self.block.stage != expected[self.boundary]:
            raise ValueError("前端记录边界与观测阶段不一致")
        if not np.array_equal(self.block.pulse_times_s, self.transmission.pulse_times_s):
            raise ValueError("前端记录的脉冲时刻与发射参考不一致")
        if (
            isinstance(self.pulse_start, bool)
            or not isinstance(self.pulse_start, int)
            or self.pulse_start < 0
        ):
            raise ValueError("pulse_start 必须是非负绝对脉冲索引")
        object.__setattr__(self, "description", freeze(self.description))


def _mode(radar):
    from .radar import PulsedLFMRadar

    return "pd" if isinstance(_base(radar), PulsedLFMRadar) else "fmcw"
