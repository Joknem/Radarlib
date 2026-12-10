"""来源无关的复数距离像协议：样本、物理坐标与采集事实一起传递。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np


def freeze(value):
    """复制并冻结 JSON 元数据，防止算法分支修改共享描述。"""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if isinstance(value, np.generic):
        return freeze(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("元数据中的浮点数必须有限，未知值请使用 None")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"元数据仅支持 JSON 类型，收到 {type(value).__name__}")


def plain(value):
    """将冻结描述转换成可保存的 JSON 值。"""
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [plain(v) for v in value]
    return value


def readonly(value, dtype=None):
    """拥有独立存储的只读数组，避免调用者继续修改原输入。"""
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class ChannelDescriptor:
    """一个空间通道的采集含义；未知坐标不推断为阵列阵元。"""

    channel_id: str
    kind: str = "unknown"
    position_m: tuple[float, float, float] | None = None
    calibrated: bool = False

    def __post_init__(self):
        """检查通道标识与米制三维坐标。"""
        if (
            not isinstance(self.channel_id, str)
            or not self.channel_id
            or self.kind
            not in {
                "unknown",
                "rx",
                "virtual",
                "beam",
                "sum",
                "difference",
            }
        ):
            raise ValueError("通道标识不能为空，kind 必须是已知通道类型")
        if not isinstance(self.calibrated, bool):
            raise ValueError("calibrated 必须是显式布尔状态")
        if self.position_m is not None:
            p = np.asarray(self.position_m, dtype=float)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError("position_m 必须包含三个有限米制坐标")
            object.__setattr__(self, "position_m", tuple(float(v) for v in p))


@dataclass(frozen=True, slots=True)
class RangeProfileBlock:
    """已完成距离处理的实际观测值，固定布局为 (通道, 脉冲, 距离)。

    data 保留 complex64/complex128；距离轴严格递增，时间相对共同参考点。
    validity 标记真实有效观测，缺失数据不能伪装成零回波。相位未知时允许
    保存/显示，但相干处理须拒绝。真值与精确信号/噪声不属于本协议。
    """

    data: np.ndarray
    range_axis_m: np.ndarray
    pulse_times_s: np.ndarray
    channels: tuple[ChannelDescriptor, ...]
    phase_convention: str
    pulse_coherent: bool
    channel_coherent: bool
    acquisition: Mapping[str, Any]
    calibration: Mapping[str, Any]
    time_reference: Mapping[str, Any] = field(
        default_factory=lambda: {"origin_s": 0.0, "clock": "relative"}
    )
    provenance: Mapping[str, Any] = field(default_factory=dict)
    validity: np.ndarray | None = None
    schema_version: int = 1
    stage: str = "complex_range_profile"

    def __post_init__(self):
        """在接入边界验证坐标、dtype、阶段和有效样本。"""
        data = np.asarray(self.data)
        if (
            data.ndim != 3
            or 0 in data.shape
            or data.dtype not in (np.dtype("complex64"), np.dtype("complex128"))
        ):
            raise ValueError("data 必须为非空 complex64/complex128 (M,P,R) 数组")
        if (
            type(self.schema_version) is not int
            or self.schema_version != 1
            or self.stage != "complex_range_profile"
        ):
            raise ValueError("仅接受 schema_version=1 的 complex_range_profile，禁止重复距离处理")
        ranges, times = (
            np.asarray(self.range_axis_m, dtype=float),
            np.asarray(self.pulse_times_s, dtype=float),
        )
        for name, axis, size in (
            ("range_axis_m", ranges, data.shape[2]),
            ("pulse_times_s", times, data.shape[1]),
        ):
            if axis.shape != (size,) or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError(f"{name} 必须长度匹配、有限且严格递增")
        channels = tuple(self.channels)
        if len(channels) != data.shape[0] or not all(
            isinstance(c, ChannelDescriptor) for c in channels
        ):
            raise ValueError("channels 必须与通道轴长度匹配")
        if len({c.channel_id for c in channels}) != len(channels):
            raise ValueError("channel_id 必须唯一")
        if self.phase_convention not in {"receive", "conjugated", "unknown"}:
            raise ValueError("未知 phase_convention")
        if not isinstance(self.pulse_coherent, bool) or not isinstance(self.channel_coherent, bool):
            raise ValueError("相干状态必须显式提供布尔值")
        valid = (
            np.ones(data.shape, dtype=bool) if self.validity is None else np.asarray(self.validity)
        )
        if valid.dtype != bool or valid.shape != data.shape or not np.isfinite(data[valid]).all():
            raise ValueError("validity 必须为同形布尔数组，有效样本必须有限")
        fc = self.acquisition.get("fc_hz")
        if fc is not None and (not np.isscalar(fc) or not np.isfinite(fc) or fc <= 0):
            raise ValueError("fc_hz 必须为正有限数或缺失")
        if self.acquisition.get("range_method") not in {"matched_filter", "range_fft", "external"}:
            raise ValueError("acquisition 必须声明 range_method")
        if not self.calibration.get("iq_unit"):
            raise ValueError("calibration 必须声明 iq_unit，未知物理标定可使用 adc_counts")
        if (
            not isinstance(self.time_reference.get("clock"), str)
            or not self.time_reference["clock"]
            or not np.isscalar(self.time_reference.get("origin_s"))
            or not np.isfinite(self.time_reference["origin_s"])
        ):
            raise ValueError("time_reference 必须声明 clock 和有限 origin_s")
        for boundary, hashes in self.provenance.get("frontend_pulse_records", {}).items():
            if (
                boundary not in {"noise", "mixing", "receiver"}
                or len(hashes) != data.shape[1]
                or any(
                    not isinstance(h, str)
                    or len(h) != 64
                    or any(c not in "0123456789abcdef" for c in h)
                    for h in hashes
                )
            ):
                raise ValueError("前端逐脉冲观测摘要必须与脉冲轴一一对应")
        for name, value in (
            ("data", data),
            ("range_axis_m", ranges),
            ("pulse_times_s", times),
            ("validity", valid),
        ):
            object.__setattr__(self, name, readonly(value))
        object.__setattr__(self, "channels", channels)
        for name in ("acquisition", "calibration", "time_reference", "provenance"):
            object.__setattr__(self, name, freeze(getattr(self, name)))

    def slice_pulses(self, start: int, stop: int) -> RangeProfileBlock:
        """按脉冲切块，保留绝对时间及相同物理描述。"""
        return replace(
            self,
            data=self.data[:, start:stop],
            pulse_times_s=self.pulse_times_s[start:stop],
            validity=self.validity[:, start:stop],
            provenance={
                **self.provenance,
                **(
                    {
                        "frontend_pulse_records": {
                            name: hashes[start:stop]
                            for name, hashes in self.provenance["frontend_pulse_records"].items()
                        }
                    }
                    if "frontend_pulse_records" in self.provenance
                    else {}
                ),
            },
        )

    def with_data(self, data, *, validity=None, operation=None):
        """固定坐标的处理步骤生成新块，并附加处理历史。"""
        history = list(self.provenance.get("history", ()))
        if operation is not None:
            history.append(operation)
        return replace(
            self,
            data=data,
            validity=self.validity if validity is None else validity,
            provenance={**self.provenance, "history": history},
        )
