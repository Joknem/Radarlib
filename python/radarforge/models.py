"""RadarForge 的最小场景和点目标模型。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class PointTarget:
    """一维径向运动的点散射目标。

    第一版把雷达和目标压缩到同一条视线轴上：`range_m` 是初始距离，
    `radial_velocity_mps > 0` 表示远离雷达。`complex_scattering` 是归一化
    复散射系数，暂不包含 RCS 和距离衰减。
    """

    range_m: float
    radial_velocity_mps: float = 0.0
    complex_scattering: complex = 1.0 + 0.0j

    def __post_init__(self) -> None:
        """检查初始距离和散射系数。"""
        if self.range_m <= 0:
            raise ValueError("range_m 必须大于 0")
        if not np.isfinite(self.range_m) or not np.isfinite(self.radial_velocity_mps):
            raise ValueError("目标距离和速度必须是有限数")

    @classmethod
    def from_range_velocity(
        cls,
        range_m: float,
        radial_velocity_mps: float,
        complex_scattering: complex = 1.0 + 0.0j,
    ) -> PointTarget:
        """用距离和径向速度创建点目标，作为教学阶段的便捷构造器。"""
        return cls(range_m, radial_velocity_mps, complex_scattering)

    def range_at(self, t_seconds: float | np.ndarray) -> float | np.ndarray:
        """返回绝对时刻的目标距离，使用匀速模型 `R(t)=R0+v*t`。"""
        times = np.asarray(t_seconds, dtype=np.float64)
        ranges = self.range_m + self.radial_velocity_mps * times
        if np.any(ranges <= 0):
            raise ValueError("目标在给定时间范围内穿过雷达位置，当前模型不支持")
        if times.ndim == 0:
            return float(ranges.item())
        return ranges


@dataclass(frozen=True, slots=True)
class Scene:
    """由零个或多个点目标组成的场景。

    场景只保存物理目标，不保存某一种雷达的采样设置，因此 PD 与 FMCW
    可以共享同一个场景定义。
    """

    targets: tuple[PointTarget, ...]

    def __init__(self, targets: Iterable[PointTarget] = ()) -> None:
        targets_tuple = tuple(targets)
        if not all(isinstance(target, PointTarget) for target in targets_tuple):
            raise TypeError("Scene 只接受 PointTarget")
        object.__setattr__(self, "targets", targets_tuple)
