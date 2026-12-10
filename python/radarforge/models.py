"""RadarForge 的最小场景和点目标模型。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class PointTarget:
    """固定方位角、零俯仰的径向匀速点散射目标。

    `range_m` 是相对阵元 0 的初始距离，azimuth_deg 从 +x 朝 +y 为正。
    固定方位角只改变阵列空间相位，不引入横向运动。`range_m` 是初始距离，
    `radial_velocity_mps > 0` 表示远离雷达。`complex_scattering` 是归一化
    复散射系数。归一化模式保持旧语义；功率标定模式要求其模长为 1，
    仅保留相位，幅度由 rcs_m2 和雷达方程决定。
    """

    range_m: float
    radial_velocity_mps: float = 0.0
    complex_scattering: complex = 1.0 + 0.0j
    rcs_m2: float | None = None
    azimuth_deg: float = 0.0

    def __post_init__(self) -> None:
        """检查初始距离和散射系数。"""
        if self.range_m <= 0:
            raise ValueError("range_m 必须大于 0")
        if not np.isfinite(self.range_m) or not np.isfinite(self.radial_velocity_mps):
            raise ValueError("目标距离和速度必须是有限数")
        if not np.isfinite(self.complex_scattering):
            raise ValueError("complex_scattering 必须有限")
        if not np.isfinite(self.azimuth_deg) or abs(self.azimuth_deg) > 90:
            raise ValueError("azimuth_deg 必须是 [-90, 90] 内的有限数，单位度")
        if self.rcs_m2 is not None and (not np.isfinite(self.rcs_m2) or self.rcs_m2 < 0):
            raise ValueError("rcs_m2 必须是非负有限数或 None")

    @classmethod
    def from_range_velocity(
        cls,
        range_m: float,
        radial_velocity_mps: float,
        complex_scattering: complex = 1.0 + 0.0j,
        *,
        rcs_m2: float | None = None,
        azimuth_deg: float = 0.0,
    ) -> PointTarget:
        """用距离和径向速度创建点目标，作为教学阶段的便捷构造器。"""
        return cls(range_m, radial_velocity_mps, complex_scattering, rcs_m2, azimuth_deg)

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
