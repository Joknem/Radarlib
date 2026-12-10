"""从实际点迹或航迹拟合可审计的三维匀速运动先验。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .geometry import LinearTrajectory


class MotionPriorUnavailable(ValueError):
    """观测不足、退化或残差过大，不能安全生成运动先验。"""


@dataclass(frozen=True, slots=True)
class OnlineMotionPriorConfig:
    """在线因果先验的有界拟合配置。

    配置只描述质量门和保留窗口，不保存任何运行状态。状态由
    `MotionAlignedHistorySelector` 的独占 session 持有，并在检查点中显式保存。
    `max_track_age_s` 使用输入观测的绝对时间，避免传输块大小改变航迹淘汰。
    """

    min_samples: int = 4
    max_position_rmse_m: float = 30.0
    max_history: int = 12
    max_track_age_s: float = 1.0

    def __post_init__(self):
        """拒绝无法拟合或无限增长的在线状态配置。"""
        if (
            type(self.min_samples) is not int
            or self.min_samples < 3
            or type(self.max_history) is not int
            or self.max_history < self.min_samples
            or not np.isfinite(self.max_position_rmse_m)
            or self.max_position_rmse_m < 0
            or not np.isfinite(self.max_track_age_s)
            or self.max_track_age_s <= 0
        ):
            raise ValueError("在线运动先验配置必须提供有限质量门和有界历史")

    def describe(self):
        """返回不含运行状态的配置快照。"""
        return {
            "min_samples": self.min_samples,
            "max_position_rmse_m": self.max_position_rmse_m,
            "max_history": self.max_history,
            "max_track_age_s": self.max_track_age_s,
        }


@dataclass(frozen=True, slots=True)
class MotionPriorSelection:
    """一次检测单元选中的航迹先验及候选差异。"""

    track_id: int
    estimate: MotionPriorEstimate
    candidates: tuple[dict, ...]
    range_error_m: float
    radial_velocity_error_mps: float | None

    def describe(self):
        """返回选择证据，保留未选候选的距离/速度误差。"""
        return {
            "status": "selected",
            "track_id": self.track_id,
            "range_error_m": self.range_error_m,
            "radial_velocity_error_mps": self.radial_velocity_error_mps,
            "candidates": [dict(item) for item in self.candidates],
            "prior": self.estimate.describe(),
        }


@dataclass(frozen=True, slots=True)
class DetectionObservation:
    """一个已关联点迹的球坐标观测。

    `range_m` 为斜距，方位角从 +x 朝 +y 为正，俯仰角从水平面向 +z 为正。
    时间必须使用输入距离像的绝对或相对共同时间轴，单位为秒；估计器不会
    根据 CPI 序号猜时间，也不会读取仿真场景真值。
    """

    time_s: float
    range_m: float
    azimuth_deg: float
    elevation_deg: float = 0.0

    def __post_init__(self):
        """在球坐标边界拒绝无效距离、时间和角度。"""
        values = np.asarray(
            [self.time_s, self.range_m, self.azimuth_deg, self.elevation_deg], float
        )
        if not np.isfinite(values).all():
            raise ValueError("检测量测必须全部为有限数")
        if self.range_m <= 0 or abs(self.azimuth_deg) > 90 or abs(self.elevation_deg) >= 90:
            raise ValueError("检测量测的距离或角度超出可见范围")

    def position_m(self):
        """把斜距、方位和俯仰转换为阵列固定坐标系中的米制位置。"""
        azimuth, elevation = np.deg2rad([self.azimuth_deg, self.elevation_deg])
        horizontal = self.range_m * np.cos(elevation)
        return np.array(
            [
                horizontal * np.cos(azimuth),
                horizontal * np.sin(azimuth),
                self.range_m * np.sin(elevation),
            ],
            dtype=float,
        )


@dataclass(frozen=True, slots=True)
class MotionPriorEstimate:
    """由实际观测拟合的匀速先验及其诊断。

    `position_rmse_m` 是拟合残差的空间均方根，不是目标定位置信半径；
    `condition_number` 描述时间采样对匀速拟合的数值条件。只有 `status` 为
    ``usable`` 时，才允许交给运动历史选择器。所有诊断均可保存和复盘。
    """

    trajectory: LinearTrajectory
    reference_time_s: float
    sample_count: int
    position_rmse_m: float
    residual_std_m: tuple[float, float, float]
    condition_number: float
    source: str = "observations"
    track_id: int | None = None
    status: str = "usable"

    def __post_init__(self):
        """校验拟合产物，避免把 NaN 或负样本数传入后端。"""
        if (
            not isinstance(self.trajectory, LinearTrajectory)
            or self.status not in {"usable"}
            or type(self.sample_count) is not int
            or self.sample_count < 2
            or not np.isfinite(
                [self.reference_time_s, self.position_rmse_m, self.condition_number]
            ).all()
            or self.position_rmse_m < 0
            or self.condition_number < 1
            or len(self.residual_std_m) != 3
            or not np.isfinite(self.residual_std_m).all()
            or np.any(np.asarray(self.residual_std_m) < 0)
            or not isinstance(self.source, str)
            or not self.source
            or (self.track_id is not None and type(self.track_id) is not int)
        ):
            raise ValueError("运动先验拟合诊断无效")

    def describe(self):
        """返回可写入配置快照和结果元数据的纯 JSON 诊断。"""
        return {
            "status": self.status,
            "source": self.source,
            "track_id": self.track_id,
            "reference_time_s": self.reference_time_s,
            "sample_count": self.sample_count,
            "position_rmse_m": self.position_rmse_m,
            "residual_std_m": list(self.residual_std_m),
            "condition_number": self.condition_number,
            "trajectory": {
                "position_m": list(self.trajectory.position_m),
                "velocity_mps": list(self.trajectory.velocity_mps),
                "acceleration_mps2": list(self.trajectory.acceleration_mps2),
            },
        }


@dataclass(frozen=True, slots=True)
class MotionPriorBank:
    """多个确认航迹先验的只读注册表。

    选择只使用当前检测单元的距离和可选径向速度，不使用角度真值或目标
    标识。若门内有多个候选，必须由上游缩小门或显式分支处理，不能按字典
    顺序静默选一个。
    """

    estimates: Mapping[int, MotionPriorEstimate] | Sequence[tuple[int, MotionPriorEstimate]]

    def __post_init__(self):
        """冻结唯一整数 track_id，并要求每个先验已通过质量门。"""
        items = self.estimates.items() if isinstance(self.estimates, Mapping) else self.estimates
        normalized = {}
        for track_id, estimate in items:
            if type(track_id) is not int or track_id < 0:
                raise ValueError("运动先验 track_id 必须为非负整数")
            if not isinstance(estimate, MotionPriorEstimate) or estimate.status != "usable":
                raise ValueError("运动先验注册表只能包含可用估计")
            if track_id in normalized:
                raise ValueError("运动先验注册表不能包含重复 track_id")
            normalized[track_id] = estimate
        if not normalized:
            raise ValueError("运动先验注册表不能为空")
        object.__setattr__(self, "estimates", tuple(sorted(normalized.items())))

    @classmethod
    def from_estimates(cls, estimates):
        """从 `estimate_track_priors()` 返回的字典构造注册表。"""
        return cls(estimates)

    def describe(self):
        """返回稳定顺序的先验清单。"""
        return {
            "implementation": "radarforge.motion_prior:MotionPriorBank",
            "track_ids": [track_id for track_id, _ in self.estimates],
            "estimates": {
                str(track_id): estimate.describe() for track_id, estimate in self.estimates
            },
        }

    def select(
        self,
        *,
        time_s: float,
        range_m: float,
        max_range_error_m: float,
        velocity_mps: float | None = None,
        max_velocity_error_mps: float | None = None,
    ):
        """按预测距离和可选径向速度选择一个唯一先验。

        返回 `MotionPriorSelection`。多个候选通过门限时抛出
        `MotionPriorUnavailable`，调用方应缩小距离/速度门或分别处理目标。
        """
        values = [time_s, range_m, max_range_error_m]
        if velocity_mps is not None:
            values.append(velocity_mps)
        if max_velocity_error_mps is not None:
            values.append(max_velocity_error_mps)
        if not np.isfinite(values).all() or range_m <= 0 or max_range_error_m <= 0:
            raise ValueError("运动先验选择的时间、距离和门限必须为正有限值")
        if max_velocity_error_mps is not None and max_velocity_error_mps <= 0:
            raise ValueError("速度门限必须为正有限值")
        candidates = []
        for track_id, estimate in self.estimates:
            position = estimate.trajectory.position(float(time_s))
            velocity = estimate.trajectory.velocity(float(time_s))
            radius = float(np.linalg.norm(position))
            direction = position / radius
            predicted_velocity = float(np.dot(velocity, direction))
            range_error = abs(radius - range_m)
            velocity_error = (
                None if velocity_mps is None else abs(predicted_velocity - velocity_mps)
            )
            if range_error <= max_range_error_m and (
                max_velocity_error_mps is None
                or velocity_error is not None
                and velocity_error <= max_velocity_error_mps
            ):
                candidates.append(
                    {
                        "track_id": track_id,
                        "predicted_range_m": radius,
                        "range_error_m": range_error,
                        "predicted_radial_velocity_mps": predicted_velocity,
                        "radial_velocity_error_mps": velocity_error,
                    }
                )
        if not candidates:
            raise MotionPriorUnavailable("没有运动先验通过当前检测单元的距离/速度门")
        if len(candidates) > 1:
            raise MotionPriorUnavailable(
                "motion_prior_ambiguous：多个运动先验同时通过当前检测单元门限"
            )
        selected = candidates[0]
        estimate = dict(self.estimates)[selected["track_id"]]
        return MotionPriorSelection(
            selected["track_id"],
            estimate,
            tuple(candidates),
            float(selected["range_error_m"]),
            None
            if selected["radial_velocity_error_mps"] is None
            else float(selected["radial_velocity_error_mps"]),
        )


def _validate_series(times_s, positions_m, min_samples):
    """统一检查并返回严格递增的时间和 `(N,3)` 位置。"""
    times = np.asarray(times_s, dtype=float)
    positions = np.asarray(positions_m, dtype=float)
    if (
        isinstance(min_samples, bool)
        or not isinstance(min_samples, int)
        or min_samples < 2
        or times.ndim != 1
        or positions.shape != (times.size, 3)
        or times.size < min_samples
        or not np.isfinite(times).all()
        or not np.isfinite(positions).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise MotionPriorUnavailable("运动先验需要足够、严格递增且有限的三维观测")
    return times, positions


def fit_linear_motion_prior(
    times_s,
    positions_m,
    *,
    reference_time_s: float | None = None,
    min_samples: int = 3,
    max_position_rmse_m: float | None = None,
    source: str = "observations",
    track_id: int | None = None,
):
    """用实际三维位置拟合 `p(t)=p₀+v(t−t_ref)`。

    拟合在居中的时间轴上进行，返回位置、速度、残差标准差和条件数。
    `max_position_rmse_m` 若给出则是显式质量门；超过它会抛出
    `MotionPriorUnavailable`，不会返回一个看似可用的先验。
    """
    times, positions = _validate_series(times_s, positions_m, min_samples)
    reference = float(np.mean(times) if reference_time_s is None else reference_time_s)
    if not np.isfinite(reference):
        raise MotionPriorUnavailable("运动先验参考时间必须有限")
    centered = times - reference
    design = np.column_stack((np.ones(times.size), centered))
    condition = float(np.linalg.cond(design))
    if not np.isfinite(condition):
        raise MotionPriorUnavailable("运动先验的时间采样矩阵病态")
    coefficients, _, rank, _ = np.linalg.lstsq(design, positions, rcond=None)
    if rank < 2:
        raise MotionPriorUnavailable("运动先验的时间采样不足以区分位置和速度")
    residual = positions - design @ coefficients
    rmse = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    if max_position_rmse_m is not None and (
        not np.isfinite(max_position_rmse_m) or max_position_rmse_m < 0
    ):
        raise ValueError("max_position_rmse_m 必须为非负有限数")
    if max_position_rmse_m is not None and rmse > max_position_rmse_m:
        raise MotionPriorUnavailable(
            f"运动先验位置残差 {rmse:.6g} m 超过门限 {max_position_rmse_m:.6g} m"
        )
    trajectory = LinearTrajectory(tuple(coefficients[0]), tuple(coefficients[1]), (0.0, 0.0, 0.0))
    return MotionPriorEstimate(
        trajectory,
        reference,
        int(times.size),
        rmse,
        tuple(np.sqrt(np.mean(residual**2, axis=0))),
        condition,
        source,
        track_id,
    )


def estimate_motion_prior(
    observations: Sequence[DetectionObservation] | Iterable[DetectionObservation],
    *,
    reference_time_s: float | None = None,
    min_samples: int = 3,
    max_position_rmse_m: float | None = None,
):
    """从已关联的距离/角度点迹拟合一个运动先验。"""
    observations = tuple(observations)
    if not all(isinstance(item, DetectionObservation) for item in observations):
        raise TypeError("observations 必须全部为 DetectionObservation")
    if not observations:
        raise MotionPriorUnavailable("没有可用于拟合的检测量测")
    return fit_linear_motion_prior(
        [item.time_s for item in observations],
        [item.position_m() for item in observations],
        reference_time_s=reference_time_s,
        min_samples=min_samples,
        max_position_rmse_m=max_position_rmse_m,
        source="detections",
    )


def estimate_track_prior(
    estimates: Sequence, *, min_samples: int = 3, max_position_rmse_m: float | None = None
):
    """从同一 `track_id` 的 `TrackEstimate` 序列拟合三维先验。

    `PlanarTracker` 只估计 x/y；本函数明确把 z 和 z 速度设为零，并在结果
    诊断中保留 `source=planar_track`。它不把二维估计伪装成三维观测。
    """
    estimates = tuple(estimates)
    if not estimates:
        raise MotionPriorUnavailable("没有可用于拟合的航迹估计")
    if any(
        not hasattr(item, name)
        for item in estimates
        for name in ("track_id", "time_s", "position_m")
    ):
        raise TypeError("estimates 必须提供 TrackEstimate 兼容字段")
    ids = {item.track_id for item in estimates}
    if len(ids) != 1:
        raise ValueError("estimate_track_prior 只接受同一个 track_id")
    ordered = tuple(sorted(estimates, key=lambda item: item.time_s))
    positions = [(*item.position_m, 0.0) for item in ordered]
    return fit_linear_motion_prior(
        [item.time_s for item in ordered],
        positions,
        min_samples=min_samples,
        max_position_rmse_m=max_position_rmse_m,
        source="planar_track",
        track_id=int(ordered[0].track_id),
    )


def estimate_track_priors(
    estimates: Iterable,
    *,
    min_samples: int = 3,
    max_position_rmse_m: float | None = None,
):
    """按 `track_id` 分组拟合多个航迹，返回可复用的先验字典。"""
    groups = {}
    for estimate in estimates:
        if not hasattr(estimate, "track_id"):
            raise TypeError("estimates 必须提供 track_id")
        groups.setdefault(int(estimate.track_id), []).append(estimate)
    if not groups:
        raise MotionPriorUnavailable("没有可用于拟合的航迹估计")
    return {
        track_id: estimate_track_prior(
            values, min_samples=min_samples, max_position_rmse_m=max_position_rmse_m
        )
        for track_id, values in sorted(groups.items())
    }
