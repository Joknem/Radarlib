"""按显式运动假设对齐空间历史；实际观测与轨迹先验保持各自身份。"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from .data import freeze, plain, readonly
from .geometry import LinearTrajectory
from .motion_prior import (
    MotionPriorBank,
    MotionPriorUnavailable,
    OnlineMotionPriorConfig,
    fit_linear_motion_prior,
)
from .power import SPEED_OF_LIGHT_MPS
from .spatial import SnapshotSelector, SpatialSnapshots, _indices
from .spatial_history import (
    HistorySnapshotSelector,
    SpatialHistoryWindow,
    SpatialSnapshotsUnavailable,
)


def _stencil(positions, half_width):
    """生成 2L 点归一化 Lanczos 复数插值权重；整数位置只读取原样本。

    positions 为全局距离格坐标。权重作用于 IQ，不对幅度或相位分别插值。
    整数分支消除 sinc 浮点残差，使无效邻格不污染精确整数读取。
    """
    positions = np.asarray(positions, float)
    rounded = np.rint(positions)
    integral = abs(positions - rounded) <= 8 * np.finfo(float).eps * np.maximum(1, abs(positions))
    centers = np.where(integral, rounded, np.floor(positions)).astype(np.int64)
    indices = centers[:, None] + np.arange(1 - half_width, half_width + 1)
    distance = positions[:, None] - indices
    weights = np.sinc(distance) * np.sinc(distance / half_width)
    weights[integral] = (indices[integral] == centers[integral, None]).astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    return indices, weights


@dataclass(frozen=True)
class AdaptiveHistoryPolicy:
    """依据已对齐观测选择连续的最新历史后缀。

    每个 CPI 先计算空间二阶矩 `C=XXᴴ/K`，再与当前帧的归一化矩阵比较。
    `max_shape_distance` 是 Frobenius 距离，`max_phase_spread_rad` 是
    非零矩阵元素的最大相位差，`max_power_deviation_db` 比较迹功率。
    这些量只描述观测一致性，不是目标概率、虚警率或真值误差。策略只丢弃
    最旧的不连续前缀，保留当前帧和连续后缀，避免把时间上分离的两段观测
    拼成一套空间统计。低 SNR 时应提高 `min_cpis` 之外同时检查保留率。
    """

    max_shape_distance: float = 0.35
    max_phase_spread_rad: float = 0.6
    max_power_deviation_db: float = 8.0
    min_cpis: int = 2

    def __post_init__(self):
        """拒绝无效阈值；不根据当前观测自动调宽门限。"""
        if (
            not np.isfinite(
                [self.max_shape_distance, self.max_phase_spread_rad, self.max_power_deviation_db]
            ).all()
            or not 0 < self.max_shape_distance <= np.sqrt(2)
            or not 0 < self.max_phase_spread_rad <= np.pi
            or self.max_power_deviation_db <= 0
            or type(self.min_cpis) is not int
            or self.min_cpis < 1
        ):
            raise ValueError("自适应历史的一致性阈值或最少帧数无效")

    @staticmethod
    def _matrix(data):
        """将一个 CPI 的脉冲快拍变为归一化 Hermitian 空间矩阵。"""
        matrix = data @ data.conj().T / data.shape[1]
        power = float(np.trace(matrix).real)
        if not np.isfinite(matrix).all() or power <= 0:
            return None
        return matrix / power, power

    def select(self, frames):
        """返回连续最新后缀索引和逐帧诊断；frames 只含已完成运动对齐的复数 IQ。"""
        if not frames:
            raise ValueError("自适应历史至少需要一个已对齐帧")
        models = [self._matrix(item["data"]) for item in frames]
        reference = models[-1]
        diagnostics = []
        if reference is None:
            return [], [
                {"status": "invalid_power", "frame_id": item["frame_id"]} for item in frames
            ]
        ref_matrix, ref_power = reference
        for item, model in zip(frames, models, strict=True):
            if model is None:
                diagnostics.append(
                    {"frame_id": item["frame_id"], "status": "invalid_power", "keep": False}
                )
                continue
            matrix, power = model
            difference = matrix - ref_matrix
            shape_distance = float(np.linalg.norm(difference))
            active = (abs(ref_matrix) > 1e-12) & (abs(matrix) > 1e-12)
            phase_spread = (
                float(np.max(abs(np.angle(matrix[active] * ref_matrix[active].conj()))))
                if np.any(active)
                else float("inf")
            )
            power_db = float(10 * np.log10(power / ref_power))
            keep = (
                shape_distance <= self.max_shape_distance
                and phase_spread <= self.max_phase_spread_rad
                and abs(power_db) <= self.max_power_deviation_db
            )
            diagnostics.append(
                {
                    "frame_id": item["frame_id"],
                    "status": "consistent" if keep else "inconsistent",
                    "keep": keep,
                    "shape_distance": shape_distance,
                    "phase_spread_rad": phase_spread,
                    "power_deviation_db": power_db,
                }
            )
        start = len(frames)
        while start > 0 and diagnostics[start - 1].get("keep", False):
            start -= 1
        selected = list(range(start, len(frames)))
        return selected, diagnostics


@dataclass(frozen=True)
class MotionHistoryWindow(SpatialHistoryWindow):
    """保留原始 ROI 的只读窗口；CUT 和背景均通过同一复数变换读取。"""

    range_axis_m: np.ndarray
    positions_m: np.ndarray
    fc_hz: float
    phase_convention: str
    trajectory: LinearTrajectory
    reference_time_s: float
    target_time_s: float
    half_width: int
    range_doppler_factor_s: float
    range_phase_ramp_rad_per_bin: float = 0.0

    def __post_init__(self):
        """冻结几何与坐标；历史状态仍只保存实际观测，不重复保存校正副本。"""
        super().__post_init__()
        object.__setattr__(self, "range_axis_m", readonly(self.range_axis_m, float))
        object.__setattr__(self, "positions_m", readonly(self.positions_m, float))

    def motion(self, times):
        """返回相对当前 CPI 中点的距离格偏移和通道旋转，以及预测距离。

        用 (|p+δ|²-|p|²)/(|p+δ|+|p|) 求径向位移，避免两个大距离直接相减。
        正接收空间相位为 +k r·u；共轭 IF 使用负号。公共载频相位保留。
        """
        epoch = self.target_time_s - self.reference_time_s
        p = self.trajectory.position(epoch)
        velocity = self.trajectory.velocity(epoch)
        dt = np.asarray(times) - self.target_time_s
        delta = dt[:, None] * velocity + 0.5 * dt[:, None] ** 2 * np.asarray(
            self.trajectory.acceleration_mps2
        )
        positions = p + delta
        radius, radii = np.linalg.norm(p), np.linalg.norm(positions, axis=1)
        if radius <= 0 or np.any(radii <= 0) or not np.isfinite(radii).all():
            raise ValueError("历史运动轨迹必须远离阵列原点且保持有限")
        directions, reference = positions / radii[:, None], p / radius
        displacement = (2 * (delta @ p) + np.sum(delta**2, axis=1)) / (radii + radius)
        radial = np.sum(
            (velocity + dt[:, None] * np.asarray(self.trajectory.acceleration_mps2)) * directions,
            axis=1,
        )
        reference_radial = velocity @ reference
        displacement += self.range_doppler_factor_s * (radial - reference_radial)
        spacing = self.range_axis_m[1] - self.range_axis_m[0]
        sign = 1 if self.phase_convention == "receive" else -1
        phase = (
            sign
            * 2
            * np.pi
            * self.fc_hz
            / SPEED_OF_LIGHT_MPS
            * ((self.positions_m - self.positions_m[0]) @ (reference - directions).T)
        )
        return (
            displacement / spacing,
            np.exp(1j * phase),
            radius + self.range_doppler_factor_s * reference_radial,
        )

    def sample(self, range_bin, frame, columns):
        """同一帧逐列插值并转动空间相位；任一非零权重支撑无效则整帧拒绝。"""
        at = np.searchsorted(frame.column_indices, columns)
        if np.any(at >= len(frame.column_indices)) or not np.array_equal(
            frame.column_indices[at], columns
        ):
            raise ValueError("运动历史引用了窗口之外的列")
        shifts, rotation, _ = self.motion(frame.column_values[at])
        coordinates = range_bin + shifts
        # 先判定中心范围，避免极端先验转成整数时溢出；边缘完整支撑另行检查。
        if (
            not np.isfinite(coordinates).all()
            or np.any(coordinates < 0)
            or np.any(coordinates >= len(self.range_axis_m))
        ):
            return None, None
        indices, weights = _stencil(coordinates, self.half_width)
        roi = np.asarray(self.range_indices)
        locations = np.searchsorted(roi, indices)
        clipped = np.clip(locations, 0, len(roi) - 1)
        present = (locations < len(roi)) & (roi[clipped] == indices)
        active = weights != 0
        valid = frame.validity[:, at[:, None], clipped]
        if np.any(active & ~present) or np.any(active[None] & ~valid):
            return None, None
        # 未居中的 Range FFT 含距离格线性相位。先居中再插值、最后还原查询点相位，
        # 防止把跨 Nyquist 的复数距离谱按低通信号插值而造成幅度抵消。
        complex_weights = weights * np.exp(
            1j * self.range_phase_ramp_rad_per_bin * (indices - coordinates[:, None])
        )
        data = (
            np.sum(frame.data[:, at[:, None], clipped] * complex_weights[None], axis=-1) * rotation
        )
        return data, {
            "source_range_bins": coordinates.tolist(),
            "white_range_noise_gain": np.sum(weights**2, axis=1).tolist(),
        }

    def read(self, range_bin, selection):
        """按相同帧和列读取运动对齐的目标或训练格，不从真值生成缺失观测。"""
        if range_bin not in self.range_indices:
            raise ValueError("运动背景训练距离未包含在历史 ROI 中")
        frames = {frame.frame_id: frame for frame in self.frames}
        ids = [item["frame_id"] for item in selection]
        if (
            not ids
            or any(i not in frames for i in ids)
            or any(a >= b for a, b in zip(ids, ids[1:], strict=False))
        ):
            raise ValueError("历史选择必须引用窗口内严格递增的帧")
        parts = []
        for item in selection:
            frame = frames[item["frame_id"]]
            columns = _indices(
                item["column_indices"], int(frame.column_indices[-1]) + 1, "history.columns"
            )
            part, _ = self.sample(range_bin, frame, columns)
            if part is None:
                return None
            parts.append(part)
        return readonly(np.concatenate(parts, axis=1))


@dataclass(frozen=True)
class MotionAlignedHistorySelector(HistorySnapshotSelector):
    """在一个用户运动假设的距离门内，将历史对齐到当前 CPI 中点。

    trajectory 是固定阵列坐标系中的位置/速度/加速度先验，按 reference_time_s
    定义零时刻；静态模式不访问 Scene、真值或跟踪器隐式状态。在线模式通过
    ``after_result`` 显式接收上一 CPI 的已确认航迹，并且只影响下一 CPI。只支持
    range_pulses。
    range_gate_m 限制此假设作用的检测范围。range_doppler_factor_s 可显式
    描述距离轴的速度耦合（m/(m/s)）；默认几何距离近似，不猜测设备公式。
    """

    trajectory: LinearTrajectory | dict | None = None
    reference_time_s: float = 0.0
    range_gate_m: float | None = None
    interpolation_half_width: int = 8
    range_doppler_factor_s: float = 0.0
    range_phase_ramp_rad_per_bin: float | None = None
    consistency: AdaptiveHistoryPolicy | dict | None = None
    prior_metadata: Mapping | None = None
    prior_bank: MotionPriorBank | Mapping | None = None
    prior_velocity_gate_mps: float | None = None
    online_prior: OnlineMotionPriorConfig | Mapping | None = None

    def __post_init__(self):
        """要求显式轨迹与距离门；先验错误由实验评估，不由真值自动纠正。"""
        super().__post_init__()
        if isinstance(self.trajectory, dict):
            object.__setattr__(self, "trajectory", LinearTrajectory(**self.trajectory))
        if isinstance(self.consistency, dict):
            object.__setattr__(self, "consistency", AdaptiveHistoryPolicy(**self.consistency))
        if self.consistency is not None and not isinstance(self.consistency, AdaptiveHistoryPolicy):
            raise TypeError("consistency 必须为 AdaptiveHistoryPolicy 或参数字典")
        if self.prior_metadata is not None:
            if not isinstance(self.prior_metadata, Mapping):
                raise TypeError("prior_metadata 必须为映射")
            object.__setattr__(self, "prior_metadata", freeze(self.prior_metadata))
        if isinstance(self.prior_bank, Mapping):
            object.__setattr__(self, "prior_bank", MotionPriorBank(self.prior_bank))
        if self.prior_bank is not None and not isinstance(self.prior_bank, MotionPriorBank):
            raise TypeError("prior_bank 必须为 MotionPriorBank 或先验映射")
        if isinstance(self.online_prior, Mapping):
            object.__setattr__(self, "online_prior", OnlineMotionPriorConfig(**self.online_prior))
        if self.online_prior is not None and not isinstance(
            self.online_prior, OnlineMotionPriorConfig
        ):
            raise TypeError("online_prior 必须为 OnlineMotionPriorConfig 或参数映射")
        if self.online_prior is not None and self.prior_bank is not None:
            raise ValueError("online_prior 与 prior_bank 只能配置一个")
        if self.prior_bank is not None and self.trajectory is not None:
            raise ValueError("prior_bank 与 trajectory 只能配置一个")
        if self.online_prior is not None and self.trajectory is not None:
            raise ValueError("online_prior 与 trajectory 只能配置一个")
        if self.prior_bank is not None:
            # observe 阶段只需一个占位轨迹；process 会按当前检测选择真实先验。
            object.__setattr__(self, "trajectory", self.prior_bank.estimates[0][1].trajectory)
        elif self.online_prior is not None:
            # 第一条确认航迹出现前没有可用先验；占位只用于建立原始历史窗口，
            # process 在 bank 形成前会明确返回 motion_prior_unavailable。
            object.__setattr__(
                self,
                "trajectory",
                LinearTrajectory((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            )
        if not isinstance(self.trajectory, LinearTrajectory):
            raise ValueError("运动历史必须提供显式 LinearTrajectory、prior_bank 或 online_prior")
        if (
            self.mode != "range_pulses"
            or self.range_gate_m is None
            or not np.isfinite([self.reference_time_s, self.range_gate_m]).all()
            or self.range_gate_m <= 0
            or not np.isfinite(self.range_doppler_factor_s)
            or type(self.interpolation_half_width) is not int
            or self.interpolation_half_width < 2
            or (
                self.range_phase_ramp_rad_per_bin is not None
                and not np.isfinite(self.range_phase_ramp_rad_per_bin)
            )
            or (
                self.prior_velocity_gate_mps is not None
                and (
                    not np.isfinite(self.prior_velocity_gate_mps)
                    or self.prior_velocity_gate_mps <= 0
                )
            )
        ):
            raise ValueError("运动历史需要脉冲快拍、有限正距离门和至少 2 的插值半宽")

    @classmethod
    def from_estimate(cls, estimate, **kwargs):
        """用 `MotionPriorEstimate` 创建节点，并把拟合诊断写入节点身份。"""
        from .motion_prior import MotionPriorEstimate

        if not isinstance(estimate, MotionPriorEstimate) or estimate.status != "usable":
            raise ValueError("只能使用 status='usable' 的 MotionPriorEstimate")
        kwargs.setdefault("reference_time_s", estimate.reference_time_s)
        kwargs["trajectory"] = estimate.trajectory
        kwargs["prior_metadata"] = estimate.describe()
        return cls(**kwargs)

    @classmethod
    def from_bank(cls, bank, **kwargs):
        """用多个已拟合先验创建按检测门选择的历史节点。"""
        if not isinstance(bank, MotionPriorBank):
            bank = MotionPriorBank(bank)
        kwargs["prior_bank"] = bank
        kwargs["trajectory"] = None
        return cls(**kwargs)

    @classmethod
    def from_online(cls, online_prior=None, **kwargs):
        """创建因果在线节点；先验只来自前序 CPI 已确认的跟踪结果。"""
        if online_prior is None:
            online_prior = OnlineMotionPriorConfig()
        if not isinstance(online_prior, OnlineMotionPriorConfig):
            online_prior = OnlineMotionPriorConfig(**online_prior)
        kwargs["online_prior"] = online_prior
        kwargs["trajectory"] = None
        return cls(**kwargs)

    def describe(self):
        """返回节点配置，并把多目标先验展开为稳定的 JSON 结构。

        通用阶段序列化器会按 dataclass 字段递归展开对象；这里额外使用
        ``MotionPriorBank.describe``，使运行快照直接包含 ``track_ids`` 和
        每条先验的拟合诊断，便于回放时审计“为什么选中这条航迹”。
        """
        description = super().describe()
        if self.prior_bank is not None:
            description["parameters"]["prior_bank"] = self.prior_bank.describe()
        return description

    def prepare(self, context):
        """初始化独占在线先验状态；静态先验节点不额外分配运行数据。"""
        state = super().prepare(context)
        if self.online_prior is not None:
            state["online_prior"] = {
                "histories": {},
                "bank": None,
                "last_time_s": None,
                "ambiguous_updates": [],
            }
        return state

    @staticmethod
    def _serial_track(track):
        """提取跟踪器的最小观测事实，不保存协方差等与拟合无关的状态。"""
        position = np.asarray(track.position_m, dtype=float)
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError("在线运动先验要求有限二维航迹位置")
        return {
            "track_id": int(track.track_id),
            "time_s": float(track.time_s),
            "position_m": [float(position[0]), float(position[1])],
            "status": str(track.status),
            "association_status": str(getattr(track, "association_status", "associated")),
            "association_cost": getattr(track, "association_cost", None),
            "association_margin": getattr(track, "association_margin", None),
        }

    def after_result(self, state, result, context=None):
        """在 CPI 结果完成、跟踪器更新之后建立下一 CPI 可用的先验。

        该钩子只接收当前结果中的 `confirmed/coasting` 航迹；本 CPI 的检测
        不会回写当前已经完成的空间快拍，因此不会形成同 CPI 的信息泄漏。
        """
        if self.online_prior is None:
            return
        online = state.get("online_prior")
        if not isinstance(online, dict):
            raise ValueError("在线先验状态缺失")
        current_time = float(result.range_profiles.pulse_times_s[-1])
        histories = online["histories"]
        ambiguous_ids = []
        for track in result.tracks:
            if track.status not in {"confirmed", "coasting"}:
                continue
            item = self._serial_track(track)
            if item["association_status"] == "ambiguous":
                # 交叉附近的量测仍可用于当前 Kalman 状态，但不进入运动先验拟合。
                # 这样宁可让 bank 暂时变旧，也不把可能换 ID 的位置写成真轨迹。
                ambiguous_ids.append(item["track_id"])
                continue
            key = str(item["track_id"])
            values = histories.setdefault(key, [])
            if values and item["time_s"] <= values[-1]["time_s"]:
                if item["time_s"] == values[-1]["time_s"]:
                    values[-1] = item
                continue
            values.append(item)
            del values[: -self.online_prior.max_history]
        # 依据真实观测时间淘汰长时间没有更新的航迹，避免 bank 无限保留旧目标。
        stale = [
            key
            for key, values in histories.items()
            if not values or current_time - values[-1]["time_s"] > self.online_prior.max_track_age_s
        ]
        for key in stale:
            del histories[key]
        estimates = {}
        for key, values in sorted(histories.items(), key=lambda item: int(item[0])):
            if len(values) < self.online_prior.min_samples:
                continue
            try:
                estimate = fit_linear_motion_prior(
                    [item["time_s"] for item in values],
                    [(*item["position_m"], 0.0) for item in values],
                    min_samples=self.online_prior.min_samples,
                    max_position_rmse_m=self.online_prior.max_position_rmse_m,
                    source="online_planar_track",
                    track_id=int(key),
                )
            except MotionPriorUnavailable:
                continue
            estimates[int(key)] = estimate
        online["bank"] = None if not estimates else MotionPriorBank(estimates)
        online["last_time_s"] = current_time
        if ambiguous_ids:
            online.setdefault("ambiguous_updates", []).append(
                {"time_s": current_time, "track_ids": sorted(set(ambiguous_ids))}
            )
            del online["ambiguous_updates"][: -self.online_prior.max_history]

    def snapshot(self, state):
        """在空间历史检查点中保存在线航迹样本和当前 bank。"""
        saved = super().snapshot(state)
        if self.online_prior is not None:
            online = state.get("online_prior")
            saved["online_prior"] = {
                "histories": online["histories"],
                "last_time_s": online["last_time_s"],
                "bank": None if online["bank"] is None else online["bank"].describe(),
                "ambiguous_updates": online.get("ambiguous_updates", []),
            }
        return saved

    @staticmethod
    def _estimate_from_description(description):
        """从 JSON 快照恢复一个先验，恢复后仍重新执行质量校验。"""
        from .geometry import LinearTrajectory
        from .motion_prior import MotionPriorEstimate

        trajectory = description["trajectory"]
        return MotionPriorEstimate(
            LinearTrajectory(
                tuple(trajectory["position_m"]),
                tuple(trajectory["velocity_mps"]),
                tuple(trajectory["acceleration_mps2"]),
            ),
            float(description["reference_time_s"]),
            int(description["sample_count"]),
            float(description["position_rmse_m"]),
            tuple(description["residual_std_m"]),
            float(description["condition_number"]),
            str(description["source"]),
            description.get("track_id"),
            str(description["status"]),
        )

    def restore(self, saved):
        """恢复空间历史和在线先验，不重新读取未来 CPI。"""
        state = super().restore(saved)
        if self.online_prior is not None:
            online = saved.get("online_prior")
            if not isinstance(online, dict):
                raise ValueError("在线运动先验检查点缺少状态")
            bank_description = online.get("bank")
            bank = None
            if bank_description is not None:
                bank = MotionPriorBank(
                    {
                        int(track_id): self._estimate_from_description(estimate)
                        for track_id, estimate in bank_description["estimates"].items()
                    }
                )
            state["online_prior"] = {
                "histories": {
                    str(key): [dict(item) for item in values]
                    for key, values in online["histories"].items()
                },
                "bank": bank,
                "last_time_s": online.get("last_time_s"),
                "ambiguous_updates": [dict(item) for item in online.get("ambiguous_updates", [])],
            }
        return state

    def _bootstrap_snapshots(self, block, state, context):
        """在线 bank 尚未覆盖该检测时，读取当前 RDM 单元建立因果启动观测。"""
        rdm_cell = SnapshotSelector(mode="rdm_cell", channel_indices=self.channel_indices)
        snapshots = rdm_cell.process(block, state, context)
        return replace(
            snapshots,
            scope="online_bootstrap_rdm_cell",
            selection={
                **plain(snapshots.selection),
                "online_bootstrap": True,
                "prior_bank": None,
                "causal_rule": "仅使用当前 CPI；先验只在下一 CPI 生效",
            },
        )

    def observe(self, block, state, context):
        """保存实际 ROI，在当前 CPI 建立只读变换，不改写 Doppler 或检测输入。"""
        spacing = np.diff(block.range_axis_m)
        channels = _indices(self.channel_indices, block.data.shape[0], "channel_indices")
        if (
            not spacing.size
            or not np.allclose(spacing, spacing[0], rtol=1e-8, atol=1e-10)
            or not block.channel_coherent
            or block.phase_convention not in {"receive", "conjugated"}
            or block.acquisition.get("fc_hz") is None
            or any(
                block.channels[i].position_m is None or not block.channels[i].calibrated
                for i in channels
            )
        ):
            raise ValueError("运动历史需要均匀距离轴、载频、明确相位与已标定相干阵列")
        ramp = self.range_phase_ramp_rad_per_bin
        if ramp is None:
            ramp = 0.0
            if block.acquisition.get("range_method") == "range_fft":
                n = block.calibration.get("range_input_samples")
                if type(n) is not int or n < 2:
                    raise ValueError(
                        "Range FFT 历史插值需要 range_input_samples 或显式距离相位斜坡"
                    )
                ramp = np.pi * (n - 1) / n
        base = super().observe(block, state, context)
        return MotionHistoryWindow(
            base.frames,
            base.range_indices,
            base.transition,
            base.evicted_ids,
            block.range_axis_m,
            np.asarray([block.channels[i].position_m for i in channels]),
            block.acquisition["fc_hz"],
            block.phase_convention,
            self.trajectory,
            self.reference_time_s,
            float((block.pulse_times_s[0] + block.pulse_times_s[-1]) / 2),
            self.interpolation_half_width,
            self.range_doppler_factor_s,
            ramp,
        )

    def process(self, block, state, context):
        """选择完整插值支撑的历史，记录先验、参考时刻与逐列噪声增益。"""
        window = context.get("spatial_history")
        if not isinstance(window, MotionHistoryWindow):
            raise ValueError("运动历史需要本 CPI 的运动窗口")
        r = context["range_bin"]
        prior_selection = None
        active_bank = self.prior_bank
        if self.online_prior is not None:
            online = state.get("online_prior")
            active_bank = None if online is None else online.get("bank")
            if active_bank is None:
                # 启动阶段仍提供当前 CPI 的空间快拍，让跟踪器能够获得第一批
                # 观测；它不使用运动对齐，也不会把当前结果写回当前历史。
                return self._bootstrap_snapshots(block, state, context)
        if active_bank is not None:
            try:
                prior_selection = active_bank.select(
                    time_s=window.target_time_s,
                    range_m=float(block.range_axis_m[r]),
                    max_range_error_m=self.range_gate_m,
                    velocity_mps=context.get("velocity_mps"),
                    max_velocity_error_mps=self.prior_velocity_gate_mps,
                )
            except MotionPriorUnavailable as error:
                if self.online_prior is not None and "没有运动先验通过" in str(error):
                    # 新目标或 bank 尚未覆盖的距离单元允许用当前快拍启动新航迹；
                    # ambiguous 则必须保留失败，不能借启动分支掩盖关联歧义。
                    return self._bootstrap_snapshots(block, state, context)
                status = (
                    "motion_prior_ambiguous"
                    if "motion_prior_ambiguous" in str(error)
                    else "motion_prior_unavailable"
                )
                raise SpatialSnapshotsUnavailable(
                    status,
                    str(error),
                    {
                        "range_bin": int(r),
                        "range_m": float(block.range_axis_m[r]),
                        "prior_bank": active_bank.describe(),
                        "online_prior": None
                        if self.online_prior is None
                        else self.online_prior.describe(),
                        "prior_velocity_gate_mps": self.prior_velocity_gate_mps,
                    },
                ) from error
            window = replace(window, trajectory=prior_selection.estimate.trajectory)
        _, _, predicted = window.motion(np.array([window.target_time_s]))
        meta = {
            "retained_cpis": len(window.frames),
            "min_cpis": self.min_cpis,
            "transition": window.transition,
            "evicted_ids": list(window.evicted_ids),
            "range_alignment": "explicit_kinematic_lanczos",
            "motion_prior": self.describe(),
            "prior_bank": None if active_bank is None else active_bank.describe(),
            "online_prior": None if self.online_prior is None else self.online_prior.describe(),
            "ambiguous_track_updates": 0
            if self.online_prior is None
            else len(state.get("online_prior", {}).get("ambiguous_updates", [])),
            "selected_prior": None if prior_selection is None else prior_selection.describe(),
            "estimated_prior": None if self.prior_metadata is None else plain(self.prior_metadata),
            "reference_time_s": window.target_time_s,
            "predicted_range_m": float(predicted),
            "stationarity_assumed": self.consistency is None,
            "consistency_policy": None if self.consistency is None else self.consistency.__dict__,
            "doppler_resolution_unchanged": True,
            "carrier_phase_compensated": False,
            "range_phase_ramp_rad_per_bin": window.range_phase_ramp_rad_per_bin,
            "range_bin": int(r),
            "range_m": float(block.range_axis_m[r]),
            "column_coordinate": "pulse_time_s",
            "time_reference": plain(block.time_reference),
        }
        if r not in self.range_indices:
            raise SpatialSnapshotsUnavailable("outside_history_roi", "检测位于历史 ROI 外", meta)
        if abs(block.range_axis_m[r] - predicted) > self.range_gate_m:
            raise SpatialSnapshotsUnavailable(
                "outside_motion_gate", "检测不属于该运动假设距离门", meta
            )
        selected, rejected, parts = [], [], []
        frame_values = []
        for frame in window.frames:
            data, diagnostic = window.sample(r, frame, frame.column_indices)
            if data is None:
                rejected.append(frame.frame_id)
                continue
            item = {
                "frame_id": frame.frame_id,
                "column_indices": frame.column_indices.tolist(),
                "column_values": frame.column_values.tolist(),
                "start_s": frame.start_s,
                "end_s": frame.end_s,
                **diagnostic,
            }
            selected.append(item)
            frame_values.append({"frame_id": frame.frame_id, "data": data, "item": item})
            parts.append(data)
        consistency_meta = None
        discarded_ids = []
        if self.consistency is not None and frame_values:
            kept_indices, diagnostics = self.consistency.select(frame_values)
            selected_ids = {frame_values[i]["frame_id"] for i in kept_indices}
            discarded_ids = [
                item["frame_id"] for item in frame_values if item["frame_id"] not in selected_ids
            ]
            consistency_meta = {
                "policy": self.consistency.__dict__,
                "frames": diagnostics,
                "selected_frame_ids": sorted(selected_ids),
            }
            if len(kept_indices) < self.consistency.min_cpis:
                meta.update(
                    used_cpis=len(kept_indices),
                    invalid_frame_ids=rejected,
                    consistency=consistency_meta,
                    discarded_frame_ids=discarded_ids,
                    frames=[frame_values[i]["item"] for i in kept_indices],
                )
                raise SpatialSnapshotsUnavailable(
                    "history_inconsistent", "运动对齐后的历史空间统计不一致", meta
                )
            selected = [frame_values[i]["item"] for i in kept_indices]
            parts = [frame_values[i]["data"] for i in kept_indices]
        meta.update(
            used_cpis=len(selected),
            invalid_frame_ids=rejected,
            consistency=consistency_meta,
            discarded_frame_ids=discarded_ids,
            frames=selected,
        )
        if len(selected) < self.min_cpis:
            raise SpatialSnapshotsUnavailable("history_warmup", "完整支撑的运动历史 CPI 不足", meta)
        channels = _indices(self.channel_indices, block.data.shape[0], "channel_indices")
        return SpatialSnapshots(
            np.concatenate(parts, axis=1),
            tuple(block.channels[i] for i in channels),
            block.acquisition["fc_hz"],
            block.phase_convention,
            block.calibration["iq_unit"],
            "history_motion_range_pulses",
            {"history": meta},
            False,
        )
