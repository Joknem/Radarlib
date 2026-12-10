"""可选平面点迹跟踪、关联诊断与离线多假设身份解析。"""

from dataclasses import dataclass, field
from itertools import combinations, islice, permutations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import readonly


@dataclass(frozen=True, slots=True)
class TrackEstimate:
    """一个时刻的平面航迹输出，位置 m、速度 m/s。

    ``association_status`` 描述本次量测是否有足够的代价间隔：当多个量测
    对同一航迹的马氏代价接近，或多个航迹竞争同一量测时，状态为
    ``ambiguous``。它不改变 Kalman 更新本身，但给在线运动先验和工作台一
    个可审计的信号，避免把可能交换的目标身份静默写入先验。
    """

    track_id: int
    time_s: float
    position_m: tuple[float, float]
    velocity_mps: tuple[float, float]
    covariance: tuple[tuple[float, ...], ...]
    status: str
    hits: int
    misses: int
    association_status: str = "new"
    association_cost: float | None = None
    association_margin: float | None = None


@dataclass(frozen=True, slots=True)
class IdentityResolutionResult:
    """离线多假设身份解析结果。

    `assignments[t, k]` 是第 `t` 帧中分配给第 `k` 条逻辑航迹的观测索引；
    `positions[t, k]` 是按该分配重排后的二维位置。解析器使用整段记录的
    未来帧，最小化匀速模型的加速度残差，因此只能用于回放/离线后处理，不能
    偷换在线因果跟踪器。`status="ambiguous"` 表示全局最优路径与次优路径在
    `tie_tolerance` 内，调用者必须保留歧义标记。动态规划会在每个末状态保留两条
    候选，以免丢掉共享末状态的次优历史。
    """

    assignments: np.ndarray
    positions: np.ndarray
    total_cost: float
    score_margin: float | None
    acceleration_rmse_mps2: float
    hypothesis_count: int
    status: str

    def __post_init__(self):
        """冻结解析数组并校验轨迹、观测索引和有限统计量。"""
        assignments = np.asarray(self.assignments, dtype=int)
        positions = np.asarray(self.positions, dtype=float)
        if (
            assignments.ndim != 2
            or positions.ndim != 3
            or positions.shape[:2] != assignments.shape
            or positions.shape[2] != 2
            or assignments.shape[0] < 3
            or assignments.shape[1] < 1
            or np.any(assignments < 0)
            or not np.isfinite(positions).all()
            or not np.isfinite(self.total_cost)
            or not np.isfinite(self.acceleration_rmse_mps2)
            or self.acceleration_rmse_mps2 < 0
            or self.status not in {"resolved", "ambiguous"}
            or type(self.hypothesis_count) is not int
            or self.hypothesis_count < 1
        ):
            raise ValueError("身份解析结果的形状、状态或统计量无效")
        if self.score_margin is not None and (
            not np.isfinite(self.score_margin) or self.score_margin < 0
        ):
            raise ValueError("身份解析的最优路径间隔必须非负有限或缺失")
        object.__setattr__(self, "assignments", readonly(assignments))
        object.__setattr__(self, "positions", readonly(positions))

    def describe(self):
        """返回可保存的路径、代价间隔和加速度残差诊断。"""
        return {
            "status": self.status,
            "assignments": self.assignments.tolist(),
            "total_cost": float(self.total_cost),
            "score_margin": None if self.score_margin is None else float(self.score_margin),
            "acceleration_rmse_mps2": float(self.acceleration_rmse_mps2),
            "hypothesis_count": self.hypothesis_count,
        }


def resolve_track_sequence(
    observations,
    *,
    times_s=None,
    acceleration_scale_mps2=1.0,
    tie_tolerance=1e-9,
    max_targets=4,
):
    """用整段观测的有限多假设路径解析交叉目标身份。

    `observations` 形状为 `(T,N,2)`，每一帧必须有相同数量的二维位置；
    `times_s` 为严格递增的秒，省略时使用整数帧。算法固定第 0 帧的观测
    顺序作为逻辑航迹标签，后续帧枚举 `N!` 个排列，并以匀速模型的加速度
    残差做动态规划。`N<=max_targets` 是为了限制离线组合数；这不是未知
    目标数估计，也不处理漏检。返回值明确标记最优/次优路径是否不可区分。
    """
    if isinstance(max_targets, bool) or not isinstance(max_targets, int) or max_targets < 1:
        raise ValueError("max_targets 必须为正整数")
    values = np.asarray(observations, dtype=float)
    if (
        values.ndim != 3
        or values.shape[0] < 3
        or values.shape[1] < 1
        or values.shape[2] != 2
        or not np.isfinite(values).all()
        or values.shape[1] > max_targets
    ):
        raise ValueError("observations 必须是有限的 (T,N,2)，且目标数不超过 max_targets")
    if (
        not np.isfinite(acceleration_scale_mps2)
        or acceleration_scale_mps2 <= 0
        or not np.isfinite(tie_tolerance)
        or tie_tolerance < 0
    ):
        raise ValueError("加速度尺度必须正，tie_tolerance 必须非负有限")
    if times_s is None:
        times = np.arange(values.shape[0], dtype=float)
    else:
        times = np.asarray(times_s, dtype=float)
        if times.shape != (values.shape[0],):
            raise ValueError("times_s 必须与观测帧数一致")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("times_s 必须严格递增且有限")
    permutations_all = tuple(permutations(range(values.shape[1])))
    identity = permutations_all[0]
    # 状态键为“前两帧排列”；值保存累计代价和路径，N<=4 时组合数有界。
    states = {
        (identity, permutation): [(0.0, [identity, permutation])]
        for permutation in permutations_all
    }
    dt_previous = times[1] - times[0]
    for frame in range(2, values.shape[0]):
        dt_current = times[frame] - times[frame - 1]
        next_states = {}
        for (previous_previous, previous), candidates in states.items():
            for cost, path in candidates:
                velocity_previous = (
                    values[frame - 1, previous] - values[frame - 2, previous_previous]
                ) / dt_previous
                for current in permutations_all:
                    velocity_current = (
                        values[frame, current] - values[frame - 1, previous]
                    ) / dt_current
                    acceleration = (velocity_current - velocity_previous) / (
                        (dt_previous + dt_current) / 2
                    )
                    increment = float(np.sum((acceleration / acceleration_scale_mps2) ** 2))
                    key = (previous, current)
                    next_states.setdefault(key, []).append((cost + increment, path + [current]))
        # 未来代价只依赖末两帧，因此每个状态保留前两条即可得到全局前两名。
        for key, candidates in next_states.items():
            candidates.sort(key=lambda item: item[0])
            next_states[key] = candidates[:2]
        states = next_states
        dt_previous = dt_current
    ranked = sorted(
        (candidate for candidates in states.values() for candidate in candidates),
        key=lambda item: item[0],
    )
    best_cost, best_path = ranked[0]
    second_cost = ranked[1][0] if len(ranked) > 1 else None
    score_margin = None if second_cost is None else float(second_cost - best_cost)
    status = (
        "ambiguous" if score_margin is not None and score_margin <= tie_tolerance else "resolved"
    )
    assignments = np.asarray(best_path, dtype=int)
    aligned = np.stack([values[frame, assignments[frame]] for frame in range(values.shape[0])])
    dt = np.diff(times)
    accelerations = []
    for frame in range(2, values.shape[0]):
        velocity_previous = (aligned[frame - 1] - aligned[frame - 2]) / dt[frame - 2]
        velocity_current = (aligned[frame] - aligned[frame - 1]) / dt[frame - 1]
        accelerations.append(
            (velocity_current - velocity_previous) / ((dt[frame - 2] + dt[frame - 1]) / 2)
        )
    acceleration_array = np.asarray(accelerations, dtype=float)
    acceleration_rmse = float(np.sqrt(np.mean(acceleration_array**2)))
    return IdentityResolutionResult(
        assignments,
        aligned,
        float(best_cost),
        score_margin,
        acceleration_rmse,
        len(ranked),
        status,
    )


@dataclass
class _Track:
    identity: int
    x: np.ndarray
    p: np.ndarray
    hits: int = 1
    streak: int = 1
    misses: int = 0
    confirmed: bool = False
    association_status: str = "new"
    association_cost: float | None = None
    association_margin: float | None = None


@dataclass
class _MHTHypothesis:
    """在线多假设跟踪器的一条因果路径。"""

    score: float
    tracks: list
    last_assignments: dict[int, int]
    next_id: int
    birth_count: int = 0
    clutter_count: int = 0


@dataclass
class PlanarTracker:
    """平面 CV 跟踪器，输入必须已有无歧义方位角。

    使用显式位置测量标准差及加速度过程噪声；当前不把径向 Doppler 当作
    二维全速度。已有俯仰时采用 x=R cos(el)cos(az), y=R cos(el)sin(az)；
    缺失俯仰时保持旧的平面假设。输入各帧须处于同一个固定坐标系，
    本跟踪器不自动补偿运动平台坐标变换，也不估计高度。
    """

    measurement_std_m: float = 5.0
    acceleration_std_mps2: float = 2.0
    initial_velocity_std_mps: float = 30.0
    gate_chi2: float = 9.21034037197618
    association_ambiguity_margin: float = 0.25
    confirmation_hits: int = 3
    max_misses: int = 5
    _tracks: list = field(default_factory=list, init=False, repr=False)
    _next_id: int = field(default=1, init=False, repr=False)
    _last_time: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        """拒绝负方差、非法门限和生命周期参数。"""
        for name in (
            "measurement_std_m",
            "initial_velocity_std_mps",
            "gate_chi2",
            "association_ambiguity_margin",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                if name == "association_ambiguity_margin" and getattr(self, name) == 0:
                    continue
                raise ValueError(f"{name} 必须正有限")
        if self.association_ambiguity_margin < 0:
            raise ValueError("association_ambiguity_margin 必须非负有限")
        if not np.isfinite(self.acceleration_std_mps2) or self.acceleration_std_mps2 < 0:
            raise ValueError("加速度标准差必须非负有限")
        for name in ("confirmation_hits", "max_misses"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} 必须为正整数")

    def fresh(self):
        """复制参数但不复制航迹，用于每次独立 RadarRun。"""
        return PlanarTracker(**self.parameters())

    def parameters(self):
        """可序列化的模型与门限配置。"""
        return {
            name: getattr(self, name)
            for name in (
                "measurement_std_m",
                "acceleration_std_mps2",
                "initial_velocity_std_mps",
                "gate_chi2",
                "association_ambiguity_margin",
                "confirmation_hits",
                "max_misses",
            )
        }

    def update(self, detections, time_s):
        """按实际帧时间预测/关联/更新，漏检照常预测，达到 max_misses 终止。"""
        if not np.isfinite(time_s) or (self._last_time is not None and time_s <= self._last_time):
            raise ValueError("跟踪时间必须有限且严格递增")
        dt = 0 if self._last_time is None else time_s - self._last_time
        self._last_time = float(time_s)
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2) * dt
        drive = np.vstack([np.eye(2) * dt * dt / 2, np.eye(2) * dt])
        process = drive @ drive.T * self.acceleration_std_mps2**2
        observation = np.eye(2, 4)
        measurement = np.eye(2) * self.measurement_std_m**2
        measurements = []
        for detection in detections:
            if detection.azimuth_deg is None:
                continue
            if (
                not np.isfinite(detection.range_m)
                or detection.range_m < 0
                or not np.isfinite(detection.azimuth_deg)
            ):
                raise ValueError("跟踪点迹的距离与方位必须合法")
            angle = np.deg2rad(detection.azimuth_deg)
            elevation = getattr(detection, "elevation_deg", None)
            if elevation is not None and (not np.isfinite(elevation) or abs(elevation) > 90):
                raise ValueError("跟踪点迹俯仰必须在 [-90,90] 内")
            # 二维跟踪使用水平投影距离；不能把三维斜距直接当作平面距离。
            horizontal = detection.range_m * (
                1 if elevation is None else np.cos(np.deg2rad(elevation))
            )
            measurements.append(horizontal * np.array([np.cos(angle), np.sin(angle)]))
        z = np.asarray(measurements).reshape(-1, 2)
        for track in self._tracks:
            track.x = transition @ track.x
            track.p = transition @ track.p @ transition.T + process
        costs = np.full((len(self._tracks), len(z)), 1e12)
        for i, track in enumerate(self._tracks):
            innovation_cov = observation @ track.p @ observation.T + measurement
            for j, point in enumerate(z):
                residual = point - observation @ track.x
                distance = float(residual @ np.linalg.solve(innovation_cov, residual))
                if distance <= self.gate_chi2:
                    costs[i, j] = distance
        rows, columns = linear_sum_assignment(costs)
        matches = {int(i): int(j) for i, j in zip(rows, columns, strict=True) if costs[i, j] < 1e12}
        matched_points = set(matches.values())
        for i, track in enumerate(self._tracks):
            if i in matches:
                point_index = matches[i]
                assigned_cost = float(costs[i, point_index])
                row_alternatives = costs[i].copy()
                row_alternatives[point_index] = np.inf
                column_alternatives = costs[:, point_index].copy()
                column_alternatives[i] = np.inf
                alternatives = np.concatenate(
                    (
                        row_alternatives[row_alternatives < 1e12],
                        column_alternatives[column_alternatives < 1e12],
                    )
                )
                margin = (
                    None if alternatives.size == 0 else float(np.min(alternatives) - assigned_cost)
                )
                ambiguous = margin is not None and margin <= self.association_ambiguity_margin
                track.association_status = "ambiguous" if ambiguous else "associated"
                track.association_cost = assigned_cost
                track.association_margin = margin
                innovation_cov = observation @ track.p @ observation.T + measurement
                gain = np.linalg.solve(innovation_cov, observation @ track.p).T
                track.x += gain @ (z[point_index] - observation @ track.x)
                residual = np.eye(4) - gain @ observation
                # Joseph 形式维持有限精度下的协方差半正定。
                track.p = residual @ track.p @ residual.T + gain @ measurement @ gain.T
                track.hits += 1
                track.streak += 1
                track.misses = 0
                track.confirmed |= track.streak >= self.confirmation_hits
            else:
                track.misses += 1
                track.streak = 0
                track.association_status = "missed"
                track.association_cost = None
                track.association_margin = None
        self._tracks = [t for t in self._tracks if t.misses < self.max_misses]
        for j, point in enumerate(z):
            if j not in matched_points:
                covariance = np.diag(
                    [self.measurement_std_m**2] * 2 + [self.initial_velocity_std_mps**2] * 2
                )
                self._tracks.append(
                    _Track(
                        self._next_id,
                        np.r_[point, [0.0, 0.0]],
                        covariance,
                        confirmed=self.confirmation_hits == 1,
                        association_status="new",
                    )
                )
                self._next_id += 1
        return tuple(
            TrackEstimate(
                t.identity,
                float(time_s),
                tuple(t.x[:2]),
                tuple(t.x[2:]),
                tuple(tuple(float(v) for v in row) for row in t.p),
                "coasting"
                if t.confirmed and t.misses
                else ("confirmed" if t.confirmed else "tentative"),
                t.hits,
                t.misses,
                t.association_status,
                t.association_cost,
                t.association_margin,
            )
            for t in self._tracks
        )

    def snapshot(self):
        """序列化航迹与模型，不使用 pickle。"""
        return {
            "parameters": self.parameters(),
            "next_id": self._next_id,
            "last_time": self._last_time,
            "tracks": [
                {
                    "identity": t.identity,
                    "x": t.x.tolist(),
                    "p": t.p.tolist(),
                    "hits": t.hits,
                    "streak": t.streak,
                    "misses": t.misses,
                    "confirmed": t.confirmed,
                    "association_status": t.association_status,
                    "association_cost": t.association_cost,
                    "association_margin": t.association_margin,
                }
                for t in self._tracks
            ],
        }

    @classmethod
    def restore(cls, snapshot):
        """从可信、匹配版本的运行检查点恢复。"""
        tracker = cls(**snapshot["parameters"])
        tracker._next_id = snapshot["next_id"]
        tracker._last_time = snapshot["last_time"]
        for saved in snapshot["tracks"]:
            saved = dict(saved)
            saved.setdefault("association_status", "new")
            saved.setdefault("association_cost", None)
            saved.setdefault("association_margin", None)
            saved["x"], saved["p"] = np.asarray(saved["x"], float), np.asarray(saved["p"], float)
            if (
                saved["x"].shape != (4,)
                or saved["p"].shape != (4, 4)
                or not np.isfinite(saved["x"]).all()
                or not np.isfinite(saved["p"]).all()
            ):
                raise ValueError("跟踪检查点状态无效")
            tracker._tracks.append(_Track(**saved))
        return tracker


@dataclass
class MultiHypothesisPlanarTracker:
    """有界在线多假设平面跟踪器。

    该节点在每个 CPI 只使用当前及过去量测，保留累计代价最低的有限条
    关联路径。输入是带 `range_m`、`azimuth_deg` 的检测对象，输出仍为
    `TrackEstimate`，因此可以直接接入 `RadarRun`、检查点和运动先验。

    `max_hypotheses` 控制跨 CPI 的路径预算，`max_assignment_candidates`
    控制单个父路径的枚举预算。每条路径都使用二维常速度模型的马氏残差；
    未匹配量测可在 `max_tracks` 未满时建立新航迹；未确认航迹使用更严格的
    `tentative_max_misses` 阈值（未设置时沿用 `max_misses`），确认后才使用
    `max_misses` 生命周期。当前实现不估计目标数，也不使用未来 CPI；当最优与
    次优路径代价间隔不足时，只把受影响的航迹标成 `ambiguous`。
    """

    measurement_std_m: float = 5.0
    acceleration_std_mps2: float = 2.0
    initial_velocity_std_mps: float = 30.0
    gate_chi2: float = 9.21034037197618
    association_ambiguity_margin: float = 0.25
    confirmation_hits: int = 3
    max_misses: int = 5
    max_hypotheses: int = 16
    max_assignment_candidates: int = 64
    max_tracks: int = 8
    miss_penalty: float = 6.0
    birth_penalty: float = 6.0
    tentative_max_misses: int | None = None
    clutter_penalty: float | None = None
    birth_ratio_db: float | None = None
    _hypotheses: list = field(default_factory=list, init=False, repr=False)
    _next_id: int = field(default=1, init=False, repr=False)
    _last_time: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        """校验有限路径预算和 Kalman 物理参数。"""
        for name in (
            "measurement_std_m",
            "initial_velocity_std_mps",
            "gate_chi2",
            "miss_penalty",
            "birth_penalty",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须正有限")
        if not np.isfinite(self.acceleration_std_mps2) or self.acceleration_std_mps2 < 0:
            raise ValueError("加速度标准差必须非负有限")
        if self.association_ambiguity_margin < 0 or not np.isfinite(
            self.association_ambiguity_margin
        ):
            raise ValueError("association_ambiguity_margin 必须非负有限")
        if self.tentative_max_misses is not None and (
            isinstance(self.tentative_max_misses, bool)
            or not isinstance(self.tentative_max_misses, int)
            or self.tentative_max_misses < 1
        ):
            raise ValueError("tentative_max_misses 必须为正整数或 None")
        if self.clutter_penalty is not None and (
            not np.isfinite(self.clutter_penalty) or self.clutter_penalty < 0
        ):
            raise ValueError("clutter_penalty 必须为非负有限数或 None")
        if self.birth_ratio_db is not None and not np.isfinite(self.birth_ratio_db):
            raise ValueError("birth_ratio_db 必须为有限数或 None")
        for name in (
            "confirmation_hits",
            "max_misses",
            "max_hypotheses",
            "max_assignment_candidates",
            "max_tracks",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} 必须为正整数")

    def fresh(self):
        """复制配置但清空所有路径，用于独立 `RadarRun`。"""
        parameters = self.parameters()
        parameters.pop("kind", None)
        return type(self)(**parameters)

    def parameters(self):
        """返回可写入运行快照的算法身份和路径预算。"""
        return {
            "kind": "multi_hypothesis",
            "measurement_std_m": self.measurement_std_m,
            "acceleration_std_mps2": self.acceleration_std_mps2,
            "initial_velocity_std_mps": self.initial_velocity_std_mps,
            "gate_chi2": self.gate_chi2,
            "association_ambiguity_margin": self.association_ambiguity_margin,
            "confirmation_hits": self.confirmation_hits,
            "max_misses": self.max_misses,
            "tentative_max_misses": self.tentative_max_misses,
            "max_hypotheses": self.max_hypotheses,
            "max_assignment_candidates": self.max_assignment_candidates,
            "max_tracks": self.max_tracks,
            "miss_penalty": self.miss_penalty,
            "birth_penalty": self.birth_penalty,
            "clutter_penalty": self.clutter_penalty,
            "birth_ratio_db": self.birth_ratio_db,
        }

    @staticmethod
    def _measurements(detections):
        """把检测极坐标转换成固定 xy 平面坐标，并保留背景比 dB。"""
        measurements = []
        quality = []
        for detection in detections:
            if detection.azimuth_deg is None:
                continue
            if (
                not np.isfinite(detection.range_m)
                or detection.range_m < 0
                or not np.isfinite(detection.azimuth_deg)
            ):
                raise ValueError("跟踪点迹的距离与方位必须合法")
            angle = np.deg2rad(detection.azimuth_deg)
            elevation = getattr(detection, "elevation_deg", None)
            if elevation is not None and (not np.isfinite(elevation) or abs(elevation) > 90):
                raise ValueError("跟踪点迹俯仰必须在 [-90,90] 内")
            horizontal = detection.range_m * (
                1 if elevation is None else np.cos(np.deg2rad(elevation))
            )
            measurements.append(horizontal * np.array([np.cos(angle), np.sin(angle)]))
            ratio_db = getattr(detection, "background_ratio_db", None)
            quality.append(np.nan if ratio_db is None else float(ratio_db))
        return (
            np.asarray(measurements, dtype=float).reshape(-1, 2),
            np.asarray(quality, dtype=float).reshape(-1),
        )

    def _birth_actions(self, unmatched, capacity, quality_db):
        """枚举新生/杂波动作，并按累计代价保留有限候选。"""
        unmatched = tuple(int(index) for index in unmatched)
        if not unmatched:
            return [((), 0.0)]
        eligible = tuple(
            index
            for index in unmatched
            if self.birth_ratio_db is None
            or (np.isfinite(quality_db[index]) and quality_db[index] >= self.birth_ratio_db)
        )
        capacity = max(0, int(capacity))
        if self.clutter_penalty is None:
            birth_indices = eligible[:capacity]
            return [(birth_indices, self.birth_penalty * len(birth_indices))]
        candidates = []
        counts = range(min(capacity, len(eligible)) + 1)
        counts = sorted(
            counts,
            key=lambda count: (
                self.birth_penalty * count + self.clutter_penalty * (len(unmatched) - count)
            ),
        )
        for count in counts:
            clutter_count = len(unmatched) - count
            cost = self.birth_penalty * count + self.clutter_penalty * clutter_count
            remaining = self.max_assignment_candidates - len(candidates)
            for birth_indices in islice(combinations(eligible, count), remaining):
                candidates.append((birth_indices, float(cost)))
            if len(candidates) >= self.max_assignment_candidates:
                break
        candidates.sort(key=lambda item: (item[1], item[0]))
        return candidates[: self.max_assignment_candidates]

    def _new_track(self, point, identity):
        """根据首次位置创建未确认或立即确认的航迹。"""
        covariance = np.diag(
            [self.measurement_std_m**2] * 2 + [self.initial_velocity_std_mps**2] * 2
        )
        return _Track(
            identity,
            np.r_[point, [0.0, 0.0]],
            covariance,
            confirmed=self.confirmation_hits == 1,
            association_status="new",
        )

    def _predict(self, track, dt):
        """按二维常速度模型预测一条路径中的航迹。"""
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2) * dt
        drive = np.vstack([np.eye(2) * dt * dt / 2, np.eye(2) * dt])
        process = drive @ drive.T * self.acceleration_std_mps2**2
        track.x = transition @ track.x
        track.p = transition @ track.p @ transition.T + process

    def _cost_matrix(self, tracks, measurements):
        """计算门控后的马氏代价；大于门限的单元保持不可分配。"""
        observation = np.eye(2, 4)
        measurement = np.eye(2) * self.measurement_std_m**2
        costs = np.full((len(tracks), len(measurements)), 1e12)
        for i, track in enumerate(tracks):
            innovation_cov = observation @ track.p @ observation.T + measurement
            for j, point in enumerate(measurements):
                residual = point - observation @ track.x
                distance = float(residual @ np.linalg.solve(innovation_cov, residual))
                if distance <= self.gate_chi2:
                    costs[i, j] = distance
        return costs

    def _assignment_candidates(self, costs):
        """枚举有限的一对一分配，并保留最低代价候选。"""
        n_tracks, n_measurements = costs.shape
        if n_tracks == 0:
            return [((), 0.0)]
        options = []
        for row in costs:
            valid = np.flatnonzero(row < 1e12)
            valid = valid[np.argsort(row[valid])]
            options.append([int(index) for index in valid[:4]] + [-1])
        candidates = []

        def visit(track_index, used, assignment, score):
            if track_index == n_tracks:
                candidates.append((tuple(assignment), float(score)))
                return
            for measurement_index in options[track_index]:
                if measurement_index < 0:
                    visit(
                        track_index + 1,
                        used,
                        assignment + [-1],
                        score + self.miss_penalty,
                    )
                elif measurement_index not in used:
                    visit(
                        track_index + 1,
                        used | {measurement_index},
                        assignment + [measurement_index],
                        score + costs[track_index, measurement_index],
                    )

        visit(0, set(), [], 0.0)
        candidates.sort(key=lambda item: item[1])
        return candidates[: self.max_assignment_candidates]

    @staticmethod
    def _clone_track(track):
        """复制一条路径状态，避免不同假设共享可变数组。"""
        return _Track(
            track.identity,
            track.x.copy(),
            track.p.copy(),
            track.hits,
            track.streak,
            track.misses,
            track.confirmed,
            track.association_status,
            track.association_cost,
            track.association_margin,
        )

    def _apply_assignment(self, predicted, assignment, measurements, next_id, costs, birth_indices):
        """更新一条路径并处理漏检、航迹终止和未匹配量测。"""
        observation = np.eye(2, 4)
        measurement = np.eye(2) * self.measurement_std_m**2
        tracks = []
        matched = set()
        last_assignments = {}
        for index, source in enumerate(predicted):
            track = self._clone_track(source)
            measurement_index = assignment[index]
            if measurement_index >= 0:
                matched.add(measurement_index)
                point = measurements[measurement_index]
                innovation_cov = observation @ track.p @ observation.T + measurement
                gain = np.linalg.solve(innovation_cov, observation @ track.p).T
                track.x += gain @ (point - observation @ track.x)
                residual = np.eye(4) - gain @ observation
                track.p = residual @ track.p @ residual.T + gain @ measurement @ gain.T
                track.hits += 1
                track.streak += 1
                track.misses = 0
                track.confirmed |= track.streak >= self.confirmation_hits
                track.association_status = "associated"
                track.association_cost = float(costs[index, measurement_index])
                last_assignments[track.identity] = measurement_index
            else:
                track.misses += 1
                track.streak = 0
                track.association_status = "missed"
                track.association_cost = None
                track.association_margin = None
                last_assignments[track.identity] = -1
            miss_limit = self.max_misses
            if not track.confirmed and self.tentative_max_misses is not None:
                miss_limit = self.tentative_max_misses
            if track.misses < miss_limit:
                tracks.append(track)
        unmatched = [index for index in range(len(measurements)) if index not in matched]
        birth_indices = set(int(index) for index in birth_indices)
        # 只有真正写入路径的航迹才计入出生代价；达到 max_tracks 后被丢弃的
        # 量测属于当前容量边界，不能把未发生的出生也加进累计代价。
        birth_count = 0
        for measurement_index in unmatched:
            if len(tracks) >= self.max_tracks:
                break
            if measurement_index not in birth_indices:
                continue
            point = measurements[measurement_index]
            tracks.append(self._new_track(point, next_id))
            last_assignments[next_id] = measurement_index
            next_id += 1
            birth_count += 1
        return tracks, last_assignments, next_id, birth_count, len(unmatched) - birth_count

    def _output(self, hypothesis, score_margin):
        """把最佳路径转换为公共 `TrackEstimate`，并标注路径歧义。"""
        alternatives = self._hypotheses[1:] if len(self._hypotheses) > 1 else ()
        outputs = []
        for track in sorted(hypothesis.tracks, key=lambda item: item.identity):
            assignment = hypothesis.last_assignments.get(track.identity, -2)
            differs = any(
                alternative.last_assignments.get(track.identity, -2) != assignment
                for alternative in alternatives
            )
            if (
                score_margin is not None
                and score_margin <= self.association_ambiguity_margin
                and differs
            ):
                status = "ambiguous"
            else:
                status = track.association_status
            outputs.append(
                TrackEstimate(
                    track.identity,
                    float(self._last_time),
                    tuple(track.x[:2]),
                    tuple(track.x[2:]),
                    tuple(tuple(float(v) for v in row) for row in track.p),
                    "coasting"
                    if track.confirmed and track.misses
                    else ("confirmed" if track.confirmed else "tentative"),
                    track.hits,
                    track.misses,
                    status,
                    track.association_cost,
                    score_margin,
                )
            )
        return tuple(outputs)

    def diagnostics(self):
        """返回当前最佳路径的出生、杂波和候选路径统计。"""
        if not self._hypotheses:
            return {
                "hypothesis_count": 0,
                "birth_count": 0,
                "clutter_count": 0,
                "score": None,
                "score_margin": None,
            }
        margin = (
            None
            if len(self._hypotheses) < 2
            else float(self._hypotheses[1].score - self._hypotheses[0].score)
        )
        best = self._hypotheses[0]
        return {
            "hypothesis_count": len(self._hypotheses),
            "birth_count": best.birth_count,
            "clutter_count": best.clutter_count,
            "score": float(best.score),
            "score_margin": margin,
        }

    def update(self, detections, time_s):
        """用当前帧扩展因果路径，并返回累计代价最低分支。"""
        if not np.isfinite(time_s) or (self._last_time is not None and time_s <= self._last_time):
            raise ValueError("跟踪时间必须有限且严格递增")
        measurements, quality_db = self._measurements(detections)
        if self._last_time is None:
            actions = self._birth_actions(range(len(measurements)), self.max_tracks, quality_db)
            hypotheses = []
            for birth_indices, action_score in actions:
                initial_score = (
                    0.0
                    if self.clutter_penalty is None and self.birth_ratio_db is None
                    else action_score
                )
                tracks = []
                last_assignments = {}
                next_id = self._next_id
                for measurement_index in birth_indices:
                    tracks.append(self._new_track(measurements[measurement_index], next_id))
                    last_assignments[next_id] = measurement_index
                    next_id += 1
                hypotheses.append(
                    _MHTHypothesis(
                        initial_score,
                        tracks,
                        last_assignments,
                        next_id,
                        len(tracks),
                        len(measurements) - len(tracks),
                    )
                )
            hypotheses.sort(key=lambda item: item.score)
            self._hypotheses = hypotheses[: self.max_hypotheses]
            self._next_id = max(item.next_id for item in self._hypotheses)
            self._last_time = float(time_s)
            return self._output(self._hypotheses[0], None)

        dt = float(time_s - self._last_time)
        expanded = []
        for hypothesis in self._hypotheses:
            predicted = [self._clone_track(track) for track in hypothesis.tracks]
            for track in predicted:
                self._predict(track, dt)
            costs = self._cost_matrix(predicted, measurements)
            for assignment, assignment_score in self._assignment_candidates(costs):
                unmatched = [index for index in range(len(measurements)) if index not in assignment]
                actions = self._birth_actions(
                    unmatched,
                    self.max_tracks - len(predicted),
                    quality_db,
                )
                for birth_indices, action_score in actions:
                    (
                        tracks,
                        last_assignments,
                        next_id,
                        birth_count,
                        clutter_count,
                    ) = self._apply_assignment(
                        predicted,
                        assignment,
                        measurements,
                        hypothesis.next_id,
                        costs,
                        birth_indices,
                    )
                    expanded.append(
                        _MHTHypothesis(
                            hypothesis.score + assignment_score + action_score,
                            tracks,
                            last_assignments,
                            next_id,
                            birth_count,
                            clutter_count,
                        )
                    )
        if not expanded:
            raise RuntimeError("在线多假设关联没有可行路径")
        expanded.sort(key=lambda item: item.score)
        self._hypotheses = expanded[: self.max_hypotheses]
        self._next_id = max(item.next_id for item in self._hypotheses)
        self._last_time = float(time_s)
        score_margin = (
            None
            if len(self._hypotheses) < 2
            else float(self._hypotheses[1].score - self._hypotheses[0].score)
        )
        return self._output(self._hypotheses[0], score_margin)

    @staticmethod
    def _track_snapshot(track):
        """把内部航迹转换为 JSON 数值。"""
        return {
            "identity": track.identity,
            "x": track.x.tolist(),
            "p": track.p.tolist(),
            "hits": track.hits,
            "streak": track.streak,
            "misses": track.misses,
            "confirmed": track.confirmed,
            "association_status": track.association_status,
            "association_cost": track.association_cost,
            "association_margin": track.association_margin,
        }

    @staticmethod
    def _restore_track(saved):
        """校验并恢复单条航迹。"""
        saved = dict(saved)
        saved.setdefault("association_status", "new")
        saved.setdefault("association_cost", None)
        saved.setdefault("association_margin", None)
        saved["x"], saved["p"] = np.asarray(saved["x"], float), np.asarray(saved["p"], float)
        if (
            saved["x"].shape != (4,)
            or saved["p"].shape != (4, 4)
            or not np.isfinite(saved["x"]).all()
            or not np.isfinite(saved["p"]).all()
        ):
            raise ValueError("多假设跟踪检查点状态无效")
        return _Track(**saved)

    def snapshot(self):
        """保存全部候选路径，保证暂停和恢复不丢失因果分支。"""
        return {
            "parameters": self.parameters(),
            "next_id": self._next_id,
            "last_time": self._last_time,
            "hypotheses": [
                {
                    "score": hypothesis.score,
                    "next_id": hypothesis.next_id,
                    "last_assignments": {
                        str(key): value for key, value in hypothesis.last_assignments.items()
                    },
                    "tracks": [self._track_snapshot(track) for track in hypothesis.tracks],
                    "birth_count": hypothesis.birth_count,
                    "clutter_count": hypothesis.clutter_count,
                }
                for hypothesis in self._hypotheses
            ],
        }

    @classmethod
    def restore(cls, snapshot):
        """从匹配参数的检查点恢复全部多假设路径。"""
        tracker = cls(
            **{key: value for key, value in snapshot["parameters"].items() if key != "kind"}
        )
        tracker._next_id = int(snapshot["next_id"])
        tracker._last_time = snapshot["last_time"]
        hypotheses = []
        for saved in snapshot.get("hypotheses", []):
            hypotheses.append(
                _MHTHypothesis(
                    float(saved["score"]),
                    [cls._restore_track(track) for track in saved["tracks"]],
                    {int(key): int(value) for key, value in saved["last_assignments"].items()},
                    int(saved["next_id"]),
                    int(saved.get("birth_count", 0)),
                    int(saved.get("clutter_count", 0)),
                )
            )
        tracker._hypotheses = hypotheses
        return tracker
