"""空间噪声参考：从观测训练区估计背景，保持原始通道与导向矢量语义。"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import eigh

from .spatial import CovarianceResult, _indices
from .stages import StatelessStage


class NoiseReferenceUnavailable(ValueError):
    """某检测点无可用训练背景；保留检测并停止该点空间估计，禁止静默回退。"""

    def __init__(self, status, message, metadata=None):
        """保存可序列化原因；配置/协议错误仍使用普通 ValueError。"""
        super().__init__(message)
        self.status = status
        self.metadata = metadata or {}


@dataclass(frozen=True)
class TrainingScreen:
    """观测训练区的一致性筛选，不将工程门限解释为污染概率或虚警率。

    功率用逐距离 log10(trace) 的中位数作参考；空间形状用单位迹矩阵的
    Frobenius medoid 作参考。两者均要求多数训练格代表同一背景。全部
    训练格受到相同污染时无法识别；筛选通过也不证明与 CUT 背景一致。
    """

    policy: str = "reject"
    max_power_deviation_db: float = 6.0
    max_shape_distance: float = 0.5
    min_training_cells: int = 3
    min_cell_snapshots: int = 16
    max_rejected_fraction: float = 0.4

    def __post_init__(self):
        """显式固定门限与最少数据量；不会根据被检目标真值调整参数。"""
        if self.policy not in {"reject", "trim"}:
            raise ValueError("训练筛选 policy 必须为 reject 或 trim")
        for name in ("min_training_cells", "min_cell_snapshots"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 3:
                raise ValueError(f"{name} 必须为至少 3 的整数")
        if (
            not np.isfinite(self.max_power_deviation_db)
            or self.max_power_deviation_db <= 0
            or not np.isfinite(self.max_shape_distance)
            or not 0 < self.max_shape_distance <= np.sqrt(2)
            or not np.isfinite(self.max_rejected_fraction)
            or not 0 <= self.max_rejected_fraction < 0.5
        ):
            raise ValueError("训练筛选功率/形状门限或允许剔除比例无效")

    def select(self, matrices, range_indices, sample_columns):
        """返回保留掩码与逐格诊断；失败抛出带诊断的局部不可用异常。

        matrices 为 (训练距离数,通道数,通道数) 的实际观测二阶矩。
        sample_columns 是每格参与统计的列数，不保证这些列相互独立。
        """
        values = np.asarray(matrices, dtype=np.complex128)
        indices = np.asarray(range_indices)
        if (
            values.ndim != 3
            or values.shape[1] != values.shape[2]
            or values.shape[1] < 1
            or indices.shape != (len(values),)
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0)
            or len(np.unique(indices)) != len(indices)
            or not np.isfinite(values).all()
            or isinstance(sample_columns, bool)
            or not isinstance(sample_columns, int)
            or sample_columns < 1
        ):
            raise ValueError("训练筛选需要有限逐格方阵、唯一距离索引和正整数样本列数")
        meta = {
            "method": "power-shape-medoid-v1",
            "policy": self.policy,
            "candidate_indices": indices.tolist(),
            "sample_columns_per_cell": sample_columns,
            "max_power_deviation_db": self.max_power_deviation_db,
            "max_shape_distance": self.max_shape_distance,
            "min_training_cells": self.min_training_cells,
            "min_cell_snapshots": self.min_cell_snapshots,
            "max_rejected_fraction": self.max_rejected_fraction,
            "calibrated_probability": None,
            "majority_homogeneous_assumed": True,
            "contamination_proven_absent": False,
        }

        def unavailable(status, message):
            meta["status"] = status
            raise NoiseReferenceUnavailable(status, message, {"screening": meta})

        if len(values) < self.min_training_cells or sample_columns < self.min_cell_snapshots:
            unavailable("insufficient_training", "训练格数或每格样本列数不足，不能执行一致性筛选")
        # 逐格缩放后求迹，避免尺度很大/很小时比值上溢或下溢。
        scales = np.max(abs(values), axis=(1, 2))
        scaled = values / np.where(scales > 0, scales, 1)[:, None, None]
        if np.max(abs(scaled - scaled.conj().transpose(0, 2, 1))) > 1e-10:
            raise ValueError("训练二阶矩必须为 Hermitian")
        if np.linalg.eigvalsh(scaled).min() < -1e-10:
            raise ValueError("训练二阶矩必须为半正定")
        traces = np.trace(scaled, axis1=1, axis2=2).real
        positive = (traces > 0) & (scales > 0)
        if not positive.any():
            unavailable("degenerate_training", "训练区没有非零背景功率")
        log_power = np.full(len(values), np.nan)
        log_power[positive] = 10 * (np.log10(scales[positive]) + np.log10(traces[positive]))
        relative = log_power - np.median(log_power[positive])
        power_ok = positive & (abs(relative) <= self.max_power_deviation_db)
        distance = np.full(len(values), np.nan)
        accepted = power_ok.copy()
        if power_ok.any():
            shape = scaled[power_ok] / traces[power_ok, None, None]
            # 逐中心计算距离，不分配 N×N 距离表；内存为 O(N M²)。
            scores = np.array([np.linalg.norm(shape - x, axis=(1, 2)).sum() for x in shape])
            winner = int(np.argmin(scores))
            distance[power_ok] = np.linalg.norm(shape - shape[winner], axis=(1, 2))
            accepted &= np.nan_to_num(distance, nan=np.inf) <= self.max_shape_distance
            meta["shape_reference_range_index"] = int(indices[power_ok][winner])
        meta.update(
            power_deviation_db=[float(x) if np.isfinite(x) else None for x in relative],
            shape_distance=[float(x) if np.isfinite(x) else None for x in distance],
            power_rejected_indices=indices[~power_ok].tolist(),
            shape_rejected_indices=indices[power_ok & ~accepted].tolist(),
            proposed_indices=indices[accepted].tolist(),
            rejected_indices=indices[~accepted].tolist(),
            rejected_fraction=float(np.mean(~accepted)),
        )
        if not accepted.all() and self.policy == "reject":
            unavailable("inconsistent_training", "训练功率或空间结构不一致；按 reject 策略停止测角")
        if np.mean(~accepted) > self.max_rejected_fraction:
            unavailable(
                "excessive_training_rejection", "可疑训练比例超过上限，不能假定剩余区域代表背景"
            )
        if accepted.sum() < self.min_training_cells:
            unavailable("insufficient_training", "筛选后训练格不足，停止空间估计")
        meta["status"] = "consistent" if accepted.all() else "trimmed"
        return accepted, meta


def validate_noise_matrix(matrix, elements, *, max_condition=1e8):
    """校验同一阵元基底上的正定背景功率矩阵；不静默补加载或截负特征值。"""
    noise = np.asarray(matrix, dtype=np.complex128)
    if (
        noise.shape != (elements, elements)
        or not np.isfinite(noise).all()
        or not np.isfinite(max_condition)
        or max_condition < 1
    ):
        raise ValueError("噪声参考尺寸、数值或条件数上限无效")
    scale = float(np.max(abs(noise)))
    if scale == 0 or np.max(abs(noise - noise.conj().T)) > 1e-10 * scale:
        raise ValueError("噪声参考必须为非零 Hermitian 正定矩阵")
    eigenvalues = np.linalg.eigvalsh(noise / scale)
    if eigenvalues[0] <= 0 or eigenvalues[-1] / eigenvalues[0] > max_condition:
        raise ValueError("噪声参考奇异或病态；增加训练样本或显式配置收缩")
    return noise


def with_noise_covariance(covariance, noise_matrix, *, metadata=None):
    """给观测二阶矩附加同基底、同处理级的背景矩阵，不改写观测或其加载。

    noise_matrix 必须对应相同通道顺序、相位约定和空间平滑；可来自观测
    训练区或用户独立标定。默认标为有限参考，不宣称已知真实噪声。
    """
    if not isinstance(covariance, CovarianceResult):
        raise TypeError("噪声参考只接受 CovarianceResult")
    if covariance.noise_matrix is not None:
        raise ValueError("协方差已有噪声参考，不能重复覆盖")
    return replace(
        covariance,
        noise_matrix=noise_matrix,
        noise_metadata={"origin": "supplied_reference", "estimated": True, **(metadata or {})},
    )


def spatial_eigensystem(covariance, *, backend=None):
    """返回升序特征值和子空间；有参考时解 R₀v=λNv，且 vᴴNv=1。

    R₀ 扣除已知数值加载。广义特征值无量纲，v 是白化噪声基映回物理坐标
    的向量；MUSIC 使用 vᴴa，ESPRIT 必须先用 N v 恢复物理信号子空间。
    不能直接对白化阵元施加 ULA 平移关系。
    """
    if covariance.noise_matrix is None:
        if backend is None:
            return np.linalg.eigh(covariance.matrix)
        return backend.eigh(covariance.matrix)
    raw = covariance.matrix - covariance.loading * np.eye(covariance.effective_elements)
    if backend is not None:
        backend.note_fallback("generalized_eigh:scipy")
    return eigh(raw, covariance.noise_matrix)


@dataclass(frozen=True)
class RangeNoiseReference(StatelessStage):
    """按显式距离索引选实际训练区，逐距离累积矩阵而非展开大型训练数组。

    自动排除被检单元及 ±guard_bins；无效训练样本不进入统计。默认不减
    均值；可选 screening 在平均、空间平滑和收缩之前筛选训练格。
    shrinkage 向等功率白背景收缩；sample_columns 不是独立样本数。
    """

    range_indices: tuple[int, ...]
    guard_bins: int = 2
    shrinkage: float = 0.0
    max_condition: float = 1e8
    screening: TrainingScreen | dict | None = None

    def __post_init__(self):
        """固定训练选区与数值策略，不依据仿真目标自动选干净区域。"""
        if self.range_indices is None:
            raise ValueError("range_indices 必须显式提供非空训练距离索引")
        indices = _indices(self.range_indices, np.iinfo(np.int64).max, "range_indices")
        object.__setattr__(self, "range_indices", tuple(int(x) for x in indices))
        if isinstance(self.screening, dict):
            object.__setattr__(self, "screening", TrainingScreen(**self.screening))
        if self.screening is not None and not isinstance(self.screening, TrainingScreen):
            raise TypeError("screening 必须为 TrainingScreen 或参数字典")
        if (
            isinstance(self.guard_bins, bool)
            or not isinstance(self.guard_bins, int)
            or self.guard_bins < 0
            or not np.isfinite(self.shrinkage)
            or not 0 <= self.shrinkage <= 1
            or not np.isfinite(self.max_condition)
            or not 1 <= self.max_condition <= 1e8
        ):
            raise ValueError("训练保护区、收缩系数或条件数上限无效")

    def describe(self):
        """声明二阶矩到带背景参考的二阶矩；实际观测矩阵保持不变。"""
        return {
            **super().describe(),
            "contract": {"input": "spatial_covariance", "output": "spatial_covariance"},
        }

    def process(self, covariance, state, context):
        """读取相同处理级、通道与脉冲/频率选区，不读取精确噪声或目标列表。"""
        block, snapshots = context["block"], context["snapshots"]
        indices = _indices(self.range_indices, block.data.shape[2], "range_indices")
        cut = context["range_bin"]
        selected = indices[abs(indices - cut) > self.guard_bins]
        channels = [block.channels.index(c) for c in snapshots.channels]
        m, length = len(channels), covariance.effective_elements
        if length < m and covariance.metadata.get("smoothing_subarrays") != m - length + 1:
            raise ValueError("降维协方差需要明确的 ULA 空间平滑，不能猜测用户投影")
        history_window = context.get("spatial_history")
        history_selection = None
        if snapshots.scope.startswith("history_"):
            from .spatial_history import SpatialHistoryWindow

            if not isinstance(history_window, SpatialHistoryWindow):
                raise ValueError("历史背景参考需要同一 CPI 的空间历史窗口")
            history_selection = snapshots.selection["history"]["frames"]
            columns = np.arange(snapshots.data.shape[1])
            data = None
        elif snapshots.scope == "range_pulses":
            columns = _indices(
                snapshots.selection.get("pulse_indices"), block.data.shape[1], "pulse_indices"
            )
            data = block.data
        elif snapshots.scope in {"rdm_cell", "rdm_neighborhood"}:
            columns = _indices(
                snapshots.selection.get("doppler_bins"),
                context["rdm"].data.shape[1],
                "doppler_bins",
            )
            data = context["rdm"].data
        else:
            raise ValueError("用户快拍范围需要自定义 noise_reference 节点")
        matrix = np.zeros((m, m), complex)
        cells = []
        used, rejected = [], []
        for r in selected:
            if history_selection is not None:
                x = history_window.read(int(r), history_selection)
                valid = x is not None
            else:
                valid = (
                    block.validity[np.ix_(channels, columns, [r])].all()
                    if snapshots.scope == "range_pulses"
                    else block.validity[channels, :, r].all()
                )
                x = data[np.ix_(channels, columns, [r])][..., 0]
            if not valid:
                rejected.append(int(r))
                continue
            cell = (x @ x.conj().T) / len(columns)
            matrix += cell
            if self.screening is not None:
                cells.append(cell)
            used.append(int(r))
        if not used:
            raise NoiseReferenceUnavailable(
                "no_training_cells",
                "保护区和有效性筛选后没有噪声训练距离单元",
                {
                    "range_indices": [],
                    "invalid_indices": rejected,
                    "guard_excluded_indices": indices[
                        abs(indices - cut) <= self.guard_bins
                    ].tolist(),
                    "node": self.describe(),
                },
            )
        screening_meta = None
        if self.screening is not None:
            try:
                accepted, screening_meta = self.screening.select(cells, used, len(columns))
            except NoiseReferenceUnavailable as error:
                error.metadata.update(
                    range_indices=used,
                    range_m=block.range_axis_m[used].tolist(),
                    invalid_indices=rejected,
                    guard_excluded_indices=indices[abs(indices - cut) <= self.guard_bins].tolist(),
                    node=self.describe(),
                )
                raise
            matrix = sum(cell for cell, keep in zip(cells, accepted, strict=True) if keep)
            used = [r for r, keep in zip(used, accepted, strict=True) if keep]
        matrix /= len(used)
        matrix = sum(matrix[i : i + length, i : i + length] for i in range(m - length + 1)) / (
            m - length + 1
        )
        if covariance.metadata.get("forward_backward", False):
            matrix = (matrix + matrix[::-1, ::-1].conj()) / 2
        matrix = (1 - self.shrinkage) * matrix + self.shrinkage * np.trace(
            matrix
        ).real / length * np.eye(length)
        try:
            validate_noise_matrix(matrix, length, max_condition=self.max_condition)
        except ValueError as error:
            raise NoiseReferenceUnavailable(
                "ill_conditioned_reference",
                str(error),
                {
                    "range_indices": used,
                    "sample_columns": len(used) * len(columns),
                    "eigenvalues": np.linalg.eigvalsh(matrix).tolist(),
                    "node": self.describe(),
                    "screening": screening_meta,
                },
            ) from error
        return with_noise_covariance(
            covariance,
            matrix,
            metadata={
                "origin": "observed_range_training",
                "estimated": True,
                "range_indices": used,
                "range_m": block.range_axis_m[used].tolist(),
                "guard_excluded_indices": indices[abs(indices - cut) <= self.guard_bins].tolist(),
                "invalid_indices": rejected,
                "columns": columns.tolist(),
                "scope": snapshots.scope,
                "history_selection": history_selection,
                "channel_ids": [c.channel_id for c in snapshots.channels],
                "sample_columns": len(used) * len(columns),
                "independent_samples": None,
                "phase_convention": snapshots.phase_convention,
                "iq_unit": snapshots.iq_unit,
                "forward_backward": covariance.metadata.get("forward_backward", False),
                "smoothing_subarrays": m - length + 1,
                "shrinkage": self.shrinkage,
                "contamination_checked": self.screening is not None,
                "screening": screening_meta,
                "node": self.describe(),
            },
        )
