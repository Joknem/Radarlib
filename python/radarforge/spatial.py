"""空间处理协议与独立节点：快拍范围、协方差和测角各自负责一个步骤。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .arrays import UniformLinearArray
from .data import ChannelDescriptor, RangeProfileBlock, freeze, plain, readonly
from .stages import StatelessStage


def ula_from_channels(channels):
    """从已标定的 +y 等距通道恢复 ULA；其他阵型返回 None。"""
    if len(channels) < 2 or any(
        c.kind not in {"rx", "virtual"} or not c.calibrated or c.position_m is None
        for c in channels
    ):
        return None
    positions = np.array([c.position_m for c in channels])
    relative = positions - positions[0]
    spacing = np.diff(relative[:, 1])
    if (
        not np.allclose(relative[:, [0, 2]], 0, atol=1e-12)
        or spacing[0] <= 0
        or not np.allclose(spacing, spacing[0], rtol=1e-10, atol=1e-12)
    ):
        return None
    return UniformLinearArray(len(channels), float(spacing[0]))


@dataclass(frozen=True, slots=True)
class SpatialSnapshots:
    """只读空间快拍 X[M,K]，每列为同时刻或同一复数 Doppler 单元。

    selection 记录实际脉冲时间或 Doppler/距离索引；K 仅表示列数，不宣称
    各列独立。doppler_associated 表示选区是否仅属于被检测的 Doppler 单元。
    用户选择额外邻居时必须明确记录，不能把它们当作新增独立试验。
    """

    data: np.ndarray
    channels: tuple[ChannelDescriptor, ...]
    fc_hz: float
    phase_convention: str
    iq_unit: str
    scope: str
    selection: Mapping = field(default_factory=dict)
    doppler_associated: bool = False

    def __post_init__(self):
        """校验空间轴与物理语义，复制样本防止插件修改共享观测。"""
        data = np.asarray(self.data)
        channels = tuple(self.channels)
        if (
            data.ndim != 2
            or 0 in data.shape
            or not np.iscomplexobj(data)
            or not np.isfinite(data).all()
            or len(channels) != data.shape[0]
            or not all(isinstance(c, ChannelDescriptor) for c in channels)
            or len({c.channel_id for c in channels}) != len(channels)
        ):
            raise ValueError("空间快拍必须为通道匹配、有限非空的复数 (M,K)")
        if (
            self.phase_convention not in {"receive", "conjugated"}
            or not np.isfinite(self.fc_hz)
            or self.fc_hz <= 0
            or not isinstance(self.iq_unit, str)
            or not self.iq_unit
            or not isinstance(self.scope, str)
            or not self.scope
            or not isinstance(self.doppler_associated, bool)
        ):
            raise ValueError("空间快拍必须声明载频、相位、单位、范围及 Doppler 关联状态")
        object.__setattr__(self, "data", readonly(data, np.complex128))
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "selection", freeze(self.selection))

    def describe(self):
        """只输出 JSON 元数据，不复制快拍样本到运行清单。"""
        return {
            "shape": list(self.data.shape),
            "channels": [c.channel_id for c in self.channels],
            "fc_hz": self.fc_hz,
            "phase_convention": self.phase_convention,
            "iq_unit": self.iq_unit,
            "scope": self.scope,
            "selection": plain(self.selection),
            "doppler_associated": self.doppler_associated,
            "independent_snapshots": None,
        }


def _indices(value, size, name):
    if value is None:
        return np.arange(size)
    indices = np.asarray(value)
    if (
        indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= size)
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError(f"{name} 必须为范围内严格递增的非空整数索引")
    return indices


@dataclass(frozen=True)
class SnapshotSelector(StatelessStage):
    """选择快拍；rdm_cell、range_pulses 或显式 Doppler 邻域。

    邻域固定一个距离单元、截取 ±doppler_radius 个频率格；边缘截断并记录
    实际索引。加窗导致邻居相关，不能把邻域宽度当作有效独立快拍数。
    pulse_indices 只用于 range_pulses，channel_indices 可选择已标定子阵。
    planar_smoothing_shape=(rows, columns) 用于规则平面阵列：把所有平移子阵
    的列拼接后交给普通协方差，元数据会标出拼接列不代表独立观测。
    """

    mode: str = "rdm_cell"
    channel_indices: tuple[int, ...] | None = None
    pulse_indices: tuple[int, ...] | None = None
    doppler_radius: int = 0
    planar_smoothing_shape: tuple[int, int] | None = None

    def __post_init__(self):
        """拒绝互相矛盾的选区设置。"""
        if self.mode not in {"rdm_cell", "range_pulses", "rdm_neighborhood"}:
            raise ValueError("快拍范围必须为 rdm_cell、range_pulses 或 rdm_neighborhood")
        if (
            isinstance(self.doppler_radius, bool)
            or not isinstance(self.doppler_radius, int)
            or self.doppler_radius < 0
            or (self.mode != "rdm_neighborhood" and self.doppler_radius != 0)
            or (self.mode == "rdm_neighborhood" and self.doppler_radius == 0)
            or (self.mode != "range_pulses" and self.pulse_indices is not None)
        ):
            raise ValueError("快拍的脉冲索引/邻域半径与 mode 不匹配")
        for name in ("channel_indices", "pulse_indices"):
            value = getattr(self, name)
            if value is not None:
                _indices(value, np.iinfo(np.int64).max, name)
                object.__setattr__(self, name, tuple(int(v) for v in value))
        if self.planar_smoothing_shape is not None:
            shape = tuple(self.planar_smoothing_shape)
            if len(shape) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 2 for v in shape
            ):
                raise ValueError("planar_smoothing_shape 必须是两个至少为 2 的整数")
            object.__setattr__(self, "planar_smoothing_shape", tuple(int(v) for v in shape))

    def describe(self):
        """声明不改变 IQ 单位与相位的选区契约。"""
        return {
            **super().describe(),
            "contract": {"input": "range_profile", "output": "spatial_snapshots"},
            "planar_smoothing_shape": self.planar_smoothing_shape,
        }

    @staticmethod
    def _planar_grid(channels):
        """把已标定通道恢复为二维规则网格，返回网格索引和位置投影。"""
        positions = np.asarray([c.position_m for c in channels], dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
            raise ValueError("二维空间平滑需要每个通道都有有限三维坐标")
        centered = positions - positions.mean(axis=0)
        _, singular, basis = np.linalg.svd(centered, full_matrices=False)
        tolerance = max(float(singular[0]) * 1e-10, 1e-12)
        if singular[1] <= tolerance or singular[2] > tolerance:
            raise ValueError("二维空间平滑需要共面且具有两个独立方向的规则阵列")
        # 正方形阵列的 PCA 主方向并不唯一，直接使用它会把网格旋转成
        # 菱形。优先从最近邻位移恢复正交晶格基；非规则旋转阵列再退回 PCA。
        relative = positions - positions[0]
        distances = np.linalg.norm(relative[:, None, :] - relative[None, :, :], axis=2)
        positive = distances[distances > tolerance]
        nearest = float(np.min(positive)) if positive.size else 0.0
        vectors = []
        if nearest > 0:
            for row in range(len(positions)):
                for column in range(len(positions)):
                    if row == column or not np.isclose(
                        distances[row, column], nearest, rtol=1e-7, atol=1e-10
                    ):
                        continue
                    vector = positions[column] - positions[row]
                    vectors.append(vector / np.linalg.norm(vector))
        grid_basis = None
        for first in vectors:
            for second in vectors:
                if abs(float(first @ second)) < 1e-7:
                    grid_basis = np.stack((first, second))
                    break
            if grid_basis is not None:
                break
        if grid_basis is None:
            grid_basis = basis[:2]
        projected = (positions - positions.mean(axis=0)) @ grid_basis.T
        axes = []
        indices = []
        for axis in range(2):
            values = np.sort(projected[:, axis])
            unique = []
            for value in values:
                if not unique or not np.isclose(value, unique[-1], rtol=1e-8, atol=1e-10):
                    unique.append(float(value))
            unique = np.asarray(unique)
            if len(unique) < 2:
                raise ValueError("二维空间平滑每个方向至少需要两个阵元")
            spacing = np.diff(unique)
            if not np.allclose(spacing, spacing[0], rtol=1e-7, atol=1e-10):
                raise ValueError("二维空间平滑需要两个方向等间距的笛卡尔网格")
            location = np.rint((projected[:, axis] - unique[0]) / spacing[0]).astype(int)
            if not np.allclose(
                projected[:, axis], unique[0] + location * spacing[0], rtol=1e-7, atol=1e-10
            ):
                raise ValueError("通道位置不能映射到同一二维规则网格")
            axes.append(unique)
            indices.append(location)
        grid = np.full((len(axes[0]), len(axes[1])), -1, dtype=int)
        for channel, (row, column) in enumerate(zip(indices[0], indices[1], strict=True)):
            if grid[row, column] != -1:
                raise ValueError("二维空间平滑网格存在重复位置")
            grid[row, column] = channel
        if np.any(grid < 0):
            raise ValueError("二维空间平滑网格存在缺失阵元")
        return grid, projected

    def _apply_planar_smoothing(self, data, channels, selection):
        """沿二维平移子阵拼接快拍，等价于标准二维空间平滑协方差平均。

        每个子阵保留同一相对几何；不同平移只引入每列的公共相位，拼接后
        由普通样本协方差自动完成子阵平均。因此 n_snapshots 记录拼接列数，
        但 selection 明确标出这些列来自同一原始快拍，避免误认为独立样本。
        """
        rows, columns = self.planar_smoothing_shape
        grid, _ = self._planar_grid(channels)
        if rows > grid.shape[0] or columns > grid.shape[1]:
            raise ValueError("planar_smoothing_shape 不能超过实际阵列网格")
        subarrays = []
        for row in range(grid.shape[0] - rows + 1):
            for column in range(grid.shape[1] - columns + 1):
                subarrays.append(grid[row : row + rows, column : column + columns].ravel())
        first = subarrays[0]
        smoothed = np.concatenate([data[index, :] for index in subarrays], axis=1)
        smoothed_channels = tuple(channels[int(index)] for index in first)
        selection = {
            **selection,
            "planar_spatial_smoothing": {
                "grid_shape": [int(grid.shape[0]), int(grid.shape[1])],
                "subarray_shape": [rows, columns],
                "subarray_count": len(subarrays),
                "original_snapshot_columns": int(data.shape[1]),
                "covariance_average": "translated_subarrays_concatenated",
                "independent_snapshots": None,
            },
        }
        return smoothed, smoothed_channels, selection

    def process(self, block: RangeProfileBlock, state, context):
        """读取真实观测；上下文提供复数 RDM 和检测单元，不含目标真值。"""
        channels = _indices(self.channel_indices, block.data.shape[0], "channel_indices")
        if not block.channel_coherent:
            raise ValueError("空间快拍需要已确认的通道相干性")
        r, d = context["range_bin"], context["doppler_bin"]
        selection = {"range_bin": int(r), "range_m": float(block.range_axis_m[r])}
        if self.mode == "range_pulses":
            if "channel_time_offsets_s" in block.acquisition:
                raise ValueError("TDM 的 range_pulses 含 Tx 时间偏移；请使用同步空间快拍")
            pulses = _indices(self.pulse_indices, block.data.shape[1], "pulse_indices")
            if not block.validity[np.ix_(channels, pulses, [r])].all():
                raise ValueError("选定快拍范围含无效观测")
            data = block.data[np.ix_(channels, pulses, [r])][..., 0]
            selection.update(
                pulse_indices=pulses.tolist(),
                pulse_times_s=block.pulse_times_s[pulses].tolist(),
                time_reference=plain(block.time_reference),
            )
            associated = False
        else:
            if not block.validity[channels, :, r].all():
                raise ValueError("选定 RDM 快拍含未完整观测的距离单元")
            rdm = context["rdm"]
            bins = np.arange(
                max(0, d - self.doppler_radius), min(rdm.data.shape[1], d + self.doppler_radius + 1)
            )
            data = rdm.data[np.ix_(channels, bins, [r])][..., 0]
            selection.update(
                doppler_bins=bins.tolist(),
                doppler_hz=rdm.doppler_axis_hz[bins].tolist(),
                doppler_implementation=context.get("doppler_implementation"),
            )
            associated = len(bins) == 1
        selected_channels = tuple(block.channels[i] for i in channels)
        if self.planar_smoothing_shape is not None:
            data, selected_channels, selection = self._apply_planar_smoothing(
                data, selected_channels, selection
            )
        return SpatialSnapshots(
            data,
            selected_channels,
            block.acquisition["fc_hz"],
            block.phase_convention,
            block.calibration["iq_unit"],
            self.mode,
            selection,
            associated,
        )


@dataclass(frozen=True, slots=True)
class CovarianceResult:
    """只读 Hermitian 半正定二阶矩及统计范围；loading 是实际加入的功率。

    默认不减慢时间均值，避免删去静止目标。n_snapshots 是原始列数；
    平滑子阵和前后向平均不改写它，也不宣称新增独立观测。
    """

    matrix: np.ndarray
    n_snapshots: int
    effective_elements: int
    loading: float
    metadata: Mapping = field(default_factory=dict)
    noise_matrix: np.ndarray | None = None
    noise_metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        """插件边界拒绝错误尺寸、非 Hermitian 或显著负特征值。"""
        matrix = np.asarray(self.matrix)
        if (
            isinstance(self.n_snapshots, bool)
            or not isinstance(self.n_snapshots, (int, np.integer))
            or self.n_snapshots < 1
            or isinstance(self.effective_elements, bool)
            or not isinstance(self.effective_elements, (int, np.integer))
            or self.effective_elements < 2
            or matrix.shape != (self.effective_elements, self.effective_elements)
            or not np.isfinite(matrix).all()
            or not np.isfinite(self.loading)
            or self.loading < 0
        ):
            raise ValueError("协方差尺寸、快拍数、有效阵元数或加载功率无效")
        scale = max(float(np.max(abs(matrix))), np.finfo(float).tiny)
        if np.max(abs(matrix - matrix.conj().T)) > 1e-10 * scale:
            raise ValueError("协方差必须为 Hermitian 矩阵")
        eigenvalues = np.linalg.eigvalsh(matrix)
        if eigenvalues[0] < -1e-10 * scale:
            raise ValueError("协方差必须半正定")
        object.__setattr__(self, "matrix", readonly(matrix, np.complex128))
        object.__setattr__(self, "metadata", freeze(self.metadata))
        if self.noise_matrix is not None:
            from .spatial_noise import validate_noise_matrix

            noise = validate_noise_matrix(self.noise_matrix, self.effective_elements)
            object.__setattr__(self, "noise_matrix", readonly(noise, np.complex128))
        elif self.noise_metadata:
            raise ValueError("噪声参考描述需要同时提供 noise_matrix")
        object.__setattr__(self, "noise_metadata", freeze(self.noise_metadata))

    def describe(self):
        """输出孔径、加载与特征值诊断；特征值不自动解释为信号源数。"""
        return {
            "n_snapshots": int(self.n_snapshots),
            "effective_elements": int(self.effective_elements),
            "loading": float(self.loading),
            "eigenvalues": np.linalg.eigvalsh(self.matrix).tolist(),
            "metadata": plain(self.metadata),
            **(
                {
                    "noise_reference": {
                        "matrix_real": self.noise_matrix.real.tolist(),
                        "matrix_imag": self.noise_matrix.imag.tolist(),
                        "condition_number": float(np.linalg.cond(self.noise_matrix)),
                        "metadata": plain(self.noise_metadata),
                    }
                }
                if self.noise_matrix is not None
                else {}
            ),
        }


@dataclass(frozen=True)
class SampleCovariance(StatelessStage):
    """独立样本二阶矩节点；相对加载量为系数乘 trace(R)/L。"""

    diagonal_loading: float = 0.0
    forward_backward: bool = False
    smoothing_elements: int | None = None

    def __post_init__(self):
        """无需样本即可检查的选项在配置阶段拒绝。"""
        if not np.isfinite(self.diagonal_loading) or self.diagonal_loading < 0:
            raise ValueError("对角加载系数必须非负有限")
        if not isinstance(self.forward_backward, bool):
            raise ValueError("forward_backward 必须为布尔值")
        if self.smoothing_elements is not None and (
            isinstance(self.smoothing_elements, bool)
            or not isinstance(self.smoothing_elements, int)
            or self.smoothing_elements < 2
        ):
            raise ValueError("空间平滑长度必须为至少 2 的整数")

    def describe(self):
        """声明输出单位为输入复幅度单位的平方。"""
        return {
            **super().describe(),
            "contract": {"input": "spatial_snapshots", "output": "spatial_covariance"},
        }

    def process(self, snapshots: SpatialSnapshots, state, context):
        """构造二阶矩并记录真实选区；平滑只接受 ULA。"""
        from dataclasses import replace

        from .advanced import estimate_covariance

        if (self.forward_backward or self.smoothing_elements is not None) and ula_from_channels(
            snapshots.channels
        ) is None:
            raise ValueError("空间平滑和前后向平均需要已标定的 ULA")
        result = estimate_covariance(
            snapshots.data,
            diagonal_loading=self.diagonal_loading,
            forward_backward=self.forward_backward,
            smoothing_elements=self.smoothing_elements,
            backend=context.get("matrix_backend"),
        )
        backend = context.get("matrix_backend")
        return replace(
            result,
            metadata={
                "snapshots": snapshots.describe(),
                "demean": False,
                "forward_backward": self.forward_backward,
                "smoothing_subarrays": int(
                    snapshots.selection.get("planar_spatial_smoothing", {}).get(
                        "subarray_count", snapshots.data.shape[0] - result.effective_elements + 1
                    )
                ),
                "power_unit": f"abs({snapshots.iq_unit})^2",
                "estimator": self.describe(),
                **(
                    {"compute_backend": backend.report(include_timings=False)}
                    if backend is not None
                    else {}
                ),
            },
        )


@dataclass(frozen=True)
class SpatialAngleEstimator(StatelessStage):
    """消费协方差的 ULA 测角节点；源数来自显式配置或独立 source_count。"""

    algorithm: str = "bartlett"
    n_sources: int | str = 1

    def __post_init__(self):
        """在运行前拒绝未知算法和非法源数。"""
        if self.algorithm not in {"bartlett", "mvdr", "music", "root_music", "esprit"}:
            raise ValueError("未知空间测角算法")
        if self.n_sources != "auto" and (
            isinstance(self.n_sources, bool)
            or not isinstance(self.n_sources, int)
            or self.n_sources < 1
        ):
            raise ValueError("n_sources 必须为正整数或 auto，不能读取仿真目标数量")
        if self.n_sources == "auto" and self.algorithm == "bartlett":
            raise ValueError("Bartlett 不使用源数；请选择需要阶数的测角器")

    def describe(self):
        """显式声明协方差输入，区别于旧的数组快拍回调。"""
        return {
            **super().describe(),
            "contract": {"input": "spatial_covariance", "output": "angle_result"},
        }

    def process(self, covariance: CovarianceResult, state, context):
        """调用共同数值核，不重新选取快拍、不重新估计协方差。"""
        from .advanced import angle_from_covariance

        count = self.n_sources
        if count == "auto":
            from .results import BartlettResult
            from .source_count import SourceCountEstimate

            estimate = context.get("source_count")
            if not isinstance(estimate, SourceCountEstimate):
                raise ValueError("自动测角需要 source_count 节点的源数估计")
            count = estimate.n_sources
            if count is None or count == 0:
                # 保留无候选的诊断产品；不能把 0/未知悄悄强制成一个源。
                return BartlettResult(
                    np.array([]),
                    np.array([]),
                    covariance.n_snapshots,
                    context["phase_convention"],
                    self.algorithm,
                    "angles",
                    np.array([]),
                )
        return angle_from_covariance(
            covariance,
            context["array"],
            context["fc_hz"],
            context["scan_angles_deg"],
            algorithm=self.algorithm,
            n_sources=count,
            phase_convention=context["phase_convention"],
            backend=context.get("matrix_backend"),
        )
