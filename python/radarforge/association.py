"""观测驱动的角度—Doppler 关联；候选方向来自上游估计，不读取目标真值。"""

from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np

from .arrays import UniformLinearArray
from .data import freeze, plain
from .power import SPEED_OF_LIGHT_MPS
from .stages import StatelessStage


@dataclass(frozen=True, slots=True)
class AngleAssociation:
    """一个检测单元的候选关联证据；功率比不是 SNR 或关联概率。

    coefficient_power 是 A s≈z 中各候选系数的模方，与本级 IQ 平方同单位。
    associated 仅表示存在通过显式门控的主导候选，不表示单元中只有一个源。
    """

    candidate_angles_deg: tuple[float, ...]
    status: str
    selected_index: int | None = None
    coefficient_power: tuple[float, ...] | None = None
    residual_fraction: float | None = None
    dominance_db: float | None = None
    condition_number: float | None = None
    method: str = "spatial_least_squares_v1"
    component_indices: tuple[int, ...] = ()
    component_noise_power: tuple[float, ...] | None = None
    component_ratio_db: tuple[float, ...] | None = None
    residual_degrees_of_freedom: int | None = None
    candidate_elevations_deg: tuple[float, ...] | None = None
    background_metadata: Mapping | None = None

    def __post_init__(self):
        """拒绝越界指派与缺少证据的已关联状态，适用于外部插件边界。"""
        angles = np.asarray(self.candidate_angles_deg, float)
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("关联方法必须有非空实现名称")
        limit = 90 if self.candidate_elevations_deg is None else 180
        if angles.ndim != 1 or not np.isfinite(angles).all() or np.any(abs(angles) > limit):
            raise ValueError("关联候选必须为有限的一维可见方位角")
        if self.candidate_elevations_deg is not None:
            elevations = np.asarray(self.candidate_elevations_deg, float)
            if (
                elevations.shape != angles.shape
                or not np.isfinite(elevations).all()
                or np.any(abs(elevations) >= 90)
            ):
                raise ValueError("二维关联的俯仰必须与方位逐个配对，且在 (-90,90) 内")
            object.__setattr__(
                self, "candidate_elevations_deg", tuple(float(v) for v in elevations)
            )
        if self.status not in {
            "associated",
            "no_candidates",
            "no_energy",
            "ill_conditioned",
            "ambiguous",
            "model_mismatch",
            "spatial_aliasing",
            "resolved_multiple",
            "no_supported_components",
            "background_unavailable",
        }:
            raise ValueError("未知角度关联状态")
        if self.selected_index is not None and (
            type(self.selected_index) is not int or not 0 <= self.selected_index < len(angles)
        ):
            raise ValueError("关联索引超出候选范围")
        if (self.status == "associated") != (self.selected_index is not None):
            raise ValueError("仅 associated 状态允许给出选中候选")
        indices = tuple(self.component_indices)
        if len(set(indices)) != len(indices) or any(
            type(i) is not int or not 0 <= i < len(angles) for i in indices
        ):
            raise ValueError("分量索引必须是候选范围内的不重复整数")
        if self.status == "resolved_multiple" and len(indices) < 2:
            raise ValueError("多方向点迹至少需要两个通过检查的分量")
        if indices and not (
            self.status == "resolved_multiple"
            or (self.status == "associated" and indices == (self.selected_index,))
        ):
            raise ValueError("分量索引与关联状态不一致")
        object.__setattr__(self, "component_indices", indices)
        if self.coefficient_power is not None:
            power = np.asarray(self.coefficient_power, float)
            if power.shape != angles.shape or not np.isfinite(power).all() or np.any(power < 0):
                raise ValueError("关联系数功率必须与候选同形、非负有限")
            object.__setattr__(self, "coefficient_power", tuple(float(v) for v in power))
        for name in ("residual_fraction", "dominance_db", "condition_number"):
            value = getattr(self, name)
            if value is not None and (
                not np.isscalar(value) or not np.isfinite(value) or value < 0
            ):
                raise ValueError(f"关联指标 {name} 必须非负有限或缺失")
        if self.residual_fraction is not None and self.residual_fraction > 1 + 1e-12:
            raise ValueError("最小二乘残差能量比例不能大于 1")
        if self.status in {"associated", "resolved_multiple"} and (
            self.coefficient_power is None
            or self.residual_fraction is None
            or self.condition_number is None
        ):
            raise ValueError("已关联结果必须保留拟合证据")
        for name in ("component_noise_power", "component_ratio_db"):
            value = getattr(self, name)
            if value is not None:
                values = np.asarray(value, float)
                if (
                    values.shape != angles.shape
                    or not np.isfinite(values).all()
                    or (name == "component_noise_power" and np.any(values <= 0))
                ):
                    raise ValueError("分量统计必须与候选同形、有限，噪声尺度须为正")
                object.__setattr__(self, name, tuple(float(v) for v in values))
        if self.residual_degrees_of_freedom is not None and (
            type(self.residual_degrees_of_freedom) is not int
            or self.residual_degrees_of_freedom < 1
        ):
            raise ValueError("分量残差自由度必须为正整数")
        if indices and any(
            getattr(self, name) is None
            for name in (
                "component_noise_power",
                "component_ratio_db",
                "residual_degrees_of_freedom",
            )
        ):
            raise ValueError("多方向分量必须保留残差统计证据")
        object.__setattr__(self, "candidate_angles_deg", tuple(float(v) for v in angles))
        if self.background_metadata is not None:
            if not isinstance(self.background_metadata, Mapping):
                raise TypeError("分解背景诊断必须为映射")
            object.__setattr__(self, "background_metadata", freeze(self.background_metadata))

    @property
    def azimuth_deg(self):
        """只在关联通过时返回主导候选角，其他状态返回 None。"""
        return (
            None if self.selected_index is None else self.candidate_angles_deg[self.selected_index]
        )

    def describe(self):
        """返回可保存的数值诊断；不存在无穷功率比或伪造的置信概率。"""
        return {
            **{
                f.name: getattr(self, f.name)
                for f in fields(self)
                if f.name != "background_metadata"
            },
            **(
                {"background_metadata": plain(self.background_metadata)}
                if self.background_metadata is not None
                else {}
            ),
            "azimuth_deg": self.azimuth_deg,
            "resolved_angles_deg": [self.candidate_angles_deg[i] for i in self.component_indices],
            **(
                {
                    "elevation_deg": self.elevation_deg,
                    "resolved_directions_deg": [
                        [self.candidate_angles_deg[i], self.candidate_elevations_deg[i]]
                        for i in self.component_indices
                    ],
                }
                if self.candidate_elevations_deg is not None
                else {}
            ),
        }

    @property
    def elevation_deg(self):
        """二维关联通过时返回与选中方位配对的俯仰，旧一维关联保持缺失。"""
        return (
            None
            if self.selected_index is None or self.candidate_elevations_deg is None
            else self.candidate_elevations_deg[self.selected_index]
        )


def _thresholds(min_dominance_db, max_residual_fraction, max_condition):
    values = (min_dominance_db, max_residual_fraction, max_condition)
    if any(
        isinstance(x, bool) or not np.isscalar(x) or not np.isrealobj(x) or not np.isfinite(x)
        for x in values
    ):
        raise ValueError("关联门控必须为有限实数")
    if min_dominance_db <= 0 or not 0 <= max_residual_fraction < 1 or max_condition < 1:
        raise ValueError("关联功率优势需大于 0 dB，残差门限在 [0,1)，条件数门限至少为 1")


def associate_doppler_cell(
    sample,
    array,
    fc_hz,
    candidate_angles_deg,
    *,
    phase_convention="receive",
    min_dominance_db=6.0,
    max_residual_fraction=0.2,
    max_condition=30.0,
    noise_covariance=None,
):
    """从复数通道向量关联一个 Doppler 单元，不改变距离/频率或上游候选。

    A 的列为候选方向的单位阵元响应，最小二乘解 s=min||z-As||₂。
    拒绝欠定、栅瓣、病态、残差过大或主次功率差不足的情况。此门控是模型
    一致性规则，没有经过概率标定；未知/相关背景下不能解释成置信度。
    """
    _thresholds(min_dominance_db, max_residual_fraction, max_condition)
    if not isinstance(array, UniformLinearArray):
        raise TypeError("关联需要 UniformLinearArray")
    z = np.asarray(sample, complex)
    if z.shape != (array.n_elements,) or not np.isfinite(z).all():
        raise ValueError("关联输入必须为有限的单个复数通道向量 (M,)")
    candidates = AngleAssociation(tuple(candidate_angles_deg), "no_candidates").candidate_angles_deg
    # 载频/相位约定也要在空候选时验证，避免非法采集描述被悄悄跳过。
    array.steering_vector(0, fc_hz, phase_convention=phase_convention)
    if not candidates:
        return AngleAssociation(candidates, "no_candidates")
    half_wave = SPEED_OF_LIGHT_MPS / (2 * fc_hz)
    if array.spacing_m > half_wave * (1 + 1e-12) or (
        array.spacing_m >= half_wave * (1 - 1e-12)
        and any(abs(theta) >= 90 - 1e-10 for theta in candidates)
    ):
        return AngleAssociation(candidates, "spatial_aliasing")
    a = array.steering_vector(np.asarray(candidates), fc_hz, phase_convention=phase_convention)
    z, a, background = _metric_inputs(z, a, noise_covariance)
    return _fit_steering(
        z,
        a,
        candidates,
        min_dominance_db=min_dominance_db,
        max_residual_fraction=max_residual_fraction,
        max_condition=max_condition,
        background_metadata=background,
    )


def _metric_inputs(z, a, noise_covariance):
    """用同一 RDM 通道基底的背景形状白化样本和导向，不形成矩阵逆。

    公共尺度先消去；给 N 乘任意正数不会改变拟合系数或残差比。
    参考功率不直接冒充已知真实噪声，后续仍由拟合残差估计尺度。
    """
    if noise_covariance is None:
        return z, a, None
    from scipy.linalg import solve_triangular

    from .spatial_noise import validate_noise_matrix

    noise = validate_noise_matrix(noise_covariance, len(z))
    scale = float(abs(noise).max())
    factor = np.linalg.cholesky(noise / scale)
    transformed = solve_triangular(factor, np.column_stack((z, a)), lower=True)
    return (
        transformed[:, 0],
        transformed[:, 1:],
        {
            "fit_metric": "inverse_background_shape",
            "condition_number": float(np.linalg.cond(noise / scale)),
            "normalization_power": scale,
            "residual_scale": "estimated_after_whitening",
            "probability_calibrated": False,
        },
    )


def _fit_steering(
    z,
    a,
    candidates,
    *,
    min_dominance_db=6.0,
    max_residual_fraction=0.2,
    max_condition=30.0,
    elevations=None,
    background_metadata=None,
):
    """在已验证的候选导向矩阵上拟合当前单元；一维和二维共用数值判据。"""

    def result(*args, **kwargs):
        if background_metadata is not None:
            kwargs.setdefault("method", "spatial_generalized_least_squares_v1")
        return AngleAssociation(
            *args,
            candidate_elevations_deg=elevations,
            background_metadata=background_metadata,
            **kwargs,
        )

    if not candidates:
        return result(candidates, "no_candidates")
    singular = np.linalg.svd(a, compute_uv=False)
    with np.errstate(over="ignore", divide="ignore"):
        ratio = float(singular[0] / singular[-1])
    condition = ratio if np.isfinite(ratio) else None
    if len(candidates) >= len(z) or condition is None or condition > max_condition:
        return result(candidates, "ill_conditioned", condition_number=condition)
    amplitude = float(abs(z).max())
    if amplitude == 0:
        return result(candidates, "no_energy", condition_number=condition)
    # 先归一化，降低幅度尺度对条件检查的影响；不显式形成 (AᴴA)⁻¹。
    normalized = z / amplitude
    coefficients, _, rank, _ = np.linalg.lstsq(a, normalized, rcond=None)
    if rank < len(candidates):
        return result(candidates, "ill_conditioned", condition_number=condition)
    power = abs(coefficients * amplitude) ** 2
    residual = float(
        np.linalg.norm(normalized - a @ coefficients) ** 2 / np.linalg.norm(normalized) ** 2
    )
    order = np.argsort(-power, kind="stable")
    runner = float(power[order[1]]) if len(order) > 1 else 0.0
    best = float(power[order[0]])
    # 单候选或零次峰时不制造 +inf；是否有足够主导性仍能用线性功率判定。
    dominance = float(10 * (np.log10(best) - np.log10(runner))) if best > 0 and runner > 0 else None
    status = (
        "model_mismatch"
        if residual > max_residual_fraction
        else "ambiguous"
        if best == 0 or (runner > 0 and dominance < min_dominance_db)
        else "associated"
    )
    return result(
        candidates,
        status,
        int(order[0]) if status == "associated" else None,
        tuple(float(v) for v in power),
        min(residual, 1.0),
        dominance,
        condition,
    )


@dataclass(frozen=True)
class AngleDopplerAssociator(StatelessStage):
    """可替换的 association 节点，将上游候选与当前复数 RDM 单元配对。"""

    min_dominance_db: float = 6.0
    max_residual_fraction: float = 0.2
    max_condition: float = 30.0

    def __post_init__(self):
        """配置阶段检查门控；实际阵列与数据由处理阶段校验。"""
        _thresholds(self.min_dominance_db, self.max_residual_fraction, self.max_condition)

    def describe(self):
        """保持显式可选，不改变未启用关联的旧处理身份。"""
        return {
            **super().describe(),
            "contract": {"input": "angle_result", "output": "angle_association"},
        }

    def process(self, spectrum, state, context):
        """读取与测角一致的通道子集；使用已完成所需 TDM 补偿的实际 RDM。"""
        block, snapshots = context["block"], context["snapshots"]
        if "channel_time_offsets_s" in block.acquisition and not block.acquisition.get(
            "tdm_motion_compensation", False
        ):
            raise ValueError("TDM 角度关联需要先完成 Doppler 通道时间补偿")
        indices = [block.channels.index(c) for c in snapshots.channels]
        sample = context["rdm"].data[indices, context["doppler_bin"], context["range_bin"]]
        return associate_doppler_cell(
            sample,
            context["array"],
            context["fc_hz"],
            context["angle_candidates_deg"],
            phase_convention=context["phase_convention"],
            min_dominance_db=self.min_dominance_db,
            max_residual_fraction=self.max_residual_fraction,
            max_condition=self.max_condition,
        )
