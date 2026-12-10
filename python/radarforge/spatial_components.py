"""同一距离—Doppler 单元的多方向拟合与点迹分解，不读取仿真真值。"""

from dataclasses import dataclass, replace

import numpy as np

from .association import AngleAssociation, _metric_inputs, _thresholds, associate_doppler_cell
from .component_background import (
    ComponentBackground,
    component_description,
    normalize_component_background,
)
from .spatial_noise import NoiseReferenceUnavailable
from .stages import StatelessStage


def _component_thresholds(min_component_ratio_db, max_dynamic_range_db):
    """门限是显式工程判据，不将候选选择后的统计量宣称为虚警概率。"""
    for value in (min_component_ratio_db, max_dynamic_range_db):
        if (
            isinstance(value, bool)
            or not np.isscalar(value)
            or not np.isrealobj(value)
            or not np.isfinite(value)
        ):
            raise ValueError("分量门限必须为有限实数")
    if min_component_ratio_db < 0 or not 0 < max_dynamic_range_db <= 120:
        raise ValueError("分量残差比门限至少 0 dB，保留动态范围必须在 (0,120] dB")


def resolve_spatial_components(
    sample,
    array,
    fc_hz,
    candidate_angles_deg,
    *,
    phase_convention="receive",
    min_component_ratio_db=10.0,
    max_dynamic_range_db=30.0,
    max_residual_fraction=0.2,
    max_condition=30.0,
    noise_covariance=None,
):
    """从一个 (M,) 复数通道向量筛选多个方向，返回 AngleAssociation。

    先联合最小二乘拟合所有 K 个上游候选，再以残差估计空间白背景尺度：
    sigma²=||z-Aŝ||²/(M-K)，系数噪声尺度为 sigma²·diag((AᴴA)⁻¹)。
    候选需同时通过分量/残差噪声比和相对最强分量的动态范围门限。
    使用 SVD 计算噪声增益；数值下限为 eps·mean(|z|²)，避免无噪声时除零。

    K 必须小于 M，并通过阵列无歧义、条件数和整体残差检查。候选来自观测估计，
    残差还可能含模型失配，因此返回比值是诊断量，不是已标定 SNR、Pfa 或概率。
    coefficient_power 与本级 IQ 平方同单位；多个分量功率不等于相干总功率。
    显式提供 noise_covariance 时必须为相同 RDM 级、通道顺序的背景矩阵；
    样本与导向共同白化，残差和条件数均在该度量下计算。只使用背景形状，
    功率尺度仍由残差估计；数据选择后的分量比仍需独立统计标定。
    """
    _component_thresholds(min_component_ratio_db, max_dynamic_range_db)
    fitted = associate_doppler_cell(
        sample,
        array,
        fc_hz,
        candidate_angles_deg,
        phase_convention=phase_convention,
        max_residual_fraction=max_residual_fraction,
        max_condition=max_condition,
        noise_covariance=noise_covariance,
    )
    fitted = replace(
        fitted,
        method="spatial_components_residual_v1"
        if noise_covariance is None
        else "spatial_components_weighted_residual_v1",
    )
    if fitted.status not in {"associated", "ambiguous"}:
        return fitted
    z = np.asarray(sample, complex)
    a = array.steering_vector(
        np.asarray(fitted.candidate_angles_deg), fc_hz, phase_convention=phase_convention
    )
    z, a, _ = _metric_inputs(z, a, noise_covariance)
    return _resolve_fitted_components(z, a, fitted, min_component_ratio_db, max_dynamic_range_db)


def _resolve_fitted_components(z, a, fitted, min_component_ratio_db, max_dynamic_range_db):
    """在共同拟合证据上检查分量；二维仅扩展配对方向，不改变统计量定义。"""
    if fitted.status not in {"associated", "ambiguous"}:
        return fitted
    _, singular, vh = np.linalg.svd(a, full_matrices=False)
    # V diag(1/s²) Vᴴ 的对角元，避免显式形成病态正规方程再求逆。
    gain = np.sum(abs(vh.conj().T / singular) ** 2, axis=1)
    degrees = len(z) - len(fitted.candidate_angles_deg)
    energy = float(np.vdot(z, z).real)
    noise = max(
        fitted.residual_fraction * energy / degrees,
        np.finfo(float).eps * energy / len(z),
    )
    variance = noise * gain
    power = np.asarray(fitted.coefficient_power)
    ratio_db = 10 * (np.log10(np.maximum(power, np.finfo(float).tiny)) - np.log10(variance))
    accepted = np.flatnonzero(
        (ratio_db >= min_component_ratio_db)
        & (power >= power.max() * 10 ** (-max_dynamic_range_db / 10))
        & (power > 0)
    )
    # 点迹顺序按实际角度排序，与候选数组的枚举顺序和强弱顺序无关。
    indices = tuple(
        sorted(
            map(int, accepted),
            key=lambda i: (
                fitted.candidate_angles_deg[i],
                0
                if fitted.candidate_elevations_deg is None
                else fitted.candidate_elevations_deg[i],
            ),
        )
    )
    return replace(
        fitted,
        status="resolved_multiple"
        if len(indices) > 1
        else "associated"
        if indices
        else "no_supported_components",
        selected_index=indices[0] if len(indices) == 1 else None,
        component_indices=indices,
        component_noise_power=tuple(variance),
        component_ratio_db=tuple(ratio_db),
        residual_degrees_of_freedom=degrees,
    )


@dataclass(frozen=True)
class SpatialCellResolver(StatelessStage):
    """association 替换节点：将单元内通过检查的方向输出为独立点迹。"""

    min_component_ratio_db: float = 10.0
    max_dynamic_range_db: float = 30.0
    max_residual_fraction: float = 0.2
    max_condition: float = 30.0
    background: ComponentBackground | dict | None = None

    def __post_init__(self):
        """构造阶段拒绝非法门限；阵列、相位和候选在处理时检查。"""
        _component_thresholds(self.min_component_ratio_db, self.max_dynamic_range_db)
        _thresholds(6.0, self.max_residual_fraction, self.max_condition)
        object.__setattr__(self, "background", normalize_component_background(self.background))

    def describe(self):
        """声明输出兼容关联契约，以及点迹可能多于输入检测单元。"""
        return component_description(
            {
                **super().describe(),
                "contract": {"input": "angle_result", "output": "angle_association"},
                "multiple_components": True,
                "background_model": "spatial_white_residual_diagnostic",
            },
            self.background,
        )

    def process(self, spectrum, state, context):
        """只用测角所选通道的当前复数 RDM；TDM 需要先完成通道时间补偿。"""
        block, snapshots = context["block"], context["snapshots"]
        if "channel_time_offsets_s" in block.acquisition and not block.acquisition.get(
            "tdm_motion_compensation", False
        ):
            raise ValueError("TDM 多方向点迹需要先完成 Doppler 通道时间补偿")
        indices = [block.channels.index(c) for c in snapshots.channels]
        noise, metadata = None, None
        if self.background is not None and context["angle_candidates_deg"]:
            try:
                noise, metadata = self.background.estimate(context)
            except NoiseReferenceUnavailable as error:
                return AngleAssociation(
                    tuple(context["angle_candidates_deg"]),
                    "background_unavailable",
                    method="spatial_components_weighted_residual_v1",
                    background_metadata={
                        "status": error.status,
                        "message": str(error),
                        "reference": error.metadata,
                    },
                )
        result = resolve_spatial_components(
            context["rdm"].data[indices, context["doppler_bin"], context["range_bin"]],
            context["array"],
            context["fc_hz"],
            context["angle_candidates_deg"],
            phase_convention=context["phase_convention"],
            min_component_ratio_db=self.min_component_ratio_db,
            max_dynamic_range_db=self.max_dynamic_range_db,
            max_residual_fraction=self.max_residual_fraction,
            max_condition=self.max_condition,
            noise_covariance=noise,
        )
        return (
            result
            if metadata is None
            else replace(
                result, background_metadata={**(result.background_metadata or {}), **metadata}
            )
        )
