"""任意已标定三维阵元坐标的窄带方位／俯仰测角。

方向在通道位置所属坐标系中定义：x 前、y 左、z 上。远场接收导向矢量
a_m=exp(+j 2πfc/c · (r_m-r_0)·u)，共轭 IF 使用相反符号。
此模块不推断平台姿态，也不将局部角度伪装成世界坐标角度。
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter

from .component_background import (
    ComponentBackground,
    component_description,
    normalize_component_background,
)
from .data import readonly
from .power import SPEED_OF_LIGHT_MPS
from .results import AngleMapResult
from .spatial import CovarianceResult
from .stages import StatelessStage


def direction_vectors(azimuth_deg, elevation_deg):
    """广播角度为 (...,3) 单位方向；俯仰 ±90° 处方位退化，不接受该端点。"""
    az, el = np.broadcast_arrays(np.asarray(azimuth_deg, float), np.asarray(elevation_deg, float))
    if (
        not np.isfinite(az).all()
        or not np.isfinite(el).all()
        or np.any(abs(az) > 180)
        or np.any(abs(el) >= 90)
    ):
        raise ValueError("方位必须在 [-180,180]、俯仰在 (-90,90)，且均有限")
    az, el = np.deg2rad(az), np.deg2rad(el)
    return np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1)


@dataclass(frozen=True, slots=True)
class DirectionalArray:
    """阵元位置 [M,3]，单位 m；至少二维孔径才能联合辨识两个方向角。"""

    positions_m: np.ndarray
    rank: int = field(init=False)
    plane_normal: np.ndarray | None = field(init=False)

    def __post_init__(self):
        """检查重合阵元与孔径秩；平面法向最大绝对分量取正以固定半空间含义。"""
        p = np.asarray(self.positions_m, float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
            raise ValueError("二维测角需要至少三个有限三维阵元坐标")
        relative = p - p[0]
        if len(np.unique(relative, axis=0)) != len(p):
            raise ValueError("二维测角不接受重合阵元坐标")
        _, s, vh = np.linalg.svd(relative, full_matrices=False)
        rank = int(np.count_nonzero(s > max(s[0] * 1e-10, 1e-12)))
        if rank < 2:
            raise ValueError("线阵不能唯一辨识方位与俯仰；二维测角需要至少二维孔径")
        normal = None
        if rank == 2:
            normal = vh[-1]
            normal *= 1 if normal[np.argmax(abs(normal))] >= 0 else -1
            normal = readonly(normal)
        object.__setattr__(self, "positions_m", readonly(p))
        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "plane_normal", normal)

    def steering_vector(self, azimuth_deg, elevation_deg, fc_hz, *, phase_convention="receive"):
        """返回 [M,...角度形状]，参考通道相位为零；不包含单程/双程幅度。"""
        if (
            not np.isscalar(fc_hz)
            or not np.isfinite(fc_hz)
            or fc_hz <= 0
            or phase_convention not in {"receive", "conjugated"}
        ):
            raise ValueError("导向矢量需要正载频和明确的空间相位约定")
        u = direction_vectors(azimuth_deg, elevation_deg)
        sign = 1 if phase_convention == "receive" else -1
        phase = np.einsum("mc,...c->m...", self.positions_m - self.positions_m[0], u)
        return np.exp(sign * 2j * np.pi * fc_hz / SPEED_OF_LIGHT_MPS * phase)

    def validate_scan(self, azimuth_deg, elevation_deg, planar_side):
        """平面阵列必须显式选择法向正/负半空间，避免前后镜像被报成唯一解。"""
        if planar_side is not None and (type(planar_side) is not int or planar_side not in {-1, 1}):
            raise ValueError("planar_side 必须为 +1、-1 或 None")
        if self.rank == 2:
            if planar_side is None:
                raise ValueError("平面阵列存在前后镜像，必须显式指定 planar_side=+1 或 -1")
            az, el = np.meshgrid(azimuth_deg, elevation_deg)
            projection = direction_vectors(az, el) @ self.plane_normal
            if np.any(projection * planar_side <= 1e-8):
                raise ValueError("扫描网格跨越指定平面半空间或包含阵面切向退化方向")
        elif planar_side is not None:
            raise ValueError("非共面阵列没有唯一阵面，planar_side 应为 None")

    def describe(self, planar_side):
        """保存角度坐标系、近似与平面镜像先验，不宣称已经排除所有栅瓣。"""
        return {
            "positions_m": self.positions_m.tolist(),
            "aperture_rank": self.rank,
            "coordinate_frame": "channel_positions",
            "direction_convention": "u=(cos(el)cos(az),cos(el)sin(az),sin(el))",
            "model": "far_field_narrowband",
            "plane_normal": None if self.plane_normal is None else self.plane_normal.tolist(),
            "planar_side": planar_side,
            "mirror_ambiguity": self.rank == 2,
            "hemisphere_is_prior": self.rank == 2,
            "grating_lobes_excluded": False,
        }


def directional_array_from_channels(channels):
    """从已标定通道建立二维孔径；缺少物理描述返回 None，退化几何明确报错。"""
    if len(channels) < 3 or any(
        c.kind not in {"rx", "virtual"} or not c.calibrated or c.position_m is None
        for c in channels
    ):
        return None
    return DirectionalArray(np.array([c.position_m for c in channels]))


def _scan_axis(values, name, limit, *, closed=True):
    axis = np.asarray(values, float)
    if (
        axis.ndim != 1
        or len(axis) < 2
        or not np.isfinite(axis).all()
        or np.any(np.diff(axis) <= 0)
        or np.any(abs(axis) > limit if closed else abs(axis) >= limit)
    ):
        raise ValueError(f"{name} 必须是范围内严格递增、至少两个值的有限角度轴")
    if name == "方位" and axis[-1] - axis[0] >= 360:
        raise ValueError("方位网格不能重复 -180° 和 +180° 同一方向")
    return tuple(float(v) for v in axis)


def angle_map_from_covariance(
    covariance,
    array,
    fc_hz,
    azimuth_deg,
    elevation_deg,
    *,
    algorithm="bartlett",
    n_sources=1,
    phase_convention="receive",
    planar_side=None,
    min_peak_separation_deg=3.0,
    backend=None,
):
    """固定协方差的二维谱，形状 (E,A)；候选以 (az,el) 成对返回。

    Bartlett 为 aᴴRa/M²；MVDR 为 1/(aᴴR⁻¹a)；MUSIC 为噪声子空间
    投影倒数，支持已附加的背景协方差广义特征分解。谱峰使用球面角距离
    抑制重复峰，返回至多 n_sources 个候选。峰高不是源数证据或关联概率。
    """
    from .advanced import spatial_eigensystem

    if not isinstance(covariance, CovarianceResult) or not isinstance(array, DirectionalArray):
        raise TypeError("二维谱需要 CovarianceResult 和 DirectionalArray")
    az = _scan_axis(azimuth_deg, "方位", 180)
    el = _scan_axis(elevation_deg, "俯仰", 90, closed=False)
    if algorithm not in {"bartlett", "mvdr", "music"}:
        raise ValueError("二维测角支持 Bartlett、MVDR 和 MUSIC")
    m = len(array.positions_m)
    if covariance.effective_elements != m:
        raise ValueError("二维协方差必须保留所有选定阵元，不能沿用一维平滑子阵")
    if (
        isinstance(n_sources, bool)
        or not isinstance(n_sources, (int, np.integer))
        or not 0 <= n_sources < m
    ):
        raise ValueError("二维候选源数必须为 0 到阵元数减一的整数")
    if not np.isfinite(min_peak_separation_deg) or not 0 < min_peak_separation_deg < 180:
        raise ValueError("二维峰抑制角距离必须在 (0,180) 度")
    array.validate_scan(az, el, planar_side)
    az_grid, el_grid = np.meshgrid(az, el)
    a = array.steering_vector(
        az_grid.ravel(), el_grid.ravel(), fc_hz, phase_convention=phase_convention
    )
    if n_sources == 0 or np.trace(covariance.matrix).real == 0:
        power = np.zeros(a.shape[1])
    elif algorithm == "bartlett":
        if backend is None:
            numerator = np.sum(a.conj() * (covariance.matrix @ a), axis=0).real
        else:
            numerator = backend.quadratic_form(covariance.matrix, a)
        power = np.maximum(numerator / m**2, 0)
    elif algorithm == "mvdr":
        if np.linalg.eigvalsh(covariance.matrix)[0] <= 0:
            raise ValueError("MVDR 协方差非正定；请显式配置对角加载或增加有效快拍")
        if backend is None:
            denominator = np.sum(np.conj(a) * np.linalg.solve(covariance.matrix, a), axis=0).real
        else:
            denominator = backend.solve_quadratic(covariance.matrix, a)
        power = 1 / np.maximum(denominator, np.finfo(float).tiny)
    else:
        _, vectors = spatial_eigensystem(covariance, backend=backend)
        noise = vectors[:, : m - n_sources]
        if covariance.noise_matrix is not None:
            noise = noise / np.linalg.norm(noise) * np.sqrt(m - n_sources)
        if backend is None:
            projection = np.sum(abs(noise.conj().T @ a) ** 2, axis=0)
        else:
            projection = backend.subspace_power(noise, a)
        power = 1 / np.maximum(projection, np.finfo(float).eps)
    power = power.reshape(len(el), len(az))
    step = np.diff(az)
    periodic = np.allclose(step, step[0]) and np.isclose(az[-1] - az[0] + step[0], 360)
    modes = ("constant", "wrap" if periodic else "constant")
    maxima = (power == maximum_filter(power, size=3, mode=modes, cval=-np.inf)) & (power > 0)
    indices = np.flatnonzero(maxima)
    ordered = indices[np.argsort(-power.ravel()[indices], kind="stable")]
    directions = direction_vectors(az_grid.ravel(), el_grid.ravel())
    selected = []
    for i in ordered:
        if len(selected) >= n_sources:
            break
        if not selected or np.all(
            directions[selected] @ directions[i] < np.cos(np.deg2rad(min_peak_separation_deg))
        ):
            selected.append(int(i))
    candidates = np.column_stack((az_grid.ravel()[selected], el_grid.ravel()[selected]))
    # 只核对声明网格中的等价导向方向；网格外或格间的栅瓣仍需阵列设计验证。
    aliases = []
    for index, i in enumerate(selected):
        same_response = abs(a[:, i].conj() @ a) / m >= 1 - 1e-10
        distinct_direction = directions @ directions[i] < np.cos(
            np.deg2rad(min_peak_separation_deg)
        )
        if np.any(same_response & distinct_direction):
            aliases.append(index)
    return AngleMapResult(
        np.asarray(az),
        np.asarray(el),
        power,
        covariance.n_snapshots,
        phase_convention,
        algorithm,
        "pseudospectrum" if algorithm == "music" else "power",
        candidates,
        spatial_metadata={
            "geometry": array.describe(planar_side),
            "peak_selection": {
                "max_candidates": int(n_sources),
                "min_separation_deg": min_peak_separation_deg,
                "boundary_peaks_included": True,
                "azimuth_periodic": bool(periodic),
            },
            "aliased_candidate_indices": aliases,
            "compute_backend": None if backend is None else backend.report(include_timings=False),
        },
    )


@dataclass(frozen=True)
class DirectionAngleEstimator(StatelessStage):
    """独立二维测角节点；扫描轴和镜像先验随插件配置保存。"""

    algorithm: str = "bartlett"
    azimuth_scan_deg: tuple[float, ...] = tuple(np.linspace(-60, 60, 121))
    elevation_scan_deg: tuple[float, ...] = tuple(np.linspace(-40, 40, 81))
    n_sources: int | str = 1
    planar_side: int | None = None
    min_peak_separation_deg: float = 3.0

    def __post_init__(self):
        """冻结网格并提前验证选项；源数与孔径关系在实际数据到达后检查。"""
        object.__setattr__(self, "azimuth_scan_deg", _scan_axis(self.azimuth_scan_deg, "方位", 180))
        object.__setattr__(
            self,
            "elevation_scan_deg",
            _scan_axis(self.elevation_scan_deg, "俯仰", 90, closed=False),
        )
        if self.algorithm not in {"bartlett", "mvdr", "music"} or (
            self.n_sources != "auto" and (type(self.n_sources) is not int or self.n_sources < 1)
        ):
            raise ValueError("二维测角算法或源数配置无效")
        if self.planar_side is not None and (
            type(self.planar_side) is not int or self.planar_side not in {-1, 1}
        ):
            raise ValueError("planar_side 必须为 +1、-1 或 None")
        if (
            not np.isfinite(self.min_peak_separation_deg)
            or not 0 < self.min_peak_separation_deg < 180
        ):
            raise ValueError("二维峰抑制角距离必须在 (0,180) 度")

    def describe(self):
        """声明二维空间结果，使运行器选择通用阵列而不是 ULA。"""
        return {
            **super().describe(),
            "contract": {"input": "spatial_covariance", "output": "angle_result"},
            "spatial_dimensions": 2,
        }

    def process(self, covariance, state, context):
        """仅消费观测统计；自动源数为 0/未知时输出空候选，不强行造峰。"""
        from .source_count import SourceCountEstimate

        block = context.get("block")
        if (
            block is not None
            and "channel_time_offsets_s" in block.acquisition
            and not block.acquisition.get("tdm_motion_compensation", False)
        ):
            raise ValueError("二维 TDM 测角需要先完成 Doppler 通道时间补偿")
        count = self.n_sources
        if count == "auto":
            estimate = context.get("source_count")
            if not isinstance(estimate, SourceCountEstimate):
                raise ValueError("自动二维测角需要 source_count 节点")
            count = estimate.n_sources or 0
        return angle_map_from_covariance(
            covariance,
            context["array"],
            context["fc_hz"],
            self.azimuth_scan_deg,
            self.elevation_scan_deg,
            algorithm=self.algorithm,
            n_sources=count,
            phase_convention=context["phase_convention"],
            planar_side=self.planar_side,
            min_peak_separation_deg=self.min_peak_separation_deg,
            backend=context.get("matrix_backend"),
        )


@dataclass(frozen=True)
class DirectionCellResolver(StatelessStage):
    """将二维候选与当前 RDM 单元联合拟合；通过残差门控的方向输出成对点迹。"""

    min_component_ratio_db: float = 10.0
    max_dynamic_range_db: float = 30.0
    max_residual_fraction: float = 0.2
    max_condition: float = 30.0
    background: ComponentBackground | dict | None = None

    def __post_init__(self):
        """采用与 ULA 分量节点相同的显式工程门限，不冒充概率标定。"""
        from .association import _thresholds
        from .spatial_components import _component_thresholds

        _thresholds(6.0, self.max_residual_fraction, self.max_condition)
        _component_thresholds(self.min_component_ratio_db, self.max_dynamic_range_db)
        object.__setattr__(self, "background", normalize_component_background(self.background))

    def describe(self):
        """声明二维配对能力，禁止一维关联器误解二维候选。"""
        return component_description(
            {
                **super().describe(),
                "contract": {"input": "angle_result", "output": "angle_association"},
                "spatial_dimensions": 2,
                "multiple_components": True,
                "background_model": "spatial_white_residual_diagnostic",
            },
            self.background,
        )

    def process(self, spectrum, state, context):
        """从所选物理通道取本单元复向量；不根据仿真目标数量配对方向。"""
        from dataclasses import replace

        from .association import AngleAssociation, _fit_steering, _metric_inputs
        from .spatial_components import _resolve_fitted_components
        from .spatial_noise import NoiseReferenceUnavailable

        if not isinstance(spectrum, AngleMapResult):
            raise TypeError("二维分量节点需要 AngleMapResult")
        block, snapshots = context["block"], context["snapshots"]
        if "channel_time_offsets_s" in block.acquisition and not block.acquisition.get(
            "tdm_motion_compensation", False
        ):
            raise ValueError("二维 TDM 关联需要 Doppler 通道时间补偿")
        candidates = spectrum.estimated_directions_deg
        az, el = tuple(candidates[:, 0]), tuple(candidates[:, 1])
        if spectrum.spatial_metadata.get("aliased_candidate_indices"):
            return AngleAssociation(az, "spatial_aliasing", candidate_elevations_deg=el)
        indices = [block.channels.index(c) for c in snapshots.channels]
        z = context["rdm"].data[indices, context["doppler_bin"], context["range_bin"]]
        a = context["array"].steering_vector(
            candidates[:, 0],
            candidates[:, 1],
            context["fc_hz"],
            phase_convention=context["phase_convention"],
        )
        noise, background = None, None
        if self.background is not None and len(candidates):
            try:
                noise, background = self.background.estimate(context)
            except NoiseReferenceUnavailable as error:
                return AngleAssociation(
                    az,
                    "background_unavailable",
                    candidate_elevations_deg=el,
                    method="direction_components_weighted_residual_v1",
                    background_metadata={
                        "status": error.status,
                        "message": str(error),
                        "reference": error.metadata,
                    },
                )
        z, a, metric = _metric_inputs(z, a, noise)
        fitted = _fit_steering(
            z,
            a,
            az,
            max_residual_fraction=self.max_residual_fraction,
            max_condition=self.max_condition,
            elevations=el,
            background_metadata=None if background is None else {**metric, **background},
        )
        fitted = replace(
            fitted,
            method="direction_components_residual_v1"
            if noise is None
            else "direction_components_weighted_residual_v1",
        )
        return _resolve_fitted_components(
            z, a, fitted, self.min_component_ratio_db, self.max_dynamic_range_db
        )
