"""从当前 Doppler 层的观测训练区取得分量拟合背景，与测角快拍参考独立。"""

from dataclasses import dataclass

import numpy as np

from .covariance_structure import centrosymmetric_permutation, forward_backward_covariance
from .spatial import CovarianceResult, SpatialSnapshots
from .spatial_noise import NoiseReferenceUnavailable, RangeNoiseReference, TrainingScreen
from .stages import StatelessStage


@dataclass(frozen=True)
class ComponentBackground(StatelessStage):
    """分量背景的显式选区；默认仅当前 Doppler 格，邻频范围由用户声明。

    range_indices 与 guard_bins 使用处理后的距离索引。训练区需代表 CUT
    的空间背景；滤波和相邻单元相关性不等于独立训练样本。min_training_cells
    只限制实际保留格数，另外至少要求 M+1 格，不冒充统计自由度。
    forward_backward 显式假设背景满足几何共轭中心对称；不会自动根据
    少量训练样本启用。该平均保持完整孔径和功率单位，不增加独立样本数。
    """

    range_indices: tuple[int, ...]
    guard_bins: int = 2
    doppler_half_width: int = 0
    min_training_cells: int = 8
    shrinkage: float = 0.0
    max_condition: float = 1e8
    screening: TrainingScreen | dict | None = None
    forward_backward: bool = False

    def __post_init__(self):
        """复用背景矩阵与筛选的公开参数校验；不推断干净训练区。"""
        reference = self._reference()
        object.__setattr__(self, "range_indices", reference.range_indices)
        object.__setattr__(self, "screening", reference.screening)
        if not isinstance(self.forward_backward, bool):
            raise ValueError("forward_backward 必须为显式布尔值")
        for name, minimum in (("doppler_half_width", 0), ("min_training_cells", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} 必须为至少 {minimum} 的整数")

    def describe(self):
        """默认参数维持旧身份；显式启用时记录共轭中心对称的背景假设。"""
        description = super().describe()
        if not self.forward_backward:
            description["parameters"].pop("forward_backward")
        return description

    def exchange_indices(self, channels):
        """按实际所选通道的校准坐标构造配对，几何不支持时明确报错。"""
        if not self.forward_backward:
            return None
        if any(c.position_m is None or not c.calibrated for c in channels):
            raise ValueError("背景前后向平均需要已校准的全部阵元位置")
        return centrosymmetric_permutation([c.position_m for c in channels])

    def _reference(self):
        return RangeNoiseReference(
            self.range_indices, self.guard_bins, self.shrinkage, self.max_condition, self.screening
        )

    def estimate(self, context):
        """返回全选定孔径的 RDM 背景；不重用可能平滑或跨脉冲的测角参考。"""
        block, snapshots, rdm = context["block"], context["snapshots"], context["rdm"]
        exchange = self.exchange_indices(snapshots.channels)
        d, r = context["doppler_bin"], context["range_bin"]
        indices = [block.channels.index(c) for c in snapshots.channels]
        bins = np.arange(
            max(0, d - self.doppler_half_width),
            min(len(rdm.doppler_axis_hz), d + self.doppler_half_width + 1),
        )
        z = rdm.data[np.ix_(indices, bins, [r])][..., 0]
        current = SpatialSnapshots(
            z,
            snapshots.channels,
            snapshots.fc_hz,
            snapshots.phase_convention,
            snapshots.iq_unit,
            "rdm_cell" if len(bins) == 1 else "rdm_neighborhood",
            {"doppler_bins": bins.tolist(), "range_bins": [int(r)]},
            len(bins) == 1,
        )
        # XXᴴ 只用于参考节点的协议容器；权重来自训练区，绝不从 CUT 估计。
        covariance = CovarianceResult(z @ z.conj().T / len(bins), len(bins), len(indices), 0)
        reference = self._reference().process(covariance, None, {**context, "snapshots": current})
        metadata = reference.describe()["noise_reference"]
        required = max(len(indices) + 1, self.min_training_cells)
        if len(reference.noise_metadata["range_indices"]) < required:
            raise NoiseReferenceUnavailable(
                "insufficient_training", f"分量背景至少需要 {required} 个有效训练距离格", metadata
            )
        noise = reference.noise_matrix
        symmetry = None
        raw_reference = None
        if exchange is not None:
            scaled = noise / np.max(abs(noise))
            discrepancy = float(
                np.linalg.norm(scaled - scaled[np.ix_(exchange, exchange)].conj())
                / np.linalg.norm(scaled)
            )
            noise = forward_backward_covariance(noise, exchange)
            symmetry = {
                "method": "geometry_forward_backward_v1",
                "exchange_indices": exchange.tolist(),
                "channel_ids": [c.channel_id for c in snapshots.channels],
                "background_symmetry_assumed": True,
                "relative_symmetry_discrepancy": discrepancy,
                "independent_samples_added": 0,
                "aperture_reduced": False,
                "sample_symmetry_proves_model": False,
            }
            raw_reference = metadata
            metadata = {
                **metadata,
                "matrix_real": noise.real.tolist(),
                "matrix_imag": noise.imag.tolist(),
                "condition_number": float(np.linalg.cond(noise)),
                "metadata": {**metadata["metadata"], "covariance_structure": symmetry},
            }
        return noise, {
            "status": "available",
            "reference": metadata,
            "cut_doppler_bin": int(d),
            "cut_range_bin": int(r),
            "doppler_hz": rdm.doppler_axis_hz[bins].tolist(),
            "scope": "current_rdm_observed_training",
            "node": self.describe(),
            **(
                {"covariance_structure": symmetry, "unstructured_reference": raw_reference}
                if symmetry is not None
                else {}
            ),
        }


def normalize_component_background(value):
    """支持 TOML 字典和 Python 对象，拒绝把未声明矩阵塞进节点配置。"""
    if isinstance(value, dict):
        value = ComponentBackground(**value)
    if value is not None and not isinstance(value, ComponentBackground):
        raise TypeError("background 必须为 ComponentBackground、参数字典或 None")
    return value


def component_description(description, background):
    """未启用背景时维持旧节点身份，保证已有无权重检查点的兼容性。"""
    if background is None:
        description["parameters"].pop("background", None)
        return description
    description["parameters"]["background"] = background.describe()["parameters"]
    return {**description, "background_model": "observed_rdm_weighted_residual_diagnostic"}
