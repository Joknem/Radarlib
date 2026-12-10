"""未知目标方向的自适应能量检测：同 Doppler 参考数据估计复协方差。"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.stats import f

from .data import freeze, readonly
from .results import CFARResult
from .stages import StatelessStage


def adaptive_energy_cfar(
    data,
    range_indices,
    *,
    guard_bins=4,
    min_training_cells=None,
    pfa=0.01,
    max_condition=1e8,
    validity=None,
):
    """从 (M,D,R) 实际 RDM 检测，保留与输入模方相同的功率量纲。

    每个 CUT 用同 Doppler、显式参考距离且不在保护区的 K 个样本构造
    S=ZZᴴ/K，β=tr(S)/M。输出统计量 P=β xᴴS⁻¹x/M，背景尺度为 β。
    独立同分布零均值复高斯模型下，(K-M+1) xᴴS⁻¹x/(KM)
    服从 F(2M,2(K-M+1))。不做对角加载，否则该有限样本分布不再成立。

    参考不足、零背景或病态矩阵保持不可检测，计数进入 metadata；不以
    单位阵回退。参考区污染、距离相关性与非均匀分布须独立统计验证。
    """
    array = np.asarray(data, dtype=np.complex128)
    if array.ndim != 3 or 0 in array.shape:
        raise ValueError("自适应检测输入必须是非空 (M,D,R) 复数 RDM")
    m, nd, nr = array.shape
    config = AdaptiveEnergyDetector(
        tuple(range_indices), guard_bins, min_training_cells, pfa, max_condition
    )
    indices = np.asarray(config.range_indices)
    if indices[-1] >= nr:
        raise ValueError("自适应检测参考距离索引超出范围")
    valid = np.ones((nd, nr), bool) if validity is None else np.asarray(validity)
    if valid.shape != (nd, nr) or valid.dtype != bool or not np.isfinite(array[:, valid]).all():
        raise ValueError("自适应检测有效区必须是 (D,R) 布尔，有效观测必须有限")
    minimum = max(m, 2 * m if min_training_cells is None else min_training_cells)
    clean = np.where(valid[None], array, 0)
    power = np.zeros((nd, nr))
    background = np.zeros_like(power)
    threshold = np.full_like(power, np.inf)
    insufficient = ill_conditioned = 0
    count_min, count_max = nr, 0
    # 相邻 CUT 常有同一参考集合，只缓存最近一组，内存不随距离格数乘 M² 增长。
    previous = None
    for r in range(nr):
        selected = indices[abs(indices - r) > guard_bins]
        key = tuple(selected)
        if key != previous:
            counts = np.count_nonzero(valid[:, selected], axis=1)
            samples = clean[:, :, selected].transpose(1, 0, 2)
            covariance = (
                samples @ samples.conj().transpose(0, 2, 1) / np.maximum(counts, 1)[:, None, None]
            )
            beta = np.trace(covariance, axis1=1, axis2=2).real / m
            finite = np.isfinite(covariance).all(axis=(1, 2)) & np.isfinite(beta) & (beta > 0)
            shape = np.zeros_like(covariance)
            shape[finite] = covariance[finite] / beta[finite, None, None]
            eigenvalues, vectors = np.linalg.eigh(shape)
            positive = eigenvalues[:, 0] > 0
            condition = np.divide(
                eigenvalues[:, -1], eigenvalues[:, 0], out=np.full(nd, np.inf), where=positive
            )
            enough = counts >= minimum
            good = finite & enough & positive & (condition <= max_condition)
            alpha = np.full(nd, np.inf)
            alpha[good] = (
                counts[good]
                / (counts[good] - m + 1)
                * f.isf(pfa, 2 * m, 2 * (counts[good] - m + 1))
            )
            previous = key
        if np.any(valid[:, r]):
            count_min = min(count_min, int(counts[valid[:, r]].min()))
            count_max = max(count_max, int(counts[valid[:, r]].max()))
        insufficient += int(np.count_nonzero(valid[:, r] & ~enough))
        ill_conditioned += int(np.count_nonzero(valid[:, r] & enough & ~good))
        usable = good & valid[:, r]
        if np.any(usable):
            rotated = np.einsum("dji,dj->di", vectors[usable].conj(), clean[:, usable, r].T)
            power[usable, r] = np.sum(abs(rotated) ** 2 / eigenvalues[usable], axis=1) / m
            background[usable, r] = beta[usable]
            threshold[usable, r] = beta[usable] * alpha[usable]
    metadata = {
        "statistic": "adaptive_energy",
        "statistic_name": "自适应白化平均功率",
        "statistic_definition": "beta * x^H S^-1 x / M; beta=trace(S)/M; S=ZZ^H/K",
        "reference_model": "独立同分布、零均值、同协方差的正则复高斯 CUT 与参考样本",
        "reference_range_indices": indices.tolist(),
        "guard_bins": int(guard_bins),
        "min_training_cells": int(minimum),
        "training_count_min": count_min if np.any(valid) else 0,
        "training_count_max": count_max,
        "insufficient_cells": insufficient,
        "ill_conditioned_cells": ill_conditioned,
        "channels": m,
        "pfa_reference": float(pfa),
        "notice": "白化统计量保持功率量纲；背景尺度比不是目标 SNR，解析 Pfa 仅限声明模型",
    }
    return CFARResult(
        readonly(valid & (power > threshold)),
        readonly(threshold),
        readonly(power),
        readonly(background),
        "adaptive_energy:iid_complex_wishart",
        freeze(metadata),
    )


@dataclass(frozen=True)
class AdaptiveEnergyDetector(StatelessStage):
    """多通道自适应能量检测节点；参考区由用户声明，不读取目标方向或数量。"""

    range_indices: tuple[int, ...]
    guard_bins: int = 4
    min_training_cells: int | None = None
    pfa: float = 0.01
    max_condition: float = 1e8
    uses_all_channels: ClassVar[bool] = True

    def __post_init__(self):
        """验证显式参考区、保护范围、概率与病态矩阵边界。"""
        indices = tuple(self.range_indices)
        if not indices or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0
            for v in indices
        ):
            raise ValueError("参考距离索引必须是非负整数序列")
        if len(set(indices)) != len(indices):
            raise ValueError("参考距离索引不能重复")
        object.__setattr__(self, "range_indices", tuple(sorted(int(v) for v in indices)))
        for value, lower in [(self.guard_bins, 0), (self.min_training_cells, 1)]:
            if value is not None and (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < lower
            ):
                raise ValueError("保护格数和最少训练单元数必须是有效整数")
        if self.guard_bins is None:
            raise ValueError("guard_bins 不能缺失")
        if not np.isfinite(self.pfa) or not 0 < self.pfa < 1:
            raise ValueError("pfa 必须在 (0,1)")
        if not np.isfinite(self.max_condition) or self.max_condition < 1:
            raise ValueError("max_condition 必须为至少 1 的有限数")

    def process(self, data, state, context):
        """从同一上下文取得完整复数 RDM；通道不相干时拒绝自适应空间统计。"""
        if not context["block"].channel_coherent:
            raise ValueError("自适应能量检测要求已确认的通道相干性")
        rdm = context["rdm"].data
        valid = np.broadcast_to(np.all(context["valid_ranges"], axis=0), rdm.shape[1:])
        return adaptive_energy_cfar(
            rdm,
            self.range_indices,
            guard_bins=self.guard_bins,
            min_training_cells=self.min_training_cells,
            pfa=self.pfa,
            max_condition=self.max_condition,
            validity=valid,
        )
