"""显式阵列几何约束下的协方差结构投影，不推断真实背景分布。"""

import numpy as np

from .data import readonly


def centrosymmetric_permutation(positions_m):
    """从 (M,3) 米制阵元坐标寻找中心反射配对，返回 (M,) 交换索引。

    位置可乱序、平移，中心阵元可与自己配对；重合或不唯一配对必须拒绝。
    容差取孔径 1e-9、坐标浮点舍入尺度的 16 倍与 1e-12 m 的最大值。
    几何中心对称只允许使用该映射，不证明背景满足共轭中心对称假设。
    """
    raw = np.asarray(positions_m)
    if not np.isrealobj(raw):
        raise ValueError("阵元坐标必须为有限实数 (M,3)，单位 m")
    positions = np.asarray(raw, dtype=float)
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or len(positions) < 2
        or not np.isfinite(positions).all()
    ):
        raise ValueError("阵元坐标必须为至少两个有限实数 (M,3)，单位 m")
    with np.errstate(over="ignore", invalid="ignore"):
        relative = positions - positions[0]
        center = relative.mean(axis=0)
    if not np.isfinite(relative).all() or not np.isfinite(center).all():
        raise ValueError("阵元坐标范围超出可表示精度")
    aperture = float(np.max(abs(relative)))
    tolerance = max(
        1e-12, aperture * 1e-9, float(np.max(abs(positions))) * 16 * np.finfo(float).eps
    )
    indices = []
    for point in relative:
        # 每次仅分配 M×3 差值，避免额外分配 M×M 几何距离表。
        distances = np.max(abs(relative - (2 * center - point)), axis=1)
        matches = np.flatnonzero(distances <= tolerance)
        if len(matches) != 1:
            raise ValueError("阵列不是具有唯一反射配对的中心对称几何")
        indices.append(int(matches[0]))
    exchange = np.asarray(indices)
    if len(np.unique(exchange)) != len(positions) or not np.array_equal(
        exchange[exchange], np.arange(len(positions))
    ):
        raise ValueError("阵列中心反射配对必须为一一对应的自反置换")
    return readonly(exchange)


def forward_backward_covariance(matrix, exchange_indices):
    """计算 (R + J R* Jᵀ)/2，返回只读复数矩阵；不增加独立样本数。

    J 由真实几何配对提供，不能假定所有通道顺序都能直接倒序。输入必须
    Hermitian 半正定；平均保持半正定、迹与孔径，仅当真实背景具有同样
    对称性时才具有无偏结构约束。它不是对任意空间噪声的自动修复。
    """
    value = np.asarray(matrix, dtype=np.complex128)
    exchange = np.asarray(exchange_indices)
    if (
        value.ndim != 2
        or value.shape[0] != value.shape[1]
        or value.shape[0] < 2
        or not np.isfinite(value).all()
        or exchange.shape != (len(value),)
        or not np.issubdtype(exchange.dtype, np.integer)
        or not np.array_equal(np.sort(exchange), np.arange(len(value)))
    ):
        raise ValueError("需要有限方阵及完整整数交换置换")
    if not np.array_equal(exchange[exchange], np.arange(len(value))):
        raise ValueError("交换置换必须满足 J²=I")
    scale = max(float(np.max(abs(value))), np.finfo(float).tiny)
    scaled = value / scale
    if np.max(abs(scaled - scaled.conj().T)) > 1e-10 or np.linalg.eigvalsh(scaled).min() < -1e-10:
        raise ValueError("协方差必须是 Hermitian 半正定矩阵")
    # 先乘 1/2，避免两个有限的大功率矩阵相加时溢出。
    return readonly(0.5 * value + 0.5 * value[np.ix_(exchange, exchange)].conj())
