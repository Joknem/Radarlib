"""大量检测区域的聚合优化必须保持区域顺序、并列索引和数值边界。"""

import numpy as np
import pytest
from scipy.ndimage import label

from radarforge.advanced import detection_peaks


def reference(mask, power):
    """保留原逐区域算法作为独立小图基准，避免使用待测排序规则算期望。"""
    regions, count = label(mask, structure=np.ones((3, 3)))
    result = []
    for region in range(1, count + 1):
        cells = np.argwhere(regions == region)
        result.append(cells[np.argmax(power[regions == region])])
    return np.asarray(result, dtype=int).reshape(-1, 2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.uint64, np.complex128])
def test_random_regions_match_old_indices_exactly(dtype):
    """稀疏、稠密、连通及并列功率均逐索引相等，不使用浮点容差。"""
    rng = np.random.default_rng(822)
    for density in (0, 0.02, 0.2, 0.6, 1):
        for shape in ((1, 37), (29, 1), (21, 57)):
            mask = rng.random(shape) < density
            power = rng.integers(0, 7, shape).astype(dtype)
            if dtype == np.uint64:
                power += np.uint64(2**64 - 8)
            elif dtype == np.complex128:
                power += 1j * rng.integers(0, 3, shape)
            original = power.copy()
            np.testing.assert_array_equal(detection_peaks(mask, power), reference(mask, power))
            np.testing.assert_array_equal(power, original)


@pytest.mark.parametrize("dtype", [float, complex])
def test_nan_infinity_and_noncontiguous_layout_keep_first_tie(dtype):
    """无穷背景比与旧直接 API 的 NaN 语义保留；视图步长不改变行优先次序。"""
    power = np.array([[1, np.nan, 3, 0, np.inf], [1, np.inf, 3, 0, np.inf]], dtype=dtype)
    if dtype is complex:
        power[0, 2] = complex(np.nan, 1)
        power[1, 1] = complex(100, np.nan)
    mask = np.array([[1, 1, 1, 0, 1], [1, 1, 1, 0, 1]], dtype=bool)
    for transform in (lambda x: x, lambda x: x.T, lambda x: x[::-1, ::-1]):
        p, m = transform(power), transform(mask)
        np.testing.assert_array_equal(detection_peaks(m, p), reference(m, p))


def test_many_disconnected_cells_and_diagonal_connectivity():
    """上万独立区域全部保留；对角相接仍属于同一八连通区域。"""
    mask = np.zeros((128, 512), bool)
    mask[::2, ::2] = True
    values = np.arange(mask.size).reshape(mask.shape)
    np.testing.assert_array_equal(detection_peaks(mask, values), np.argwhere(mask))
    np.testing.assert_array_equal(detection_peaks(np.eye(7, dtype=bool), np.ones((7, 7))), [[0, 0]])
    assert detection_peaks(np.zeros((0, 4), bool), np.empty((0, 4))).shape == (0, 2)
