"""离线多假设身份解析的物理模型、形状和歧义边界测试。"""

import numpy as np
import pytest

from radarforge import resolve_track_sequence


def test_constant_velocity_crossing_recovers_logical_order_after_measurement_shuffle():
    """匀速交叉的真实路径加速度为零，帧内量测重排不应改变逻辑身份。"""
    observations = np.asarray([[[-2.0 + frame, 0.0], [2.0 - frame, 0.0]] for frame in range(5)])
    observations[1] = observations[1][::-1]
    observations[3] = observations[3][::-1]

    result = resolve_track_sequence(observations, acceleration_scale_mps2=1.0)

    # 交叉瞬间两条位置完全重合，路径虽恢复出正确位置序列，身份置信度仍应标成歧义。
    assert result.status == "ambiguous"
    assert result.assignments.shape == (5, 2)
    np.testing.assert_allclose(result.positions[:, 0, 0], [-2, -1, 0, 1, 2])
    np.testing.assert_allclose(result.positions[:, 1, 0], [2, 1, 0, -1, -2])
    assert result.total_cost == pytest.approx(0.0)
    assert result.acceleration_rmse_mps2 == pytest.approx(0.0)
    assert result.score_margin == pytest.approx(0.0)


def test_identical_observations_are_reported_as_ambiguous():
    """两条完全相同的观测拥有相同路径代价，结果必须保留歧义状态。"""
    observations = np.zeros((3, 2, 2), dtype=float)

    result = resolve_track_sequence(observations)

    assert result.status == "ambiguous"
    assert result.score_margin == pytest.approx(0.0)
    assert result.hypothesis_count == 4
    assert result.describe()["assignments"] == [[0, 1], [0, 1], [0, 1]]


@pytest.mark.parametrize(
    "observations, kwargs, message",
    [
        (np.zeros((2, 2, 2)), {}, "observations"),
        (np.zeros((3, 2, 3)), {}, "(T,N,2)"),
        (np.zeros((3, 5, 2)), {}, "不超过"),
        (np.zeros((3, 2, 2)), {"times_s": [0, 1, 1]}, "递增"),
    ],
)
def test_identity_resolver_rejects_unsupported_sequence_shapes(observations, kwargs, message):
    """组合数、坐标维度和时间轴错误应在处理前显式失败。"""
    with pytest.raises(ValueError, match=message):
        resolve_track_sequence(observations, **kwargs)
