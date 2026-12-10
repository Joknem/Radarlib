"""自适应历史窗口的独立矩阵测试：只依据观测一致性，不读取真值。"""

import numpy as np
import pytest

from radarforge import AdaptiveHistoryPolicy


def frames(*, directions=(0.0, 0.0, 0.0), powers=(1.0, 1.0, 1.0), columns=16):
    """生成相同慢时间音调、可控空间方向和功率的观测帧。"""
    m = 4
    result = []
    for frame_id, (direction, power) in enumerate(zip(directions, powers, strict=True)):
        steering = np.exp(1j * np.pi * np.arange(m) * np.sin(np.deg2rad(direction)))
        slow = np.exp(2j * np.pi * 3 * np.arange(columns) / columns)
        result.append(
            {
                "frame_id": frame_id,
                "data": np.sqrt(power) * steering[:, None] * slow[None, :],
            }
        )
    return result


def test_stationary_suffix_is_kept_and_global_phase_is_irrelevant():
    observed = frames()
    observed[0]["data"] *= np.exp(1.7j)
    policy = AdaptiveHistoryPolicy(max_shape_distance=1e-12, max_phase_spread_rad=1e-12)
    selected, diagnostics = policy.select(observed)
    assert selected == [0, 1, 2]
    assert all(item["status"] == "consistent" for item in diagnostics)


def test_direction_change_discards_old_prefix_only():
    policy = AdaptiveHistoryPolicy(
        max_shape_distance=0.3,
        max_phase_spread_rad=0.4,
        max_power_deviation_db=20,
        min_cpis=1,
    )
    selected, diagnostics = policy.select(frames(directions=(0, 2, 30)))
    assert selected == [2]
    assert diagnostics[0]["keep"] is False
    assert diagnostics[1]["keep"] is False
    assert diagnostics[2]["keep"] is True


def test_power_change_is_reported_separately_from_spatial_shape():
    policy = AdaptiveHistoryPolicy(
        max_shape_distance=1e-12,
        max_phase_spread_rad=1e-12,
        max_power_deviation_db=3,
        min_cpis=1,
    )
    selected, diagnostics = policy.select(frames(powers=(10, 1, 1)))
    assert selected == [1, 2]
    assert diagnostics[0]["shape_distance"] < 1e-12
    assert diagnostics[0]["power_deviation_db"] == pytest.approx(10)
    assert diagnostics[0]["status"] == "inconsistent"


def test_current_frame_always_has_zero_self_distance():
    observed = frames(directions=(0, 20, 40), powers=(1, 2, 4))
    selected, diagnostics = AdaptiveHistoryPolicy(min_cpis=1).select(observed)
    assert selected == [2]
    assert diagnostics[-1]["shape_distance"] == pytest.approx(0)
    assert diagnostics[-1]["phase_spread_rad"] == pytest.approx(0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_shape_distance": 0},
        {"max_shape_distance": 2},
        {"max_phase_spread_rad": 0},
        {"max_phase_spread_rad": 4},
        {"max_power_deviation_db": 0},
        {"min_cpis": 0},
        {"min_cpis": True},
    ],
)
def test_invalid_policy_is_rejected(kwargs):
    with pytest.raises(ValueError):
        AdaptiveHistoryPolicy(**kwargs)
