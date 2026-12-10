"""角度—Doppler 关联独立解析模型；不借助被测导向函数生成通道信号。"""

import numpy as np
import pytest

from radarforge import AngleAssociation, UniformLinearArray, associate_doppler_cell


def model(angles, *, sign=1, elements=8):
    """半波长 ULA 的独立解析指数，不使用算法中的 steering_vector。"""
    return np.exp(sign * 1j * np.pi * np.arange(elements)[:, None] * np.sin(np.deg2rad(angles)))


@pytest.mark.parametrize("convention,sign", [("receive", 1), ("conjugated", -1)])
def test_joint_candidate_fit_removes_leakage_and_is_order_invariant(convention, sign):
    """非正交近角导向矢量需联合拟合；候选顺序不能决定关联角。"""
    angles = [-10, 2]
    sample = model(angles, sign=sign) @ np.array([2 + 1j, 0.1 - 0.05j])
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    for candidates in (angles, angles[::-1]):
        result = associate_doppler_cell(
            sample, array, 10e9, candidates, phase_convention=convention
        )
        assert result.status == "associated" and result.azimuth_deg == -10
        np.testing.assert_allclose(
            result.coefficient_power, [5, 0.0125] if candidates == angles else [0.0125, 5]
        )
        assert result.residual_fraction < 1e-28
        assert result.dominance_db == pytest.approx(10 * np.log10(400))
    # 错误共轭方向不能继续给出看似合理的配对。
    wrong = associate_doppler_cell(
        sample, array, 10e9, angles, phase_convention="conjugated" if sign == 1 else "receive"
    )
    assert wrong.azimuth_deg is None


def test_equal_power_same_cell_and_wrong_candidate_model_remain_unassigned():
    """同一频率两个同强方向无法缩成单个目标，缺失真实方向表现为高残差。"""
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    mixture = model([-20, 30]) @ np.array([1, 1j])
    equal = associate_doppler_cell(mixture, array, 10e9, [-20, 30])
    assert equal.status == "ambiguous" and equal.azimuth_deg is None
    assert equal.residual_fraction < 1e-28
    missing = associate_doppler_cell(model([55])[:, 0], array, 10e9, [-20, 30])
    assert missing.status == "model_mismatch" and missing.azimuth_deg is None
    assert missing.residual_fraction > 0.8


def test_condition_aliasing_zero_energy_and_absent_candidates_are_disclosed():
    """不可辨识情况是结果状态，不能用伪逆或任意候选填上角度。"""
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    sample = model([0])[:, 0]
    close = associate_doppler_cell(sample, array, 10e9, [0, 0.00001])
    assert close.status == "ill_conditioned"
    assert associate_doppler_cell(sample, array, 10e9, []).status == "no_candidates"
    assert associate_doppler_cell(sample * 0, array, 10e9, [0]).status == "no_energy"
    aliased = associate_doppler_cell(sample, UniformLinearArray(8, 299792458 / 10e9), 10e9, [0])
    assert aliased.status == "spatial_aliasing"
    endfire = associate_doppler_cell(model([90])[:, 0], array, 10e9, [90])
    assert endfire.status == "spatial_aliasing"
    underdetermined = associate_doppler_cell(sample, array, 10e9, np.arange(8))
    assert underdetermined.status == "ill_conditioned"


def test_invalid_thresholds_and_plugin_result_are_rejected():
    """关联插件不能提供越界候选索引或无拟合证据的已关联状态。"""
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    with pytest.raises(ValueError, match="门控|优势"):
        associate_doppler_cell(np.ones(8), array, 10e9, [0], min_dominance_db=0)
    with pytest.raises(ValueError, match="选中"):
        AngleAssociation((0,), "ambiguous", selected_index=0)
    with pytest.raises(ValueError, match="证据"):
        AngleAssociation((0,), "associated", selected_index=0)
    with pytest.raises(ValueError, match="复数通道"):
        associate_doppler_cell(np.ones((8, 1)), array, 10e9, [0])


def test_residual_matches_orthogonal_projection_and_scale_does_not_change_decision():
    """残差由真实复通道测量得到，单位缩放只改变拟合功率。"""
    a = model([-20, 30])
    q, _ = np.linalg.qr(a, mode="complete")
    sample = 3 * a[:, 0] + 0.7 * q[:, 2]
    array = UniformLinearArray(8, 299792458 / 10e9 / 2)
    for gain in (0.01, 1, 100):
        out = associate_doppler_cell(gain * sample, array, 10e9, [-20, 30])
        assert out.azimuth_deg == -20
        assert out.residual_fraction == pytest.approx(0.49 / (72 + 0.49))
        assert out.coefficient_power[0] == pytest.approx(9 * gain**2)
