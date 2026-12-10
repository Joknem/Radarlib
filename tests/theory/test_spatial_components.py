"""同单元空间分量的解析指数、残差尺度、歧义和虚假分裂边界。"""

import numpy as np
import pytest

from radarforge import AngleAssociation, SpatialCellResolver, UniformLinearArray
from radarforge import resolve_spatial_components as resolve


def model(angles, sign=1, m=8):
    """独立半波长空间指数，不调用被测导向函数。"""
    return np.exp(sign * 1j * np.pi * np.arange(m)[:, None] * np.sin(np.deg2rad(angles)))


ARRAY = UniformLinearArray(8, 299792458 / 10e9 / 2)


@pytest.mark.parametrize("convention,sign", [("receive", 1), ("conjugated", -1)])
def test_coherent_components_with_same_frequency_keep_phase_and_relative_power(convention, sign):
    """单快拍已相干混合；候选正确且满秩时仍可解复系数，不需要时间去相关。"""
    candidates = [-20, 30]
    z = model(candidates, sign) @ np.array([1 + 1j, 0.1 - 0.1j])
    for order in (candidates, candidates[::-1]):
        result = resolve(z, ARRAY, 10e9, order, phase_convention=convention)
        assert result.status == "resolved_multiple" and result.azimuth_deg is None
        assert result.describe()["resolved_angles_deg"] == [-20, 30]
        np.testing.assert_allclose(
            result.coefficient_power, [2, 0.02] if order == candidates else [0.02, 2]
        )
        assert result.residual_fraction < 1e-27
        assert result.residual_degrees_of_freedom == 6


def test_residual_noise_gain_matches_independent_orthogonal_decomposition():
    """已知残差正交于候选空间，系数噪声尺度按逆 Gram 对角元传播。"""
    a = model([-10, 2])
    orthogonal, _ = np.linalg.qr(a, mode="complete")
    z = a @ np.array([2, 0.2j]) + 0.1 * orthogonal[:, 2]
    gram_inverse = np.linalg.inv(a.conj().T @ a)
    expected = (0.01 / 6) * gram_inverse.diagonal().real
    for gain in (0.01, 1, 100):
        result = resolve(gain * z, ARRAY, 10e9, [-10, 2])
        assert result.status == "resolved_multiple"
        np.testing.assert_allclose(result.component_noise_power, gain**2 * expected, rtol=1e-12)
        np.testing.assert_allclose(result.component_ratio_db, 10 * np.log10([4, 0.04] / expected))
        np.testing.assert_allclose(result.coefficient_power, gain**2 * np.array([4, 0.04]))


def test_single_direction_with_extra_candidates_does_not_create_ghost_points():
    """误设较大源数时，零分量/数值余量不应变成独立点迹。"""
    result = resolve(model([-20])[:, 0], ARRAY, 10e9, [-20, 30, 60])
    assert result.status == "associated" and result.component_indices == (0,)
    assert result.azimuth_deg == -20
    assert np.isfinite(result.component_ratio_db).all()
    assert (
        resolve(model([-20])[:, 0], ARRAY, 10e9, [-20], min_component_ratio_db=200).status
        == "no_supported_components"
    )


def test_dynamic_range_is_an_explicit_component_gate():
    """相对功率门限独立于主导方向判据，弱分量排除时保留完整候选证据。"""
    z = model([-20, 30]) @ np.array([1, 0.01j])
    limited = resolve(z, ARRAY, 10e9, [-20, 30])
    assert limited.component_indices == (0,)
    expanded = resolve(z, ARRAY, 10e9, [-20, 30], max_dynamic_range_db=50)
    assert expanded.component_indices == (0, 1)
    assert expanded.coefficient_power == pytest.approx((1, 1e-4))


def test_mismatch_aliasing_and_rank_fail_without_creating_components():
    """小残差不能解除秩与栅瓣限制，候选不完整也不能强行分裂。"""
    z = model([-20, 30]) @ np.array([1, 1j])
    assert resolve(z, ARRAY, 10e9, [-20]).status == "model_mismatch"
    assert resolve(z, ARRAY, 10e9, [-20, -19.99999]).status == "ill_conditioned"
    assert resolve(z, ARRAY, 10e9, list(range(8))).status == "ill_conditioned"
    assert resolve(z, ARRAY, 10e9, []).status == "no_candidates"
    assert resolve(z * 0, ARRAY, 10e9, [-20]).status == "no_energy"
    aliased = UniformLinearArray(8, 299792458 / 10e9)
    assert resolve(z, aliased, 10e9, [-20, 30]).status == "spatial_aliasing"


def test_fixed_candidate_white_noise_residual_scale_is_unbiased_in_mean():
    """只在候选预先固定的独立白背景算例验证尺度均值，不推导数据选择后的 Pfa。"""
    rng = np.random.default_rng(60)
    a = model([-20, 30])
    sigma2 = 0.001
    oracle = sigma2 * np.linalg.inv(a.conj().T @ a).diagonal().real
    estimates = []
    for _ in range(600):
        noise = np.sqrt(sigma2 / 2) * (rng.normal(size=8) + 1j * rng.normal(size=8))
        result = resolve(a @ np.array([1, 1j]) + noise, ARRAY, 10e9, [-20, 30])
        estimates.append(result.component_noise_power)
    np.testing.assert_allclose(np.mean(estimates, axis=0), oracle, rtol=0.08)


def test_invalid_thresholds_and_unsubstantiated_plugin_components_are_rejected():
    """节点和扩展结果在边界拒绝非法配置/候选索引，不能凭角度列表冒充分解。"""
    for options in (
        {"min_component_ratio_db": -1},
        {"max_dynamic_range_db": 0},
        {"max_dynamic_range_db": True},
    ):
        with pytest.raises(ValueError, match="分量|动态范围"):
            SpatialCellResolver(**options)
    with pytest.raises(ValueError, match="至少需要两个"):
        AngleAssociation((-20, 30), "resolved_multiple")
    with pytest.raises(ValueError, match="不重复"):
        AngleAssociation((-20, 30), "resolved_multiple", component_indices=(0, 0))
    with pytest.raises(ValueError, match="证据"):
        AngleAssociation(
            (-20, 30),
            "resolved_multiple",
            coefficient_power=(1, 1),
            residual_fraction=0,
            condition_number=1,
            component_indices=(0, 1),
        )
