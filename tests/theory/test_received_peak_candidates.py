"""检测统计与观测峰位分离：复数功率、有效通道、量纲和输入边界。"""

from types import SimpleNamespace

import numpy as np
import pytest

from radarforge import CandidateSelector, ProcessorConfig
from radarforge.candidates import _received_power
from radarforge.results import CFARResult


def context(array, validity=None):
    """只提供实际 RDM 与有效性，不向候选器暴露目标参数。"""
    return {
        "rdm": SimpleNamespace(data=array),
        "valid_ranges": np.ones((array.shape[0], array.shape[2]), bool)
        if validity is None
        else validity,
        "config": ProcessorConfig(group_detections=True, max_detections=4),
    }


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_received_power_incoherent_mean_phase_and_channel_permutation(dtype):
    """相反通道相位不会功率相消；独立相位旋转及通道重排保持功率。"""
    rng = np.random.default_rng(410)
    array = (rng.normal(size=(4, 5, 7)) + 1j * rng.normal(size=(4, 5, 7))).astype(dtype)
    mask = np.ones((5, 7), bool)
    expected = np.mean(np.abs(array.astype(np.complex128)) ** 2, axis=0)
    np.testing.assert_allclose(_received_power(context(array), mask), expected, rtol=1e-14)
    phases = np.exp(1j * np.array([0.0, 0.2, 2.0, -2.0]))
    rotated = array * phases[:, None, None]
    np.testing.assert_allclose(_received_power(context(rotated[::-1]), mask), expected, rtol=1e-14)
    opposite = np.array([[[3 + 4j]], [[-3 - 4j]]])
    assert _received_power(context(opposite), np.ones((1, 1), bool))[0, 0] == 25


def test_actual_peak_location_separate_from_detector_statistic_and_ranking():
    """随单元变化的白化权重移动统计峰；定位回到实际谱峰，排序分数仍为背景比。"""
    array = np.array([[[2], [4], [3]], [[-2], [-4], [-3]]], dtype=complex)
    statistic = np.array([[4.0], [8.0], [12.0]])
    mask = np.ones_like(statistic, bool)
    cfar = CFARResult(mask, np.ones_like(statistic), background_power=np.full_like(statistic, 2))
    ctx = {**context(array), "detection_power": statistic}
    old = CandidateSelector("background_ratio", "power", "local_maxima").process(cfar, None, ctx)
    received = CandidateSelector("background_ratio", "received_power", "local_maxima").process(
        cfar, None, ctx
    )
    np.testing.assert_array_equal(old.indices, [[2, 0]])
    np.testing.assert_array_equal(received.indices, [[1, 0]])
    assert received.scores[0] == 4 and received.group_metric == "received_power"
    np.testing.assert_array_equal(cfar.detections, mask)
    # 实际谱峰未被检测时，候选器不能自行补造一个检测。
    masked = mask.copy()
    masked[1] = False
    out = CandidateSelector(group_metric="received_power", grouping="local_maxima").process(
        CFARResult(masked, cfar.threshold_power), None, ctx
    )
    assert all(tuple(index) != (1, 0) for index in out.indices)


def test_received_power_excludes_invalid_channels_and_requires_some_valid_data():
    """无效样本可含 NaN，不进入平均值；有检测却无有效通道则拒绝处理。"""
    array = np.array([[[1, 2]], [[np.nan, 4]]], complex)
    valid = np.array([[True, True], [False, True]])
    np.testing.assert_array_equal(
        _received_power(context(array, valid), np.ones((1, 2), bool)), [[1, 10]]
    )
    valid[:, 0] = False
    with pytest.raises(ValueError, match="没有有效"):
        _received_power(context(array, valid), np.ones((1, 2), bool))
    np.testing.assert_array_equal(
        _received_power(context(array, valid), np.array([[False, True]])), [[0, 10]]
    )


def test_received_power_float64_accumulation_and_overflow_rejection():
    """complex64 大幅值先提升再求模方；float64 仍溢出时明确失败。"""
    array = np.array([[[1e20 + 1e20j]]], np.complex64)
    out = _received_power(context(array), np.ones((1, 1), bool))
    assert np.isfinite(out).all() and out[0, 0] == pytest.approx(2e40, rel=1e-6)
    with pytest.raises(ValueError, match="float64"):
        _received_power(context(np.array([[[1e300]]], complex)), np.ones((1, 1), bool))


@pytest.mark.parametrize("failure", ["missing", "real", "shape", "validity", "nonfinite"])
def test_received_power_context_errors_explicit(failure):
    array = np.ones((2, 3, 4), complex)
    ctx = context(array)
    if failure == "missing":
        ctx.pop("rdm")
    elif failure == "real":
        ctx["rdm"] = SimpleNamespace(data=array.real)
    elif failure == "shape":
        ctx["rdm"] = SimpleNamespace(data=array[:, :, :2])
    elif failure == "validity":
        ctx["valid_ranges"] = np.ones((2, 4), int)
    else:
        array[0, 1, 2] = np.inf
    with pytest.raises(ValueError, match="received_power"):
        _received_power(ctx, np.ones((3, 4), bool))


def test_received_power_is_localization_only_and_grouping_can_be_disabled():
    with pytest.raises(ValueError, match="排序"):
        CandidateSelector(metric="received_power")
    # 关闭聚合不要求 RDM 上下文，也不改变单元集合与排序。
    cfar = CFARResult(np.ones((1, 2), bool), np.zeros((1, 2)))
    out = CandidateSelector(group_metric="received_power").process(
        cfar,
        None,
        {"detection_power": np.array([[2.0, 3.0]]), "config": ProcessorConfig(max_detections=2)},
    )
    np.testing.assert_array_equal(out.indices, [[0, 1], [0, 0]])
