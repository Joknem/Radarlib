"""距离向 CFAR 与父候选筛选的解析、统计和输入边界验收。"""

import numpy as np
import pytest

from radarforge import CandidateSelection, CandidateSelector, ProcessorConfig, cfar_power_2d
from radarforge.candidates import validate_selection
from radarforge.results import CFARResult


def test_range_training_uses_same_doppler_and_centered_guard():
    """频率噪声底相差百倍仍各自估计；保护区强值不进入训练，首末行可检测。"""
    power = np.broadcast_to(np.array([1.0, 10, 100])[:, None], (3, 13)).copy()
    power[:, 5:8] = 1e8
    output = cfar_power_2d(
        power, training_cells=(2, 2), guard_cells=(1, 1), threshold_scale=4, training_axis="range"
    )
    np.testing.assert_allclose(output.background_power[:, 6], [1, 10, 100])
    assert output.detections[:, 6].all()
    assert np.isinf(output.threshold_power[:, :3]).all()
    power[0, 3] = 21
    changed = cfar_power_2d(
        power, training_cells=(2, 2), guard_cells=(1, 1), threshold_scale=4, training_axis="range"
    )
    assert changed.background_power[0, 6] == pytest.approx(6)
    assert changed.background_power[1, 6] == pytest.approx(10)


def test_range_cfar_formula_order_statistic_and_validity():
    """四个训练值手算 OS 第三顺序统计量；单 look CA 对照闭式门限。"""
    row = np.array([[2, 6, 999, 20, 999, 4, 8]], float)
    out = cfar_power_2d(
        row,
        training_cells=(2, 2),
        guard_cells=(1, 1),
        method="os",
        rank=3,
        threshold_scale=2,
        training_axis="range",
    )
    assert out.background_power[0, 3] == 6
    assert out.threshold_power[0, 3] == 12 and out.detections[0, 3]
    ca = cfar_power_2d(
        np.ones((1, 7)),
        training_cells=(2, 2),
        guard_cells=(1, 1),
        pfa=0.01,
        training_axis="range",
    )
    assert ca.threshold_power[0, 3] == pytest.approx(4 * (0.01 ** (-1 / 4) - 1))
    valid = np.ones(row.shape, bool)
    valid[0, 1] = False
    invalid = cfar_power_2d(
        row,
        training_cells=(2, 2),
        guard_cells=(1, 1),
        threshold_scale=2,
        training_axis="range",
        validity=valid,
    )
    assert np.isinf(invalid.threshold_power[0, 3]) and not invalid.detections.any()


def test_trimmed_cfar_rejects_upper_training_contamination():
    """上尾污染抬高 CA 背景时，裁剪均值只保留干净训练功率。"""
    power = np.ones((1, 11), float)
    power[0, 2] = 100.0  # CUT=5 的左侧训练格污染
    power[0, 5] = 12.0  # 弱目标：只有裁剪后的背景门限能压住它
    ca = cfar_power_2d(
        power,
        training_cells=(2, 2),
        guard_cells=(1, 1),
        threshold_scale=4,
        training_axis="range",
    )
    trimmed = cfar_power_2d(
        power,
        training_cells=(2, 2),
        guard_cells=(1, 1),
        method="trimmed",
        trim_fraction=0.25,
        threshold_scale=4,
        training_axis="range",
    )
    assert ca.background_power[0, 5] == pytest.approx(25.75)
    assert trimmed.background_power[0, 5] == pytest.approx(1.0)
    assert not ca.detections[0, 5] and trimmed.detections[0, 5]
    assert trimmed.background_model.startswith("trimmed_upper_tail:")


def test_trimmed_cfar_requires_empirical_scale_and_valid_fraction():
    """裁剪均值没有解析 Pfa，错误配置必须在运行前显式失败。"""
    with pytest.raises(ValueError, match="没有解析 Pfa"):
        cfar_power_2d(np.ones((5, 21)), method="trimmed", pfa=0.01)
    with pytest.raises(ValueError, match="trim_fraction"):
        cfar_power_2d(np.ones((5, 21)), method="trimmed", threshold_scale=4, trim_fraction=1.0)


def test_trimmed_detector_identity_keeps_calibration_parameters():
    """处理器插件身份必须记录裁剪比例和经验门限，避免误用旧标定。"""
    from radarforge import CFARDetector

    detector = CFARDetector(method="trimmed", pfa=None, threshold_scale=4.0, trim_fraction=0.25)
    parameters = detector.describe()["parameters"]
    assert parameters["method"] == "trimmed"
    assert parameters["trim_fraction"] == 0.25
    assert parameters["threshold_scale"] == 4.0


@pytest.mark.parametrize("method,looks", [("ca", 1), ("ca", 4), ("os", 1)])
def test_range_cfar_independent_trials_with_unequal_frequency_floor(method, looks):
    """每行是一个独立试验，仅取一个 CUT；不同噪声尺度不改变条件 Pfa。"""
    rng = np.random.default_rng(915)
    trials, pfa = 4000, 0.05
    white = rng.gamma(looks, 1, size=(trials, 11))
    scales = np.exp(np.linspace(-5, 5, trials))[:, None]
    options = dict(
        training_cells=(2, 3),
        guard_cells=(1, 2),
        method=method,
        looks=looks,
        pfa=pfa,
        training_axis="range",
    )
    normalized = cfar_power_2d(white, **options)
    colored = cfar_power_2d(white * scales, **options)
    np.testing.assert_array_equal(normalized.detections, colored.detections)
    rate = colored.detections[:, 5].mean()
    assert abs(rate - pfa) < 4 * np.sqrt(pfa * (1 - pfa) / trials)


def select(
    power,
    background,
    *,
    metric="power",
    group_metric=None,
    grouped=False,
    limit=1,
    grouping="connected",
    peak_radius=(1, 1),
):
    """用可手算的功率图构造检测接口，测试不依赖实际 CFAR 的选中结果。"""
    cfar = CFARResult(power > 0, np.zeros_like(power), background_power=background)
    return CandidateSelector(metric, group_metric, grouping, peak_radius).process(
        cfar,
        None,
        {
            "detection_power": power,
            "config": ProcessorConfig(max_detections=limit, group_detections=grouped),
        },
    )


def test_background_ratio_ranking_preserves_weak_target_above_local_background():
    """20/10 比 8/1 更弱；低绝对功率单元不应因频率噪声底不同而排后。"""
    power, background = np.zeros((3, 7)), np.ones((3, 7))
    power[0, 1], background[0, 1] = 20, 10
    power[2, 5] = 8
    raw, ranked = select(power, background), select(power, background, metric="background_ratio")
    np.testing.assert_array_equal(raw.indices, [[0, 1]])
    np.testing.assert_array_equal(ranked.indices, [[2, 5]])
    assert ranked.scores[0] == 8 and ranked.truncated_count == 1
    assert not ranked.indices.flags.writeable and not ranked.scores.flags.writeable
    scaled = np.array([100, 2, 0.1])[:, None]
    again = select(power * scaled, background * scaled, metric="background_ratio")
    np.testing.assert_array_equal(again.indices, ranked.indices)
    np.testing.assert_array_equal(again.scores, ranked.scores)


def test_grouping_and_ranking_can_use_separate_metrics():
    """同连通区域聚合的度量可固定为功率，独立考察排序的影响。"""
    power = np.array([[0, 9, 5, 0]], float)
    background = np.array([[1, 9, 1, 1]], float)
    ratio = select(power, background, metric="background_ratio", grouped=True)
    original_group = select(
        power, background, metric="background_ratio", group_metric="power", grouped=True
    )
    np.testing.assert_array_equal(ratio.indices, [[0, 2]])
    np.testing.assert_array_equal(original_group.indices, [[0, 1]])
    assert ratio.raw_cell_count == 2 and ratio.candidate_count == 1


def test_zero_background_ties_and_empty_selection_are_explicit():
    """无噪声参考用 +inf 表示，不引入任意噪声底；并列采用稳定行优先。"""
    power = np.array([[2, 0, 3]], float)
    selected = select(power, np.zeros_like(power), metric="background_ratio", limit=2)
    np.testing.assert_array_equal(selected.indices, [[0, 0], [0, 2]])
    assert selected.describe()["scores"] == ["+inf", "+inf"]
    empty = select(np.zeros_like(power), np.zeros_like(power), metric="background_ratio")
    assert empty.indices.shape == (0, 2) and empty.truncated_count == 0
    with pytest.raises(ValueError, match="background_power"):
        select(power, None, metric="background_ratio")


@pytest.mark.parametrize("indices", [[[0, 0], [0, 0]], [[-1, 0]], [[2, 0]], [[0, 1]]])
def test_custom_candidate_cannot_duplicate_escape_or_invent_detection(indices):
    mask = np.array([[True, False], [True, True]])
    selected = CandidateSelection(
        np.array(indices), np.ones(len(indices)), "custom", "custom", 3, len(indices)
    )
    with pytest.raises(ValueError, match="候选"):
        validate_selection(selected, mask, 3)


def test_local_peaks_keep_two_targets_connected_by_detected_bridge():
    """两个可分辨峰之间仍有过门限低谷；连通不等于同一物理目标。"""
    power = np.array([[0, 9, 2, 3, 8, 0]], float)
    background = np.ones_like(power)
    connected = select(power, background, grouped=True, limit=4)
    peaks = select(power, background, grouped=True, limit=4, grouping="local_maxima")
    np.testing.assert_array_equal(connected.indices, [[0, 1]])
    np.testing.assert_array_equal(peaks.indices, [[0, 1], [0, 4]])
    assert peaks.raw_cell_count == 4 and peaks.candidate_count == 2
    assert peaks.truncated_count == 0


@pytest.mark.parametrize("radius", [(0, 0), (0, 2), (2, 0), (1, 2), (3, 1)])
def test_local_maxima_match_brute_force_rectangular_oracle(radius):
    """独立逐格邻域求解对照，覆盖非方形窗口、单轴关闭和非检测强值。"""
    rng = np.random.default_rng(391)
    power = rng.uniform(0, 100, (7, 11))
    mask = rng.random(power.shape) > 0.25
    expected = []
    for d, r in np.argwhere(mask):
        ds = slice(max(0, d - radius[0]), d + radius[0] + 1)
        rs = slice(max(0, r - radius[1]), r + radius[1] + 1)
        if power[d, r] == power[ds, rs][mask[ds, rs]].max():
            expected.append((d, r))
    expected.sort(key=lambda x: -power[x])
    cfar = CFARResult(mask, np.zeros_like(power), background_power=np.ones_like(power))
    out = CandidateSelector(grouping="local_maxima", peak_radius=radius).process(
        cfar,
        None,
        {
            "detection_power": power,
            "config": ProcessorConfig(max_detections=100, group_detections=True),
        },
    )
    np.testing.assert_array_equal(out.indices, expected)


def test_local_peaks_plateaus_edges_budget_and_no_doppler_wrap():
    """平台只保留首格；两端各自成峰，预算在峰值提取后按分数截断。"""
    power = np.zeros((7, 10))
    power[0, :2], power[-1, :2], power[3:5, 5:7] = 10, 20, 30
    peaks = select(power, np.ones_like(power), grouped=True, limit=2, grouping="local_maxima")
    np.testing.assert_array_equal(peaks.indices, [[3, 5], [6, 0]])
    assert peaks.candidate_count == 3 and peaks.truncated_count == 1
    scaled = select(power * 3, np.ones_like(power), grouped=True, limit=3, grouping="local_maxima")
    np.testing.assert_array_equal(scaled.indices, [[3, 5], [6, 0], [0, 0]])
    infinite = select(
        power,
        np.zeros_like(power),
        metric="background_ratio",
        grouped=True,
        limit=3,
        grouping="local_maxima",
    )
    np.testing.assert_array_equal(infinite.indices, [[0, 0], [3, 5], [6, 0]])


def test_local_peaks_metric_empty_and_grouping_disabled():
    """局部峰度量独立于排序，关闭聚合时全体检测格仍进入排序。"""
    power, bg = np.array([[9.0, 6.0, 4.0]]), np.array([[9.0, 1.0, 1.0]])
    by_ratio = select(power, bg, metric="background_ratio", grouping="local_maxima", grouped=True)
    by_power = select(
        power,
        bg,
        metric="background_ratio",
        group_metric="power",
        grouping="local_maxima",
        grouped=True,
    )
    np.testing.assert_array_equal(by_ratio.indices, [[0, 1]])
    np.testing.assert_array_equal(by_power.indices, [[0, 0]])
    empty = select(np.zeros((2, 3)), np.ones((2, 3)), grouping="local_maxima", grouped=True)
    assert empty.indices.shape == (0, 2)
    off = select(power, bg, grouping="local_maxima", limit=10)
    assert off.candidate_count == 3


@pytest.mark.parametrize("radius", [None, 2, (1,), (1, 2, 3), (-1, 2), (True, 1), (1.0, 2)])
def test_local_peaks_invalid_radius_rejected(radius):
    with pytest.raises(ValueError, match="peak_radius"):
        CandidateSelector(grouping="local_maxima", peak_radius=radius)


def test_candidate_default_identity_compatible_and_peak_settings_explicit():
    assert CandidateSelector().describe()["parameters"] == {"metric": "power", "group_metric": None}
    stage = CandidateSelector(grouping="local_maxima", peak_radius=[2, 4])
    assert stage.peak_radius == (2, 4)
    assert stage.describe()["parameters"]["peak_radius"] == [2, 4]
    with pytest.raises(ValueError, match="peak_radius"):
        CandidateSelector(peak_radius=(2, 4))
    with pytest.raises(ValueError, match="grouping"):
        CandidateSelector(grouping="unknown")
