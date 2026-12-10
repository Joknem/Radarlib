"""统计工具独立验收：分母、配对、门控、有限标定秩及无歧义能力检查。"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import binomtest

from radarforge.evaluation import (
    binomial_summary,
    calibrate_threshold,
    independent_mean_summary,
    indexed_seed,
    match_points,
    paired_trials,
    spectrum_peaks,
)


@pytest.mark.parametrize("hits,total", [(0, 100), (100, 100), (13, 200), (1, 2)])
def test_wilson_interval_has_finite_sample_uncertainty(hits, total):
    """与独立 SciPy 实现对照；零虚警不能声称真实 Pfa 为零。"""
    result = binomial_summary(hits, total)
    expected = binomtest(hits, total).proportion_ci(method="wilson")
    np.testing.assert_allclose(result["interval"], [expected.low, expected.high], atol=1e-15)
    assert result["interval"][1] > result["interval"][0]
    assert binomial_summary(0, 0)["rate"] is None
    assert independent_mean_summary([0, 0, 0])["interval"] is None


def test_global_gated_assignment_does_not_reuse_or_accept_distant_peaks():
    """全局匹配优先最多命中；同一峰不能重复解释两个目标。"""
    result = match_points([[0], [1.5]], [[0.7], [-0.9]], [1])
    assert len(result["matches"]) == 2
    result = match_points([[-3], [3]], [[0]], [4])
    assert len(result["matches"]) == 1 and len(result["missed"]) == 1
    result = match_points([[1, 2]], [[1, 100]], [2, 2])
    assert result["missed"] == [0] and result["unassigned"] == [0]
    assert match_points([], [[3]], [1])["unassigned"] == [0]
    with pytest.raises(ValueError):
        match_points([[1]], [[2]], [0])


def test_peak_extraction_has_no_truth_local_search_and_keeps_edges():
    """端点峰、真值无关的全谱排序及平坦谱缺失结果。"""
    spectrum = SimpleNamespace(
        statistic="power", scan_angles_deg=np.arange(7.0), power=np.array([9, 0, 5, 0, 6, 0, 7])
    )
    np.testing.assert_array_equal(spectrum_peaks(spectrum, max_peaks=2), [0, 6])
    spectrum.power = np.ones(7)
    assert not spectrum_peaks(spectrum, max_peaks=2).size


def test_named_seed_and_paired_failures_do_not_change_other_branches():
    """观测仅生成一次，分支只收到观测；错误、漏检和无定义误差分别保存。"""
    observations = []

    def generate(seed):
        x = np.random.default_rng(seed).normal(size=2)
        x.setflags(write=False)
        observations.append(x)
        return x, {"private_truth": True}

    def good(x):
        assert isinstance(x, np.ndarray) and not x.flags.writeable
        return x[0]

    def broken(x):
        raise ValueError("预设失败")

    def assess(value, truth):
        assert truth["private_truth"]
        return {"metrics": {"detected": value > 0, "error": abs(value) if value > 0 else None}}

    options = dict(
        trials=10,
        seed=9,
        case_id="paired",
        probability_keys=("detected",),
        metric_keys=("error",),
        probability_failure="zero",
    )
    a = paired_trials(generate, {"good": good, "broken": broken}, assess, **options)
    assert len(observations) == 10 and a["summary"]["broken"]["failed_trials"] == 10
    assert a["summary"]["broken"]["probabilities"]["detected"]["rate"] == 0
    assert a["summary"]["broken"]["conditional_metrics"]["error"]["mean"] is None
    b = paired_trials(generate, {"broken": broken, "good": good}, assess, **options)
    assert a["summary"] == b["summary"]
    assert (
        a["summary"]["good"]["conditional_metrics"]["error"]["n_trials"]
        == a["summary"]["good"]["probabilities"]["detected"]["successes"]
    )
    options["probability_failure"] = "missing"
    missing = paired_trials(generate, {"broken": broken}, assess, **options)
    assert missing["summary"]["broken"]["probabilities"]["detected"]["rate"] is None
    assert indexed_seed(9, "paired", 0, "calibration") != a["records"][0]["seed"]
    assert indexed_seed(9, "another_case", 0) != a["records"][0]["seed"]
    incomplete = paired_trials(
        generate, {"good": good}, lambda value, truth: {"metrics": {"detected": True}}, **options
    )
    assert incomplete["summary"]["good"]["failed_trials"] == 10


def test_empirical_threshold_uses_independent_order_statistic():
    """N+1 秩规则的手算对照；稀有事件样本不足时明确拒绝有限门限。"""
    result = calibrate_threshold(np.arange(1, 100), pfa=0.05)
    assert result["order_statistic_rank"] == 95 and result["threshold_scale"] == 95
    assert result["marginal_rank_bound"] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="不足"):
        calibrate_threshold(np.arange(1, 100), pfa=1e-4)
    # 在每次独立试验重做标定，验证边际超限概率，而非冒充条件概率保证。
    rng = np.random.default_rng(883)
    samples = rng.exponential(size=(5000, 100))
    scales = np.partition(samples[:, :99], 94, axis=1)[:, 94]
    rate = np.mean(samples[:, 99] > scales)
    assert abs(rate - 0.05) < 4 * np.sqrt(0.05 * 0.95 / 5000)


def test_ambiguous_array_is_reported_and_root_rejected_before_doppler():
    """超半波长不禁止诊断扫描，但 Root/ESPRIT 不能悄悄返回主值角。"""
    from radarforge import (
        PointTarget,
        PulsedLFMRadar,
        RadarProcessor,
        Scene,
        SpatialAngleEstimator,
        UniformLinearArray,
    )

    radar = PulsedLFMRadar(
        10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160, rx_array=UniformLinearArray(8, 299792458 / 10e9)
    )
    block = radar.acquire(Scene([PointTarget(300, azimuth_deg=30)])).range_profiles
    result = RadarProcessor().process(block)
    assert any("栅瓣" in flag for flag in result.quality_flags)
    for algorithm in ("root_music", "esprit"):
        with pytest.raises(ValueError, match="半波长"):
            RadarProcessor().with_step("angle", SpatialAngleEstimator(algorithm)).preflight(block)
