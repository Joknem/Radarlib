"""有限样本置信保证的独立检验；覆盖等值、样本不足与验证分母。"""

from math import comb

import numpy as np
import pytest
from scipy.stats import binomtest

from radarforge import (
    binomial_upper_summary,
    calibrate_stratified_threshold,
    calibrate_tolerance_threshold,
)


def test_order_statistic_is_smallest_rank_meeting_exact_combinatorial_bound():
    """用有限项组合求和独立核验秩和方向，避免 CDF 尾部方向写反。"""
    n, p, confidence = 100, 0.1, 0.95
    result = calibrate_tolerance_threshold(range(n), event_probability=p, confidence=confidence)
    k = result["rank"]
    failure = sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(n - k + 1))
    previous = failure + comb(n, n - k + 1) * p ** (n - k + 1) * (1 - p) ** (k - 1)
    assert failure <= 1 - confidence < previous
    assert result["failure_probability_bound"] == pytest.approx(failure)
    assert result["threshold"] == np.nextafter(float(k - 1), np.inf)


def test_minimum_independent_sample_count_and_ties_are_not_optimistic():
    """5%/95% 最少 59 次；等值不能用包含式比较重新接纳，None 不删除分母。"""
    with pytest.raises(ValueError, match="至少需要 59"):
        calibrate_tolerance_threshold([None] * 58, event_probability=0.05)
    empty = calibrate_tolerance_threshold([None] * 59, event_probability=0.05)
    assert empty["n_trials"] == empty["no_event_trials"] == 59
    assert empty["threshold"] > 0 and empty["order_value"] is None
    tied = calibrate_tolerance_threshold([12.0] * 59, event_probability=0.05)
    assert not 12.0 >= tied["threshold"]


def test_repeated_calibration_has_conditional_coverage_for_known_continuous_law():
    """对均匀分布，真实尾概率可直接计算；反复生成标定集检查置信覆盖。"""
    n, p, confidence, repeats = 128, 0.05, 0.95, 12000
    result = calibrate_tolerance_threshold(np.arange(n), event_probability=p, confidence=confidence)
    samples = np.random.default_rng(2189).uniform(size=(repeats, n))
    thresholds = np.partition(samples, result["rank"] - 1, axis=1)[:, result["rank"] - 1]
    failed = np.mean(1 - thresholds > p)
    expected = result["failure_probability_bound"]
    assert abs(failed - expected) < 5 * np.sqrt(expected * (1 - expected) / repeats)
    assert failed < 1 - confidence


def test_stratified_union_bound_and_common_threshold():
    """场景不能混为一个经验分布；公共门限至少满足每个场景自己的要求。"""
    strata = {"white": list(range(128)), "correlated": list(range(100, 228))}
    result = calibrate_stratified_threshold(strata, event_probability=0.05)
    assert result["confidence_lower_bound"] >= 0.95
    assert result["threshold"] == result["strata"]["correlated"]["threshold"]
    assert all(r["confidence"] == 0.975 for r in result["strata"].values())
    with pytest.raises(ValueError, match="不足"):
        calibrate_stratified_threshold({"a": [None] * 59, "b": [None] * 59}, event_probability=0.05)


@pytest.mark.parametrize("events,trials", [(0, 100), (10, 100), (100, 100), (1, 2)])
def test_validation_upper_bound_matches_exact_binomial_inversion(events, trials):
    """独立二项检验反演，零事件的上界不能报告为零。"""
    result = binomial_upper_summary(events, trials)
    expected = binomtest(events, trials, alternative="less").proportion_ci(method="exact")
    assert result["upper_bound"] == pytest.approx(expected.high, abs=1e-12)
    assert result["upper_bound"] > 0
    assert binomial_upper_summary(0, 0)["upper_bound"] == 1
    assert binomial_upper_summary(0, 0)["rate"] is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, 1 + 0j, [1]])
def test_invalid_trial_never_becomes_no_event(bad):
    with pytest.raises(ValueError):
        calibrate_tolerance_threshold([None] * 100 + [bad], event_probability=0.05)


def test_invalid_probability_counts_and_unrepresentable_threshold():
    for p in (0, 1, True, float("nan")):
        with pytest.raises(ValueError):
            calibrate_tolerance_threshold([1] * 100, event_probability=p)
    for events, trials in ((True, 1), (1, 0), (-1, 10), (1, 1.5)):
        with pytest.raises(ValueError):
            binomial_upper_summary(events, trials)
    with pytest.raises(ValueError, match="有限"):
        calibrate_tolerance_threshold([np.finfo(float).max] * 100, event_probability=0.05)
