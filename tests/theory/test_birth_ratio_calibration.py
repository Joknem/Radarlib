"""MHT 新生质量门的有限样本标定、独立验证和状态接入测试。"""

import numpy as np
import pytest

from radarforge import (
    MultiHypothesisPlanarTracker,
    apply_birth_ratio_calibration,
    calibrate_birth_ratio_threshold,
    validate_birth_ratio_threshold,
)


def test_calibration_and_independent_validation_have_explicit_denominators():
    """标定门限只来自标定集，验证率和 Wilson 区间只来自另一组样本。"""
    calibration = calibrate_birth_ratio_threshold(
        np.arange(512, dtype=float) / 16 - 10,
        target_false_birth_rate=0.05,
        confidence=0.95,
        source="test-no-target",
    )
    assert calibration["format"] == "radarforge-birth-ratio-calibration-v1"
    assert 15.0 < calibration["threshold_db"] < np.max(np.arange(512, dtype=float) / 16 - 10)
    validation = validate_birth_ratio_threshold(
        np.array([-10.0, -3.0, 0.0, 1.0]),
        calibration["threshold_db"],
        target_false_birth_rate=0.05,
    )
    assert validation["trials"] == 4
    assert validation["events"] == 0
    assert validation["rate"] == 0.0
    assert validation["interval"][1] > 0.0
    assert validation["upper_bound"] > 0.0


def test_calibration_can_be_applied_to_fresh_mht_without_mutating_source():
    """应用报告返回空状态副本；已有路径和非 MHT 都被拒绝。"""
    report = calibrate_birth_ratio_threshold([0.0] * 128, target_false_birth_rate=0.1)
    tracker = MultiHypothesisPlanarTracker(max_tracks=2, confirmation_hits=1)
    applied = apply_birth_ratio_calibration(tracker, report)
    assert tracker.birth_ratio_db is None
    assert applied.birth_ratio_db == report["threshold_db"]
    applied.update([], 0.0)
    with pytest.raises(ValueError, match="历史路径"):
        apply_birth_ratio_calibration(applied, report)


@pytest.mark.parametrize(
    "values, kwargs",
    [
        ([], {}),
        ([np.nan], {}),
        ([1.0], {"target_false_birth_rate": 0.0}),
        ([1.0], {"confidence": 1.0}),
    ],
)
def test_invalid_birth_ratio_calibration_is_rejected(values, kwargs):
    with pytest.raises(ValueError):
        calibrate_birth_ratio_threshold(values, **kwargs)


def test_validation_rejects_nonfinite_threshold_and_nonfinite_samples():
    with pytest.raises(ValueError):
        validate_birth_ratio_threshold([0.0, np.inf], 1.0)
    with pytest.raises(ValueError):
        validate_birth_ratio_threshold([0.0, 1.0], np.inf)
