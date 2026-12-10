"""运动先验拟合的公式、单位和失败边界测试。"""

from types import SimpleNamespace

import numpy as np
import pytest

from radarforge import (
    DetectionObservation,
    MotionAlignedHistorySelector,
    MotionPriorBank,
    MotionPriorUnavailable,
    OnlineMotionPriorConfig,
    estimate_motion_prior,
    estimate_track_prior,
    estimate_track_priors,
    fit_linear_motion_prior,
)


def test_cartesian_linear_fit_recovers_position_and_velocity():
    times = np.arange(5, dtype=float)
    positions = np.column_stack((100 + 3 * times, -20 + 2 * times, 5 - times))
    prior = fit_linear_motion_prior(times, positions, reference_time_s=2)
    assert prior.sample_count == 5
    assert prior.position_rmse_m < 1e-12
    np.testing.assert_allclose(prior.trajectory.position_m, [106, -16, 3])
    np.testing.assert_allclose(prior.trajectory.velocity_mps, [3, 2, -1])
    assert prior.describe()["source"] == "observations"


def test_spherical_detection_fit_uses_declared_angle_convention():
    observations = [
        DetectionObservation(
            float(t),
            float(np.hypot(300 + 2 * t, 40 + t)),
            np.rad2deg(np.arctan2(40 + t, 300 + 2 * t)),
        )
        for t in range(4)
    ]
    prior = estimate_motion_prior(observations, reference_time_s=1.5)
    assert prior.source == "detections"
    np.testing.assert_allclose(prior.trajectory.velocity_mps[:2], [2, 1], atol=1e-12)
    np.testing.assert_allclose(prior.trajectory.velocity_mps[2], 0, atol=1e-12)


def test_track_prior_groups_multiple_tracks_and_keeps_planar_boundary():
    values = []
    for track_id, offset in ((1, 0), (2, 100)):
        for t in range(4):
            values.append(
                SimpleNamespace(
                    track_id=track_id,
                    time_s=float(t),
                    position_m=(10 + offset + 2 * t, -3 + t),
                )
            )
    priors = estimate_track_priors(values)
    assert set(priors) == {1, 2}
    np.testing.assert_allclose(priors[1].trajectory.velocity_mps, [2, 1, 0])
    assert priors[1].source == "planar_track"
    one = estimate_track_prior(values[:4])
    assert one.track_id == 1


def test_motion_history_selector_records_estimator_diagnostics():
    prior = fit_linear_motion_prior(
        [0, 1, 2], [[300, 20, 0], [302, 21, 0], [304, 22, 0]], reference_time_s=1
    )
    selector = MotionAlignedHistorySelector.from_estimate(
        prior, range_indices=(1, 2), range_gate_m=30
    )
    description = selector.describe()
    assert description["parameters"]["prior_metadata"]["sample_count"] == 3
    assert selector.prior_metadata["source"] == "observations"


def test_motion_prior_bank_selects_one_track_and_rejects_ambiguity():
    first = fit_linear_motion_prior([0, 1, 2], [[300, 0, 0], [300, 0, 0], [300, 0, 0]])
    second = fit_linear_motion_prior([0, 1, 2], [[600, 0, 0], [600, 0, 0], [600, 0, 0]])
    bank = MotionPriorBank({4: first, 9: second})
    selected = bank.select(time_s=1, range_m=602, max_range_error_m=10)
    assert selected.track_id == 9
    assert selected.describe()["candidates"][0]["range_error_m"] == pytest.approx(2)
    with pytest.raises(MotionPriorUnavailable, match="ambiguous"):
        bank.select(time_s=1, range_m=450, max_range_error_m=200)
    selector = MotionAlignedHistorySelector.from_bank(bank, range_indices=(1, 2), range_gate_m=20)
    assert selector.describe()["parameters"]["prior_bank"]["track_ids"] == [4, 9]


def test_online_motion_prior_configuration_is_bounded_and_serializable():
    config = OnlineMotionPriorConfig(min_samples=4, max_history=8, max_track_age_s=0.5)
    assert config.describe()["max_history"] == 8
    selector = MotionAlignedHistorySelector.from_online(
        config, range_indices=(1, 2), range_gate_m=20
    )
    assert selector.describe()["parameters"]["online_prior"]["min_samples"] == 4
    with pytest.raises(ValueError, match="有界历史"):
        OnlineMotionPriorConfig(min_samples=5, max_history=4)


@pytest.mark.parametrize(
    "times, positions, message",
    [
        ([0, 0], [[1, 0, 0], [2, 0, 0]], "递增"),
        ([0], [[1, 0, 0]], "足够"),
    ],
)
def test_motion_prior_rejects_invalid_time_support(times, positions, message):
    with pytest.raises(MotionPriorUnavailable, match=message):
        fit_linear_motion_prior(times, positions)


def test_motion_prior_rejects_large_residual_instead_of_returning_false_prior():
    with pytest.raises(MotionPriorUnavailable, match="超过门限"):
        fit_linear_motion_prior(
            [0, 1, 2, 3],
            [[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]],
            max_position_rmse_m=0.1,
        )
