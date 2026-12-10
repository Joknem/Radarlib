"""独立解析场验证历史的复数插值、运动空间相位、边界与背景变换。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    AdaptiveHistoryPolicy,
    ChannelDescriptor,
    LinearTrajectory,
    MotionAlignedHistorySelector,
    RangeProfileBlock,
    SpatialSnapshotsUnavailable,
)
from radarforge.history_motion import _stencil


def analytic_capture(convention="receive", *, stationary=False):
    """直接由解析高斯复包络与三维平面波构造 IQ，不调用待测插值/导向函数。"""
    times = 10 + np.arange(32) * 0.002
    position, velocity = np.array([80.0, 10, 20]), np.array([20.0, 500, -100])
    if stationary:
        velocity[:] = 0
    p = position + (times - 10)[:, None] * velocity
    radii = np.sqrt(np.sum(p * p, axis=1))
    directions = p / radii[:, None]
    fc, c = 10e9, 299792458.0
    locations = c / fc / 2 * np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 2, 1]])
    sign = 1 if convention == "receive" else -1
    steering = np.exp(sign * 2j * np.pi * fc / c * (locations @ directions.T))
    ranges = np.arange(400) * 0.5
    offset = (ranges[None] - radii[:, None]) / 0.5
    envelope = np.exp(-(offset**2) / 18 + 0.4j * offset)
    phase = np.exp(7j * np.arange(32))
    data = steering[:, :, None] * phase[None, :, None] * envelope[None]
    block = RangeProfileBlock(
        data,
        ranges,
        times,
        tuple(ChannelDescriptor(str(i), "rx", tuple(p), True) for i, p in enumerate(locations)),
        convention,
        True,
        True,
        {"fc_hz": fc, "range_method": "external"},
        {"iq_unit": "normalized"},
    )
    selector = MotionAlignedHistorySelector(
        range_indices=tuple(range(400)),
        trajectory=LinearTrajectory(tuple(position), tuple(velocity)),
        reference_time_s=10,
        range_gate_m=2,
        interpolation_half_width=12,
        history_cpis=4,
        max_age_s=1,
    )
    return block, selector, phase


def observed_window(block, selector):
    """四帧共享状态，最后一次窗口包含全部实际观测。"""
    state = selector.prepare({})
    for i in range(4):
        current = block.slice_pulses(i * 8, (i + 1) * 8)
        window = selector.observe(current, state, {})
    return current, state, window


@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_moving_complex_envelope_and_3d_relative_phase(convention):
    block, selector, carrier = analytic_capture(convention)
    current, state, window = observed_window(block, selector)
    t = np.mean(current.pulse_times_s)
    p = np.array([80.0, 10, 20]) + (t - 10) * np.array([20.0, 500, -100])
    radius = np.linalg.norm(p)
    r = int(np.rint(radius / 0.5))
    result = selector.process(current, state, {"spatial_history": window, "range_bin": r})
    sign = 1 if convention == "receive" else -1
    relative = np.array([c.position_m for c in block.channels])
    spatial = np.exp(sign * 2j * np.pi * 10e9 / 299792458 * (relative @ (p / radius)))
    offset = (block.range_axis_m[r] - radius) / 0.5
    expected = spatial[:, None] * carrier[None] * np.exp(-(offset**2) / 18 + 0.4j * offset)
    np.testing.assert_allclose(result.data, expected, atol=5e-4, rtol=0)
    # 插值对所有通道使用相同权重，独立检验每列相对相位，不让公共相位抵消掩盖符号错误。
    relative_error = np.angle((result.data / result.data[0]) / spatial[:, None])
    np.testing.assert_allclose(relative_error, 0, atol=2e-14)
    meta = result.selection["history"]
    assert meta["used_cpis"] == 4 and result.data.shape == (4, 32)
    assert not result.doppler_associated and not result.data.flags.writeable
    assert meta["carrier_phase_compensated"] is False
    np.testing.assert_array_equal(window.read(r, meta["frames"]), result.data)


def test_static_prior_is_exact_original_sample_and_invalid_neighbors_do_not_matter():
    block, selector, _ = analytic_capture(stationary=True)
    r = int(np.rint(np.linalg.norm([80, 10, 20]) / 0.5))
    valid = block.validity.copy()
    valid[:, :, r - 1] = False
    block = replace(block, validity=valid)
    current, state, window = observed_window(block, selector)
    result = selector.process(current, state, {"spatial_history": window, "range_bin": r})
    np.testing.assert_array_equal(result.data, block.data[:, :, r])
    assert all(
        g == 1 for f in result.selection["history"]["frames"] for g in f["white_range_noise_gain"]
    )


def test_integer_fractional_stencils_and_white_noise_gain():
    indices, weights = _stencil(np.array([20.0, 20.5, 20.25]), 8)
    np.testing.assert_array_equal(weights[0], (indices[0] == 20).astype(float))
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-16)
    rng = np.random.default_rng(909)
    noise = (rng.normal(size=(120000, 16)) + 1j * rng.normal(size=(120000, 16))) / np.sqrt(2)
    measured = np.mean(abs(noise @ weights.T) ** 2, axis=0)
    np.testing.assert_allclose(measured, np.sum(weights**2, axis=1), rtol=0.012)
    assert np.sum(weights[1] ** 2) < 1


def test_support_holes_gate_and_invalid_samples_are_not_zero_filled():
    block, selector, _ = analytic_capture()
    current, state, window = observed_window(block, selector)
    with pytest.raises(SpatialSnapshotsUnavailable, match="距离门"):
        selector.process(current, state, {"spatial_history": window, "range_bin": 300})
    r = int(np.rint(window.motion(np.array([window.target_time_s]))[2] / 0.5))
    frames = []
    for frame in window.frames:
        valid = frame.validity.copy()
        valid[:, :, :] = False
        frames.append(replace(frame, validity=valid))
    bad = replace(window, frames=tuple(frames))
    with pytest.raises(SpatialSnapshotsUnavailable, match="完整支撑"):
        selector.process(current, state, {"spatial_history": bad, "range_bin": r})
    selection = [{"frame_id": 0, "column_indices": list(range(8))}]
    assert window.read(0, selection) is None
    for items in [[], selection * 2, [{"frame_id": 99, "column_indices": [0]}]]:
        with pytest.raises(ValueError):
            window.read(r, items)
    # 非连续 ROI 不允许跨过缺失格假装插值有效。
    hole = replace(selector, range_indices=(r, r + 1))
    cur, st, win = observed_window(block, hole)
    with pytest.raises(SpatialSnapshotsUnavailable):
        hole.process(cur, st, {"spatial_history": win, "range_bin": r})


def test_large_range_small_displacement_and_range_velocity_coupling():
    block, selector, _ = analytic_capture()
    _, _, window = observed_window(block, selector)
    window = replace(
        window,
        trajectory=LinearTrajectory((100000, 0, 0), (0.001, 0, 0), (0.002, 0, 0)),
        reference_time_s=0,
        target_time_s=0,
        range_doppler_factor_s=0.25,
    )
    shifts, rotation, predicted = window.motion(np.array([0.0, 1.0]))
    np.testing.assert_allclose(shifts, [0, (0.002 + 0.25 * 0.002) / 0.5], atol=1e-16)
    np.testing.assert_array_equal(rotation, np.ones((4, 2)))
    assert predicted == 100000.00025


def test_adaptive_history_keeps_aligned_suffix_and_records_rejected_prefix():
    block, selector, _ = analytic_capture()
    current, state, window = observed_window(block, selector)
    aligned = replace(
        selector,
        consistency=AdaptiveHistoryPolicy(
            max_shape_distance=0.8,
            max_phase_spread_rad=1.2,
            max_power_deviation_db=20,
            min_cpis=2,
        ),
    )
    result = aligned.process(
        current,
        state,
        {
            "spatial_history": window,
            "range_bin": int(np.rint(float(window.motion([window.target_time_s])[2]) / 0.5)),
        },
    )
    meta = result.selection["history"]
    assert meta["used_cpis"] == 4
    assert meta["discarded_frame_ids"] == ()
    assert meta["stationarity_assumed"] is False
    assert all(item["status"] == "consistent" for item in meta["consistency"]["frames"])

    wrong = replace(
        aligned,
        trajectory=replace(
            selector.trajectory,
            velocity_mps=(20.0, 300.0, -100.0),
        ),
    )
    wrong_window = observed_window(block, wrong)[2]
    wrong_current, wrong_state, _ = observed_window(block, wrong)
    wrong_range = int(np.rint(float(wrong_window.motion([wrong_window.target_time_s])[2]) / 0.5))
    result = wrong.process(
        wrong_current,
        wrong_state,
        {"spatial_history": wrong_window, "range_bin": wrong_range},
    )
    assert result.data.shape[1] == 16
    assert result.selection["history"]["discarded_frame_ids"] == (0, 1)
    assert result.selection["history"]["used_cpis"] == 2


def test_adaptive_history_rejects_when_consistent_suffix_is_too_short():
    block, selector, _ = analytic_capture()
    wrong = replace(
        selector,
        trajectory=replace(selector.trajectory, velocity_mps=(20.0, 300.0, -100.0)),
        consistency=AdaptiveHistoryPolicy(
            max_shape_distance=0.05,
            max_phase_spread_rad=0.05,
            max_power_deviation_db=2,
            min_cpis=3,
        ),
    )
    current, state, window = observed_window(block, wrong)
    r = int(np.rint(float(window.motion([window.target_time_s])[2]) / 0.5))
    with pytest.raises(SpatialSnapshotsUnavailable, match="不一致"):
        wrong.process(current, state, {"spatial_history": window, "range_bin": r})


def test_uncentered_fft_phase_is_restored_after_fractional_interpolation():
    block, selector, _ = analytic_capture()
    n = 256
    # 独立求一个加 Hann 窗音调在非整数 k 的 DTFT，验证 FFT 距离谱的相位中心。
    aperture = np.hanning(n)
    time = np.arange(n)
    signal = aperture * np.exp(2j * np.pi * 80.35 * time / n)
    values = np.fft.fft(signal)
    queries = np.array([79.25, 80.5, 81.75])
    indices, weights = _stencil(queries, 12)
    ramp = np.pi * (n - 1) / n
    estimate = np.sum(
        values[indices] * weights * np.exp(1j * ramp * (indices - queries[:, None])), axis=1
    )
    expected = np.exp(-2j * np.pi * queries[:, None] * time / n) @ signal
    np.testing.assert_allclose(estimate, expected, atol=0.04, rtol=0)
    naive = np.sum(values[indices] * weights, axis=1)
    assert np.max(abs(naive - expected)) > 10
    fft_block = replace(
        block,
        acquisition={**block.acquisition, "range_method": "range_fft"},
        calibration={**block.calibration, "range_input_samples": n},
    )
    window = selector.observe(fft_block.slice_pulses(0, 8), selector.prepare({}), {})
    assert window.range_phase_ramp_rad_per_bin == ramp
    with pytest.raises(ValueError, match="range_input_samples"):
        selector.observe(
            replace(fft_block, calibration=block.calibration), selector.prepare({}), {}
        )


@pytest.mark.parametrize(
    "change",
    [
        {"trajectory": None},
        {"range_gate_m": None},
        {"range_gate_m": 0},
        {"mode": "rdm_cell"},
        {"interpolation_half_width": True},
        {"interpolation_half_width": 1},
        {"reference_time_s": float("nan")},
        {"range_doppler_factor_s": float("inf")},
    ],
)
def test_invalid_motion_contract_rejected(change):
    _, selector, _ = analytic_capture()
    with pytest.raises(ValueError):
        replace(selector, **change)


def test_nonuniform_or_incoherent_inputs_rejected():
    block, selector, _ = analytic_capture()
    for changed in [
        replace(block, range_axis_m=block.range_axis_m**1.01),
        replace(block, channel_coherent=False),
    ]:
        with pytest.raises(ValueError, match="均匀距离轴"):
            selector.observe(changed, selector.prepare({}), {})
