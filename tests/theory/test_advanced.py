"""高级处理的独立解析和统计验收，不借用待测算法生成参考答案。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    MTI,
    CFARDetector,
    ChannelCalibration,
    ChannelDescriptor,
    RadarProcessor,
    RangeMigrationCorrection,
    RangeProfileBlock,
    UniformLinearArray,
    cfar_power_2d,
    detection_peaks,
    esprit,
    estimate_covariance,
    music_spectrum,
    mvdr_spectrum,
    root_music,
)


def make_block(data, times=None, ranges=None):
    """显式构造观测接口，不附带任何场景真值。"""
    m, p, r = data.shape
    return RangeProfileBlock(
        data,
        np.arange(r, dtype=float) if ranges is None else ranges,
        np.arange(p) * 1e-3 if times is None else times,
        tuple(ChannelDescriptor(str(i), "rx", (0, i * 0.015, 0), False) for i in range(m)),
        "receive",
        True,
        True,
        {"fc_hz": 10e9, "range_method": "external"},
        {"iq_unit": "normalized"},
    )


def test_mti_response_and_state():
    """复正弦差分增益精确为 (1-exp(-jω))^order，跨块与连续执行一致。"""
    omega = 0.37
    data = np.broadcast_to(np.exp(1j * omega * np.arange(48))[None, :, None], (2, 48, 12)).copy()
    for order in (1, 2):
        stage = MTI(order)
        state = stage.prepare({})
        first = stage.process(make_block(data[:, :24]), state, {})
        saved = stage.snapshot(state)
        second = stage.process(
            make_block(data[:, 24:], times=np.arange(24, 48) * 1e-3), stage.restore(saved), {}
        )
        combined = np.concatenate([first.data, second.data], axis=1)
        expected = data[:, order:] * (1 - np.exp(-1j * omega)) ** order
        np.testing.assert_allclose(combined, expected, atol=1e-14)
        assert first.pulse_times_s[0] == pytest.approx(order * 1e-3)
        dc = stage.process(make_block(np.ones((1, 16, 8), complex)), stage.prepare({}), {})
        np.testing.assert_allclose(dc.data, 0, atol=1e-15)


def test_calibration_and_duplicate_rejection():
    """已知复增益失配校正，并防止二次应用。"""
    gains = np.array([1, 2j, -0.5])
    observed = make_block(np.broadcast_to(gains[:, None, None], (3, 16, 32)).copy())
    stage = ChannelCalibration(tuple(1 / gains))
    corrected = stage.process(observed, None, {})
    np.testing.assert_allclose(corrected.data, 1)
    assert all(c.calibrated for c in corrected.channels)
    with pytest.raises(ValueError, match="重复"):
        stage.process(corrected, None, {})


def test_complex_migration_shift():
    """整数格点目标逐脉冲移动一格，补偿后聚集且相位不丢失。"""
    p, n = 12, 128
    data = np.zeros((1, p, n), complex)
    phase = np.exp(1j * 0.2 * np.arange(p))
    data[0, np.arange(p), 40 + np.arange(p)] = phase
    block = make_block(data, times=np.arange(p, dtype=float))
    result = RangeMigrationCorrection(1).process(block, None, {})
    np.testing.assert_allclose(result.data[0, :, 40], phase, atol=1e-13)
    assert np.all(np.argmax(abs(result.data[0]), axis=1) == 40)


def test_fractional_migration_shift_concentrates_complex_envelope():
    """分数距离单元走动经频域相移后仍保持复包络并聚集到参考格。"""
    pulses, bins = 32, 256
    spacing_m = 0.01
    times = np.arange(pulses, dtype=float) * 0.01
    velocity_mps = 0.8
    center = 80.0
    shifts = velocity_mps * times / spacing_m
    grid = np.arange(bins, dtype=float)[None, :]
    envelope = np.exp(-0.5 * ((grid - (center + shifts[:, None])) / 1.1) ** 2)
    slow_phase = np.exp(1j * 0.17 * np.arange(pulses))
    data = slow_phase[:, None] * envelope
    block = make_block(data[None], times=times, ranges=np.arange(bins, dtype=float) * spacing_m)
    result = RangeMigrationCorrection(velocity_mps).process(block, None, {})

    peak_bins = np.argmax(abs(result.data[0]), axis=1)
    assert np.max(abs(peak_bins - center)) <= 1
    # 参考距离格的相干和应明显高于未补偿时；相位因子本身不能被当成幅度平移。
    before = abs(np.sum(data[:, int(center)] * slow_phase.conj()))
    after = abs(np.sum(result.data[0, :, int(center)] * slow_phase.conj()))
    assert after > 4 * before


def test_carrier_phase_compensation_is_explicit():
    """接收相位约定下，显式载频补偿消除走动引起的公共相位变化。"""
    pulses, bins = 16, 256
    fc_hz = 10e9
    c = 299792458.0
    spacing_m = 1e-3
    times = np.arange(pulses, dtype=float) * 1e-3
    velocity_mps = 1.0
    center = 100.0
    ranges = np.arange(bins, dtype=float) * spacing_m
    target_range = ranges[int(center)] + velocity_mps * times
    shifts = velocity_mps * times / spacing_m
    grid = np.arange(bins, dtype=float)[None, :]
    envelope = np.exp(-0.5 * ((grid - (center + shifts[:, None])) / 1.0) ** 2)
    receive_phase = np.exp(-4j * np.pi * fc_hz * target_range / c)
    data = receive_phase[:, None] * envelope
    block = make_block(data[None], times=times, ranges=ranges)
    block = replace(block, acquisition={**block.acquisition, "fc_hz": fc_hz})

    kept = RangeMigrationCorrection(velocity_mps).process(block, None, {})
    compensated = RangeMigrationCorrection(velocity_mps, compensate_carrier=True).process(
        block, None, {}
    )
    kept_phase = kept.data[0, :, int(center)]
    compensated_phase = compensated.data[0, :, int(center)]
    # 用单位复数平均测量相位一致性，避免直接 unwrap 被载频相位绕回影响。
    kept_coherence = abs(np.sum(kept_phase / np.maximum(abs(kept_phase), 1e-12))) / pulses
    compensated_coherence = (
        abs(np.sum(compensated_phase / np.maximum(abs(compensated_phase), 1e-12))) / pulses
    )
    assert compensated_coherence > 0.99
    assert kept_coherence < 0.8


@pytest.mark.parametrize("method,looks", [("ca", 1), ("ca", 4), ("os", 1)])
def test_cfar_monte_carlo_false_alarm(method, looks):
    """独立 Gamma 背景单元以独立试验验证 Pfa，而非把相关邻居当重复样本。"""
    rng = np.random.default_rng(41)
    pfa = 0.05
    hits = 0
    trials = 3000
    # 各试验仅取一个独立 CUT，训练窗不相互共享随机观测。
    for _ in range(trials):
        power = rng.gamma(looks, 1, size=(7, 7))
        output = cfar_power_2d(
            power, training_cells=(2, 2), guard_cells=(1, 1), method=method, pfa=pfa, looks=looks
        )
        hits += bool(output.detections[3, 3])
    assert abs(hits / trials - pfa) < 4 * np.sqrt(pfa * (1 - pfa) / trials)


def test_cfar_single_look_formula_and_mask():
    """CA 指数背景阈值因子对照闭式 N(Pfa^(-1/N)-1)。"""
    pfa = 1e-3
    output = cfar_power_2d(np.ones((15, 15)), training_cells=(2, 2), guard_cells=(1, 1), pfa=pfa)
    assert output.threshold_power[7, 7] == pytest.approx(40 * (pfa ** (-1 / 40) - 1))
    mask = np.ones((15, 15), bool)
    mask[7, 8] = False
    invalid = cfar_power_2d(
        np.ones((15, 15)), training_cells=(2, 2), guard_cells=(1, 1), pfa=pfa, validity=mask
    )
    assert np.isinf(invalid.threshold_power[7, 7])


def test_aggregation_preserves_distinct_regions():
    """连通区域输出最强单元，两个不相连区域仍为两点。"""
    power = np.zeros((8, 8))
    power[2, 2] = 8
    power[2, 3] = 4
    power[6, 6] = 6
    np.testing.assert_array_equal(detection_peaks(power > 0, power), [[2, 2], [6, 6]])


@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_subspace_angles_independent_complex_sources(convention):
    """独立正交慢时间复音调，解析空间相位验证四种算法与相位符号。"""
    m, k = 10, 512
    fc = 10e9
    array = UniformLinearArray(m, 299792458 / fc / 2)
    truth = np.array([-21.0, 28.0])
    sign = 1 if convention == "receive" else -1
    steering = np.exp(sign * 1j * np.pi * np.arange(m)[:, None] * np.sin(np.deg2rad(truth)))
    signals = np.exp(2j * np.pi * np.array([13, 37])[:, None] * np.arange(k) / k)
    rng = np.random.default_rng(18)
    x = steering @ signals + 0.01 * (rng.normal(size=(m, k)) + 1j * rng.normal(size=(m, k)))
    scan = np.arange(-60, 60.1, 0.25)
    for function in (music_spectrum, mvdr_spectrum):
        kwargs = {"n_sources": 2} if function is music_spectrum else {}
        result = function(x, array, fc, scan, phase_convention=convention, **kwargs)
        for angle in truth:
            selection = abs(scan - angle) < 5
            estimate = scan[selection][np.argmax(result.power[selection])]
            assert abs(estimate - angle) <= 0.25
    for function in (root_music, esprit):
        np.testing.assert_allclose(
            function(x, array, fc, n_sources=2, phase_convention=convention), truth, atol=0.05
        )
    covariance = estimate_covariance(x)
    np.testing.assert_allclose(covariance.matrix, covariance.matrix.conj().T, atol=1e-13)
    assert np.linalg.eigvalsh(covariance.matrix).min() > 0


def test_coherent_sources_need_spatial_smoothing():
    """相干双源原始信号协方差秩一，子阵平滑恢复两源子空间。"""
    array = UniformLinearArray(12, 299792458 / 10e9 / 2)
    tone = np.exp(2j * np.pi * np.arange(128) / 17)
    data = (array.steering_vector(-20, 10e9) + 0.7j * array.steering_vector(25, 10e9))[
        :, None
    ] * tone
    original = estimate_covariance(data)
    assert np.linalg.matrix_rank(original.matrix, tol=1e-8) == 1
    smooth = estimate_covariance(data, smoothing_elements=8, forward_backward=True)
    assert np.linalg.matrix_rank(smooth.matrix, tol=1e-8) == 2
    np.testing.assert_allclose(
        esprit(data, array, 10e9, n_sources=2, smoothing_elements=8, forward_backward=True),
        [-20, 25],
        atol=1e-8,
    )


def test_multichannel_detector_power_is_reported():
    """多通道检测门限、点迹功率与显示必须引用同一个统计量。"""
    rng = np.random.default_rng(3)
    data = rng.normal(size=(3, 32, 40)) + 1j * rng.normal(size=(3, 32, 40))
    data[:, :, 20] += 10
    block = make_block(data)
    block = replace(
        block, calibration={**block.calibration, "noise_channel_model": "independent_equal_power"}
    )
    processor = RadarProcessor().with_step("detector", CFARDetector(sum_channels=True))
    result = processor.process(block)
    np.testing.assert_allclose(result.detection_power, np.sum(abs(result.rdm.data) ** 2, axis=0))


@pytest.mark.parametrize("method", ["os", "trimmed"])
def test_multichannel_ordered_cfar_requires_and_accepts_explicit_scale(method):
    """多通道功率积累的 OS/Trimmed 只走独立标定倍率，不能伪造解析 Pfa。"""
    rng = np.random.default_rng(17)
    data = rng.normal(size=(3, 32, 40)) + 1j * rng.normal(size=(3, 32, 40))
    base = make_block(data)
    block = replace(
        base,
        calibration={**base.calibration, "noise_channel_model": "independent_equal_power"},
    )
    processor = RadarProcessor().with_step(
        "detector",
        CFARDetector(method=method, pfa=None, threshold_scale=6.0, sum_channels=True),
    )
    result = processor.process(block)
    expected_model = "trimmed_upper_tail" if method == "trimmed" else f"{method}:explicit_scale"
    assert result.cfar.background_model.startswith(expected_model)
    np.testing.assert_allclose(result.detection_power, np.sum(abs(result.rdm.data) ** 2, axis=0))
    if method == "os":
        with pytest.raises(ValueError, match="单 look"):
            RadarProcessor().with_step(
                "detector", CFARDetector(method="os", pfa=0.01, sum_channels=True)
            ).process(block)
