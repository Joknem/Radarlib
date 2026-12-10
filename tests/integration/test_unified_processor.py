"""复数距离像边界、观测值处理与独立后端的理论/集成验收。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    ChannelDescriptor,
    FMCWRadar,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RangeProfileBlock,
    Scene,
    SNRNoise,
    UniformLinearArray,
)
from radarforge.processing import ca_cfar_2d, doppler_fft, fmcw_range_fft


@pytest.fixture(params=["pd", "fmcw"])
def acquisition(request):
    """相同目标与阵列覆盖两种相位方向。"""
    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160, rx_array=array)
        if request.param == "pd"
        else FMCWRadar(10e9, 8e6, 20e-6, 25e-6, 32, 8e6, rx_array=array)
    )
    return radar.simulate(
        Scene([PointTarget(300, azimuth_deg=-25)]),
        noise=SNRNoise(snr_db=10, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=8,
    )


@pytest.mark.parametrize("dr,dc", [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)])
def test_cfar_guard_is_centered(dr, dc):
    """中心和八个保护邻居均不得泄漏进训练区。"""
    data = np.ones((15, 15), complex)
    data[7 + dr, 7 + dc] = 100
    result = ca_cfar_2d(data, (2, 2), (1, 1), 5)
    assert result.threshold_power[7, 7] == pytest.approx(5)
    data[7, 10] = 3
    result = ca_cfar_2d(data, (2, 2), (1, 1), 5)
    assert result.threshold_power[7, 7] == pytest.approx(5 * (39 + 9) / 40)
    assert np.isinf(result.threshold_power[0, 0])


def test_direct_observation_and_legacy_axes(acquisition):
    """观测 FFT 与独立 NumPy FFT 一致；有真值与否不改变正常处理。"""
    block = acquisition.range_profiles
    processor = RadarProcessor.from_config(
        {"slow_window": "rect", "training_cells": (2, 2), "max_detections": 8}
    )
    output = processor.process(block)
    expected = np.fft.fftshift(np.fft.fft(np.where(block.validity, block.data, 0), axis=1), axes=1)
    np.testing.assert_allclose(output.rdm.data, expected, rtol=1e-12, atol=1e-12)
    no_truth = replace(block, provenance={"source": "future_device"})
    np.testing.assert_array_equal(processor.process(no_truth).rdm.data, output.rdm.data)
    assert abs(output.detections[0].azimuth_deg + 25) <= 1
    assert abs(output.detections[0].range_m - 300) <= 299792458 / (2 * 2e6)
    assert not output.rdm.data.flags.writeable
    assert block.data.shape[0] == 4
    legacy = RadarProcessor.from_config({"max_detections": 4}).process(block)
    valid = np.broadcast_to(np.all(block.validity, axis=1)[:, None], block.data.shape)
    np.testing.assert_allclose(
        legacy.rdm.data[valid], acquisition.rdm.data[valid], rtol=1e-12, atol=1e-12
    )


def test_fmcw_distance_boundary_is_independent():
    """纯拍频 Range FFT 对照独立 DFT，并验证缺载频只输出 Hz。"""
    n, p, fs, slope = 32, 16, 1e6, 1e11
    signal = np.exp(2j * np.pi * (3 * np.arange(n)[None, :] / n + 2 * np.arange(p)[:, None] / p))
    distance, ranges = fmcw_range_fft(signal, fs, slope, "rect")
    np.testing.assert_allclose(distance, np.fft.fft(signal, axis=1)[:, : n // 2], atol=1e-12)
    result = doppler_fft(
        distance, np.arange(p) * 1e-3, ranges, phase_convention="conjugated", slow_window="rect"
    )
    assert result.velocity_axis_mps is None
    peak = np.unravel_index(abs(result.data).argmax(), result.data.shape)
    assert result.doppler_axis_hz[peak[0]] == pytest.approx(125)
    assert result.range_axis_m[peak[1]] == pytest.approx(3 * fs / n * 299792458 / (2 * slope))


def test_missing_metadata_and_bad_time(acquisition):
    """未知信息保持缺失，非均匀时序不生成伪 Doppler。"""
    block = acquisition.range_profiles
    processor = RadarProcessor.from_config({"max_detections": 2})
    unknown = replace(
        block,
        acquisition={**block.acquisition, "fc_hz": None},
        channels=tuple(ChannelDescriptor(str(i)) for i in range(4)),
    )
    out = processor.process(unknown)
    assert out.rdm.velocity_axis_mps is None
    assert all(d.azimuth_deg is None for d in out.detections)
    times = block.pulse_times_s.copy()
    times[10] += (times[1] - times[0]) / 4
    with pytest.raises(ValueError, match="均匀"):
        processor.process(replace(block, pulse_times_s=times))
    with pytest.raises(ValueError, match="相干"):
        processor.process(replace(block, pulse_coherent=False))


def test_invalid_sample_does_not_contaminate_fft(acquisition):
    """无效样本不能传播 NaN，整脉冲缺失明确拒绝。"""
    block = acquisition.range_profiles
    values, valid = block.data.copy(), block.validity.copy()
    valid[0, 3, 20] = False
    values[0, 3, 20] = np.nan
    output = RadarProcessor().process(replace(block, data=values, validity=valid))
    assert np.isfinite(output.rdm.data).all()
    assert not np.any(output.cfar.detections[:, 20])
    valid[:, 3] = False
    with pytest.raises(ValueError, match="缺失"):
        RadarProcessor().process(replace(block, data=values, validity=valid))


def test_contract_copy_and_validation(acquisition):
    """边界复制样本并冻结元数据，禁止重复距离处理和错轴。"""
    block = acquisition.range_profiles
    original = block.data.copy()
    copy = replace(block, data=original.astype(np.complex64))
    original[:] = 0
    assert copy.data.dtype == np.complex64 and np.any(copy.data)
    with pytest.raises(ValueError):
        copy.data[0, 0, 0] = 0
    with pytest.raises(TypeError):
        copy.acquisition["fc_hz"] = 1
    for changes in (
        {"stage": "raw_iq"},
        {"data": block.data[0]},
        {"range_axis_m": block.range_axis_m[::-1]},
        {"phase_convention": "guess"},
    ):
        with pytest.raises(ValueError):
            replace(block, **changes)


def test_external_function_step(acquisition):
    """用户替换一个步骤无需读取来源或 Scene，原处理器不受影响。"""

    def scale(block, context):
        assert set(context) == {"config"}
        return block.with_data(block.data * 2, operation="external_gain:2")

    base = RadarProcessor.from_config({"max_detections": 2})
    custom = base.with_step("calibration", scale)
    normal, changed = (
        base.process(acquisition.range_profiles),
        custom.process(acquisition.range_profiles),
    )
    np.testing.assert_allclose(changed.rdm.data, 2 * normal.rdm.data)
    assert not base.steps
    assert isinstance(changed.range_profiles, RangeProfileBlock)
