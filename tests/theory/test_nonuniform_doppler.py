"""非均匀慢时间投影的物理和协议测试。"""

import json

import numpy as np
import pytest

from radarforge import ChannelDescriptor, NonuniformDoppler, RadarProcessor, RangeProfileBlock
from radarforge.processing import doppler_fft
from radarforge.runtime import save_processing_result


def _block(times, *, phase_convention="receive", fc_hz=10e9):
    """构造一个单通道、单距离单元的实际观测块。"""
    times = np.asarray(times, dtype=float)
    fd = 1250.0
    # receive 约定中，普通 FFT 的正频率对应负径向速度；测试只验证频率投影。
    values = np.exp(2j * np.pi * fd * times)[None, :, None].astype(np.complex128)
    return RangeProfileBlock(
        values,
        np.array([300.0]),
        times,
        (ChannelDescriptor("rx0", "rx", (0.0, 0.0, 0.0), True),),
        phase_convention,
        True,
        True,
        {"fc_hz": fc_hz, "range_method": "external"},
        {"iq_unit": "normalized"},
    )


def test_nonuniform_projection_peaks_at_actual_frequency_with_jittered_times():
    """抖动采样仍按实际时间相干叠加，峰值应接近输入 Doppler。"""
    times = np.arange(32) * 1e-4 + np.sin(np.arange(32)) * 2e-6
    axis = np.linspace(800.0, 1700.0, 901)
    result = NonuniformDoppler(tuple(axis), slow_window=None).process(_block(times), None, {})
    peak = int(np.argmax(np.abs(result.data[0, :, 0])))
    assert result.data.shape == (1, axis.size, 1)
    assert result.doppler_axis_hz[peak] == pytest.approx(1250.0, abs=1.1)
    assert result.velocity_axis_mps[peak] < 0.0


def test_nonuniform_projection_matches_direct_uniform_dft_grid():
    """规则时间和 FFT 频率网格上，显式投影与未归一化 FFT 一致。"""
    n = 16
    pri = 1e-4
    block = _block(np.arange(n) * pri)
    axis = np.fft.fftshift(np.fft.fftfreq(n, pri))
    direct = NonuniformDoppler(tuple(axis), slow_window=None).process(block, None, {})
    expected = np.fft.fftshift(np.fft.fft(block.data, axis=1), axes=1)
    np.testing.assert_allclose(direct.data, expected, rtol=1e-12, atol=1e-12)


def test_regular_fft_keeps_rejecting_jittered_time_axis():
    """普通 FFT 的拒绝边界保持清晰，必须显式替换为非均匀节点。"""
    block = _block(np.arange(8) * 1e-4 + np.array([0, 0, 1e-6, 0, 0, 0, 0, 0]))
    with pytest.raises(ValueError, match="均匀脉冲时间"):
        doppler_fft(block.data, block.pulse_times_s, block.range_axis_m, fc_hz=10e9)


def test_processor_accepts_explicit_frequency_axis_with_different_bin_count():
    """处理器允许非均匀节点输出用户指定的 D，而不强制 D 等于脉冲数。"""
    block = _block(np.arange(16) * 1e-4 + np.sin(np.arange(16)) * 1e-6)
    axis = tuple(np.linspace(-3000.0, 3000.0, 33))
    processor = RadarProcessor().with_step("doppler", NonuniformDoppler(axis, slow_window=None))
    result = processor.process(block)
    assert result.rdm.data.shape == (1, 33, 1)
    assert result.rdm.doppler_axis_hz.shape == (33,)


def test_saved_result_exposes_doppler_implementation_metadata(tmp_path):
    """保存协议保留频率网格与实际时间投影的实现身份。"""
    block = _block(np.arange(8) * 1e-4 + np.sin(np.arange(8)) * 1e-6)
    processor = RadarProcessor().with_step(
        "doppler", NonuniformDoppler(tuple(np.linspace(-3000.0, 3000.0, 17)), slow_window=None)
    )
    result = processor.process(block)
    path = save_processing_result(tmp_path / "cpi", result)
    metadata = json.loads((tmp_path / "cpi" / "result.json").read_text(encoding="utf-8"))
    implementation = metadata["doppler_implementation"]["parameters"]
    assert implementation["projection"] == "complex_nonuniform_dft"
    assert implementation["time_basis"] == "actual_pulse_times_s"
    assert path.endswith("/cpi")


def test_nonuniform_frequency_axis_must_be_strictly_increasing():
    """频率重复或倒序会造成不可解释的谱坐标，构造时直接拒绝。"""
    with pytest.raises(ValueError, match="严格递增"):
        NonuniformDoppler((0.0, 1.0, 1.0))


def test_nonuniform_projection_rejects_unknown_phase_convention():
    """未知相位方向不能生成带符号速度轴。"""
    with pytest.raises(ValueError, match="相位约定"):
        NonuniformDoppler((0.0, 1.0)).process(
            _block(np.arange(8) * 1e-4, phase_convention="unknown"), None, {}
        )
