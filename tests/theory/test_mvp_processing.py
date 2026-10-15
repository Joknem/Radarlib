"""MVP 的 PD、FMCW、坐标轴和 CFAR 理论测试。"""

from __future__ import annotations

import numpy as np
import pytest

from radarforge import PointTarget, Radar, Scene
from radarforge.processing import ca_cfar_2d


def test_pd_mvp_recovers_single_target_range_and_velocity() -> None:
    """PD 匹配滤波和慢时间 FFT 能回收单目标的物理坐标。"""
    target = PointTarget(300.0, radial_velocity_mps=3.0)
    radar = Radar.pulsed_lfm(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        pulse_width_s=10e-6,
        pri_s=100e-6,
        n_pulses=64,
        fs_adc_hz=50e6,
        n_fast_samples=512,
    )
    result = radar.simulate(Scene([target]))

    assert result.mode == "pd"
    assert result.range_compressed is not None
    assert result.rdm is not None
    peak = np.unravel_index(np.abs(result.rdm.data).argmax(), result.rdm.data.shape)
    range_bin_m = 299_792_458.0 / (2.0 * radar.fs_adc_hz)
    velocity_bin_mps = (299_792_458.0 / radar.fc_hz) / (2.0 * radar.n_pulses * radar.pri_s)
    assert abs(result.rdm.range_axis_m[peak[1]] - target.range_m) <= range_bin_m
    assert (
        abs(result.rdm.velocity_axis_mps[peak[0]] - target.radial_velocity_mps) <= velocity_bin_mps
    )


def test_fmcw_mvp_recovers_single_target_range() -> None:
    """FMCW Dechirp 和快时间 FFT 能回收静止目标距离。"""
    target = PointTarget(300.0)
    radar = Radar.fmcw(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        chirp_duration_s=20e-6,
        chirp_period_s=25e-6,
        n_chirps=32,
        fs_adc_hz=50e6,
    )
    result = radar.simulate(Scene([target]))

    assert result.dechirped_if is not None
    assert result.rdm is not None
    peak = np.unravel_index(np.abs(result.rdm.data).argmax(), result.rdm.data.shape)
    range_bin_m = 299_792_458.0 / (2.0 * radar.bandwidth_hz)
    assert abs(result.rdm.range_axis_m[peak[1]] - target.range_m) <= range_bin_m * 2
    assert result.rdm.velocity_axis_mps[peak[0]] == pytest.approx(0.0)


def test_fmcw_mvp_maps_receding_motion_to_positive_velocity() -> None:
    """当前 `tx * conj(rx)` 约定下，远离目标应落在正速度一侧。"""
    target = PointTarget(300.0, radial_velocity_mps=30.0)
    radar = Radar.fmcw(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        chirp_duration_s=20e-6,
        chirp_period_s=25e-6,
        n_chirps=128,
        fs_adc_hz=50e6,
    )
    result = radar.simulate(Scene([target]))

    peak = np.unravel_index(np.abs(result.rdm.data).argmax(), result.rdm.data.shape)
    velocity_bin_mps = (299_792_458.0 / radar.fc_hz) / (2.0 * radar.n_chirps * radar.chirp_period_s)
    assert result.rdm.velocity_axis_mps[peak[0]] > 0.0
    assert (
        abs(result.rdm.velocity_axis_mps[peak[0]] - target.radial_velocity_mps) <= velocity_bin_mps
    )


def test_cfar_detects_an_isolated_peak_and_rejects_edges() -> None:
    """二维 CA-CFAR 能识别中心强目标，边缘没有完整训练窗时不检测。"""
    rng = np.random.default_rng(7)
    data = rng.normal(size=(16, 24)) + 1j * rng.normal(size=(16, 24))
    data[8, 12] = 100.0 + 0.0j
    result = ca_cfar_2d(data, training_cells=(3, 3), guard_cells=(1, 1), threshold_scale=5.0)

    assert result.detections[8, 12]
    assert not np.any(result.detections[:4])
    assert np.isinf(result.threshold_power[0, 0])


def test_public_radar_api_rejects_unknown_backend() -> None:
    """MVP 不应静默接受尚未实现的后端名称。"""
    radar = Radar.pulsed_lfm(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        pulse_width_s=10e-6,
        pri_s=100e-6,
        n_pulses=4,
        fs_adc_hz=50e6,
        n_fast_samples=64,
    )
    with pytest.raises(ValueError, match="backend"):
        radar.simulate(Scene([PointTarget(300.0)]), backend="wgpu")
