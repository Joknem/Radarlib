"""TDM 时间差、虚拟阵列、300 MHz 采样与理想分辨力验收。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    ArrayGeometry,
    CFARResult,
    ChannelDescriptor,
    FMCWRadar,
    GeometricRadar,
    GeometricScene,
    LFMConfig,
    LFMWaveform,
    LinearTrajectory,
    NonuniformDoppler,
    NonuniformTDMSnapshotSelector,
    PointScatterer,
    RadarProcessor,
    RangeProfileBlock,
    SampleCovariance,
    SpatialAngleEstimator,
    TDMDemultiplexer,
)
from radarforge.mimo import ScheduledWaveform
from radarforge.processing import matched_filter


@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("phase,sign", [("receive", 1), ("conjugated", -1)])
def test_tdm_phase_compensation_uses_observed_frequency(phase, sign, recorded):
    """已知单元 Doppler，Tx 间时间相位与空间相位分别处理。"""
    fc, slot, cycles, n_rx, n_tx = 10e9, 40e-6, 32, 4, 2
    wavelength = 299792458 / fc
    positions = np.arange(n_rx) * wavelength / 2
    tx = np.array([[0, 0, 0], [0, n_rx * wavelength / 2, 0]])
    times = np.arange(cycles * n_tx) * slot
    events = np.arange(len(times)) % n_tx
    fd = 5 / (cycles * n_tx * slot)
    angles = 25
    channels = tuple(
        ChannelDescriptor(str(i), "rx", (0, y, 0), True) for i, y in enumerate(positions)
    )
    spatial = np.exp(
        sign
        * 2j
        * np.pi
        * (positions[:, None] + tx[events, 1])
        / wavelength
        * np.sin(np.deg2rad(angles))
    )
    data = np.zeros((n_rx, len(times), 40), complex)
    data[:, :, 20] = spatial * np.exp(2j * np.pi * fd * times)
    block = RangeProfileBlock(
        data,
        np.arange(40.0),
        times,
        channels,
        phase,
        True,
        True,
        {
            "range_method": "external",
            "fc_hz": fc,
            "tdm_schedule": {
                "event_tx_indices": events.tolist(),
                "tx_positions_m": tx.tolist(),
                "slot_period_s": slot,
            },
        },
        {"iq_unit": "normalized"},
    )
    processor = RadarProcessor.from_config({"slow_window": "rect", "group_detections": True})
    if recorded:
        hashes = [f"{i:064x}" for i in range(len(times))]
        block = replace(block, provenance={"frontend_pulse_records": {"receiver": hashes}})
    corrected = processor.with_step("calibration", TDMDemultiplexer()).process(block)
    uncorrected = processor.with_step("calibration", TDMDemultiplexer(False)).process(block)
    detection = corrected.detections[0]
    assert detection.azimuth_deg == pytest.approx(angles, abs=0.5)
    assert detection.doppler_hz == pytest.approx(fd)
    assert abs(uncorrected.detections[0].azimuth_deg - angles) > 1
    assert corrected.rdm.data.shape == (8, 32, 40)
    if recorded:
        grouped = corrected.range_profiles.provenance["frontend_pulse_records"]["receiver"]
        assert len(grouped) == cycles and len(set(grouped)) == cycles
        # 后一个 Tx 的观测不同也必须改变该循环的来源证据。
        hashes[1] = "f" * 64
        changed = replace(block, provenance={"frontend_pulse_records": {"receiver": hashes}})
        other = TDMDemultiplexer().process(changed, None, {})
        assert other.provenance["frontend_pulse_records"]["receiver"][0] != grouped[0]


def test_tdm_arbitrary_fixed_cycle_order_preserves_offsets_and_mapping():
    """非 0..Tx-1 的固定循环仍按实际时隙建立虚拟通道。"""
    fc, slot, cycles, n_rx, n_tx = 10e9, 40e-6, 8, 2, 2
    wavelength = 299792458 / fc
    order = np.array([1, 0])
    events = np.tile(order, cycles)
    times = np.arange(len(events)) * slot
    positions = np.arange(n_rx) * wavelength / 2
    tx = np.array([[0, 0, 0], [0, n_rx * wavelength / 2, 0]])
    channels = tuple(
        ChannelDescriptor(str(i), "rx", (0, y, 0), True) for i, y in enumerate(positions)
    )
    data = np.zeros((n_rx, len(times), 24), complex)
    # 每个物理时隙写入一个可区分的样本，验证 [1,0] 不会被当作 [0,1]。
    for pulse, tx_index in enumerate(events):
        data[:, pulse, 10] = (tx_index + 1) * (np.arange(n_rx) + 1)
    block = RangeProfileBlock(
        data,
        np.arange(24.0),
        times,
        channels,
        "receive",
        True,
        True,
        {
            "range_method": "external",
            "fc_hz": fc,
            "tdm_schedule": {
                "event_tx_indices": events.tolist(),
                "cycle_tx_indices": order.tolist(),
                "tx_positions_m": tx.tolist(),
                "slot_period_s": slot,
            },
        },
        {"iq_unit": "normalized"},
    )
    result = (
        RadarProcessor.from_config({"slow_window": "rect"})
        .with_step("calibration", TDMDemultiplexer())
        .process(block)
    )
    demuxed = result.range_profiles
    assert demuxed.data.shape == (n_tx * n_rx, cycles, 24)
    np.testing.assert_array_equal(demuxed.data[:n_rx, :, 10], data[:, 1::2, 10])
    np.testing.assert_array_equal(demuxed.data[n_rx:, :, 10], data[:, 0::2, 10])
    np.testing.assert_array_equal(demuxed.pulse_times_s, times[::2])
    assert demuxed.acquisition["tdm_cycle_order"] == (1, 0)
    np.testing.assert_allclose(
        demuxed.acquisition["channel_time_offsets_s"], [slot, slot, 0.0, 0.0]
    )


def test_tdm_duplicate_tx_in_cycle_is_rejected():
    """循环缺少某个 Tx 时不能静默产生不完整虚拟阵列。"""
    fc, slot = 10e9, 40e-6
    channels = tuple(ChannelDescriptor(str(i), "rx", (0, i * 0.01, 0), True) for i in range(2))
    block = RangeProfileBlock(
        np.ones((2, 4, 8), complex),
        np.arange(8.0),
        np.arange(4) * slot,
        channels,
        "receive",
        True,
        True,
        {
            "range_method": "external",
            "fc_hz": fc,
            "tdm_schedule": {
                "event_tx_indices": [0, 0, 0, 0],
                "cycle_tx_indices": [0, 0],
                "tx_positions_m": [[0, 0, 0], [0, 0.02, 0]],
                "slot_period_s": slot,
            },
        },
        {"iq_unit": "normalized"},
    )
    with pytest.raises(ValueError, match="每个 Tx 一次"):
        RadarProcessor.from_config({"slow_window": "rect"}).with_step(
            "calibration", TDMDemultiplexer()
        ).process(block)


def test_tdm_fixed_cycle_with_idle_slot_is_demultiplexed_by_explicit_schedule():
    """保护空时隙使用 -1，不会被误分配成任意 Tx 的虚拟通道。"""
    fc, slot, cycles, n_rx = 10e9, 40e-6, 6, 2
    cycle = np.array([1, -1, 0])
    events = np.tile(cycle, cycles)
    times = np.arange(len(events)) * slot
    channels = tuple(ChannelDescriptor(str(i), "rx", (0, i * 0.01, 0), True) for i in range(n_rx))
    tx = np.array([[0, 0, 0], [0, 0.02, 0]])
    data = np.zeros((n_rx, len(events), 8), complex)
    for pulse, tx_index in enumerate(events):
        data[:, pulse, 3] = 99 if tx_index < 0 else (tx_index + 1) * (np.arange(n_rx) + 1)
    block = RangeProfileBlock(
        data,
        np.arange(8.0),
        times,
        channels,
        "receive",
        True,
        True,
        {
            "range_method": "external",
            "fc_hz": fc,
            "tdm_schedule": {
                "event_tx_indices": events.tolist(),
                "cycle_tx_indices": cycle.tolist(),
                "tx_positions_m": tx.tolist(),
                "slot_period_s": slot,
            },
        },
        {"iq_unit": "normalized"},
    )
    demuxed = TDMDemultiplexer().process(block, None, {})
    assert demuxed.data.shape == (4, cycles, 8)
    np.testing.assert_array_equal(demuxed.data[:n_rx, :, 3], np.repeat([[1], [2]], cycles, axis=1))
    np.testing.assert_array_equal(demuxed.data[n_rx:, :, 3], np.repeat([[2], [4]], cycles, axis=1))
    assert demuxed.acquisition["tdm_cycle_order"] == (1, -1, 0)
    assert demuxed.acquisition["tdm_idle_slots"] == 1
    np.testing.assert_allclose(
        demuxed.acquisition["channel_time_offsets_s"], [2 * slot, 2 * slot, 0.0, 0.0]
    )


def test_complete_tdm_frontend_still_uses_common_processor():
    """三维逐 Tx/Rx 发射传播、距离 FFT、解复用、Doppler、测角闭环。"""
    wavelength = 299792458 / 10e9
    radar = FMCWRadar(10e9, 30e6, 30e-6, 50e-6, 64, 2e6)
    angle = np.deg2rad(20)
    direction = np.array([np.cos(angle), np.sin(angle), 0])
    speed = 3 / (32 * 2 * 50e-6) * wavelength / 2
    scene = GeometricScene(
        (PointScatterer(LinearTrajectory(tuple(300 * direction), tuple(speed * direction))),)
    )
    frontend = GeometricRadar(
        radar,
        ArrayGeometry.ula(4, wavelength / 2),
        model="narrowband",
        tx_positions_m=((0, 0, 0), (0, 2 * wavelength, 0)),
        event_tx_indices=tuple(np.arange(64) % 2),
    )
    block = frontend.acquire(scene).range_profiles
    result = (
        RadarProcessor.from_config({"group_detections": True})
        .with_step("calibration", TDMDemultiplexer())
        .process(block)
    )
    assert result.detections[0].azimuth_deg == pytest.approx(20, abs=0.5)
    assert result.detections[0].velocity_mps == pytest.approx(speed)
    with pytest.raises(ValueError, match="完整"):
        RadarProcessor().with_step("calibration", TDMDemultiplexer()).process(
            block.slice_pulses(1, 33)
        )


def test_tdm_frontend_preserves_fixed_idle_slot_schedule():
    """三维前端把保护空时隙写入标准采集元数据，后端仍可按循环解复用。"""
    wavelength = 299792458 / 10e9
    radar = FMCWRadar(10e9, 30e6, 30e-6, 50e-6, 60, 2e6)
    direction = np.array([np.cos(np.deg2rad(15)), np.sin(np.deg2rad(15)), 0])
    scene = GeometricScene((PointScatterer(LinearTrajectory(tuple(300 * direction))),))
    cycle = (1, -1, 0)
    frontend = GeometricRadar(
        radar,
        ArrayGeometry.ula(2, wavelength / 2),
        model="narrowband",
        tx_positions_m=((0, 0, 0), (0, 2 * wavelength, 0)),
        event_tx_indices=tuple(cycle * 20),
        cycle_tx_indices=cycle,
    )
    block = frontend.acquire(scene).range_profiles
    schedule = block.acquisition["tdm_schedule"]
    assert schedule["cycle_tx_indices"] == cycle
    demuxed = TDMDemultiplexer().process(block, None, {})
    assert demuxed.data.shape == (4, 20, block.data.shape[-1])
    assert demuxed.acquisition["tdm_idle_slots"] == 1


def test_nonuniform_tdm_event_times_are_preserved_for_explicit_doppler():
    """非周期 Tx 事件保留真实时间；固定循环解复用必须显式拒绝。"""
    wavelength = 299792458 / 10e9
    radar = FMCWRadar(10e9, 20e6, 30e-6, 50e-6, 6, 2e6)
    event_times = np.array([0.0, 60.0, 130.0, 190.0, 260.0, 320.0]) * 1e-6
    events = (0, 1, 0, 1, 0, 1)
    frontend = GeometricRadar(
        radar,
        ArrayGeometry.ula(2, wavelength / 2),
        model="narrowband",
        tx_positions_m=((0, 0, 0), (0, 2 * wavelength, 0)),
        event_tx_indices=events,
        event_times_s=tuple(event_times),
    )
    direction = np.array([np.cos(np.deg2rad(15)), np.sin(np.deg2rad(15)), 0.0])
    scene = GeometricScene((PointScatterer(LinearTrajectory(tuple(300 * direction))),))
    block = frontend.acquire(scene).range_profiles
    np.testing.assert_allclose(block.pulse_times_s, event_times)
    schedule = block.acquisition["tdm_schedule"]
    assert schedule["schedule_kind"] == "nonuniform"
    np.testing.assert_allclose(schedule["event_times_s"], event_times)
    with pytest.raises(ValueError, match="非周期 TDM"):
        RadarProcessor().with_step("calibration", TDMDemultiplexer()).process(block)


def test_nonuniform_tdm_virtual_snapshots_recover_angle_after_actual_time_projection():
    """非周期 Tx 事件按实际时间投影后，虚拟 ULA 仍恢复已知方位。"""
    fc, fd, angle = 10e9, 1375.0, 20.0
    wavelength = 299792458 / fc
    times = np.array([0, 60, 130, 190, 260, 320, 390, 450]) * 1e-6
    events = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    tx = np.array([[0.0, 0.0, 0.0], [0.0, wavelength, 0.0]])
    rx = np.array([[0.0, 0.0, 0.0], [0.0, wavelength / 2, 0.0]])
    virtual_positions = (tx[:, None, :] + rx[None, :, :]).reshape(-1, 3)
    steering = np.exp(2j * np.pi / wavelength * virtual_positions[:, 1] * np.sin(np.deg2rad(angle)))
    data = np.zeros((2, len(times), 4), complex)
    for pulse, (time, tx_index) in enumerate(zip(times, events, strict=True)):
        data[:, pulse, 2] = steering[2 * tx_index : 2 * tx_index + 2] * np.exp(
            2j * np.pi * fd * time
        )
    channels = tuple(
        ChannelDescriptor(str(i), "rx", tuple(position), True) for i, position in enumerate(rx)
    )
    block = RangeProfileBlock(
        data,
        np.arange(4.0),
        times,
        channels,
        "receive",
        True,
        True,
        {
            "range_method": "external",
            "fc_hz": fc,
            "tdm_schedule": {
                "schedule_kind": "nonuniform",
                "event_times_s": times.tolist(),
                "event_tx_indices": events.tolist(),
                "tx_positions_m": tx.tolist(),
                "slot_period_s": 50e-6,
            },
        },
        {"iq_unit": "normalized"},
    )
    frequency_axis = np.linspace(-3000.0, 3000.0, 241)

    def detector(observed, context):
        index = int(np.argmin(abs(context["rdm"].doppler_axis_hz - fd)))
        detections = np.zeros(observed.shape, dtype=bool)
        detections[index, 2] = True
        power = abs(observed) ** 2
        return CFARResult(
            detections,
            np.full(observed.shape, 1e-12),
            power,
            np.full(observed.shape, 1e-12),
            "synthetic_single_cell",
        )

    processor = (
        RadarProcessor.from_config({"scan_angles_deg": tuple(np.linspace(-60, 60, 241))})
        .with_step("doppler", NonuniformDoppler(tuple(frequency_axis), slow_window=None))
        .with_step("detector", detector)
        .with_step("snapshots", NonuniformTDMSnapshotSelector(slow_window=None))
        .with_step("covariance", SampleCovariance())
        .with_step("angle", SpatialAngleEstimator("bartlett"))
    )
    result = processor.process(block)

    assert result.rdm.data.shape == (2, len(frequency_axis), 4)
    assert result.detections[0].azimuth_deg == pytest.approx(angle, abs=0.5)
    metadata = result.angle_spectra[0].spatial_metadata["snapshots"]
    assert metadata["scope"] == "nonuniform_tdm_doppler_cell"
    assert metadata["shape"] == [4, 1]
    assert metadata["channels"] == ["tx0/0", "tx0/1", "tx1/0", "tx1/1"]

    neighborhood = processor.with_step(
        "snapshots",
        NonuniformTDMSnapshotSelector(mode="rdm_neighborhood", doppler_radius=2, slow_window=None),
    ).with_step("angle", SpatialAngleEstimator("music", n_sources=1))
    wide = neighborhood.process(block)
    wide_metadata = wide.angle_spectra[0].spatial_metadata["snapshots"]
    assert wide_metadata["scope"] == "nonuniform_tdm_doppler_neighborhood"
    assert wide_metadata["shape"] == [4, 5]
    assert wide_metadata["doppler_associated"] is False
    assert wide.detections[0].azimuth_deg is None
    assert wide.detections[0].azimuth_candidates_deg[0] == pytest.approx(angle, abs=0.5)


def test_transmit_schedule_uses_delayed_time():
    """接收时刻属于另一槽时，实际发射仍由延迟后的时间决定。"""
    from radarforge import LFMPulseTrain, LFMPulseTrainConfig

    waveform = LFMPulseTrain(LFMPulseTrainConfig(LFMConfig(1e6, 2e-6, 8e6), 10e-6, 4))
    a = ScheduledWaveform(waveform, [0, 1, 0, 1], 10e-6, 0)
    b = ScheduledWaveform(waveform, [0, 1, 0, 1], 10e-6, 1)
    times = np.array([1e-6, 11e-6, 21e-6])
    np.testing.assert_array_equal(a.evaluate(times) + b.evaluate(times), waveform.evaluate(times))
    assert a.evaluate(times)[1] == 0


def test_300mhz_resolution_is_not_sampling_spacing():
    """矩形 LFM 的自相关首零约 c/2B，距离采样间隔为 c/2fs。"""
    bandwidth, fs = 300e6, 600e6
    waveform = LFMWaveform(LFMConfig(bandwidth, 0.5e-6, fs, -bandwidth / 2))
    _, samples = waveform.sample()
    compressed, delays = matched_filter(samples[None], samples, fs)
    peak = int(np.argmax(abs(compressed[0])))
    ratio = abs(compressed[0]) / abs(compressed[0, peak])
    assert ratio[peak + 1] > 0.6
    assert ratio[peak + 2] < 0.01
    ranges = delays * 299792458 / 2
    assert ranges[peak + 1] - ranges[peak] == pytest.approx(0.249827048333)
    assert ranges[peak + 2] - ranges[peak] == pytest.approx(0.499654096667)
