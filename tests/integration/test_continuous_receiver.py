"""连续接收的独立卷积基准、物理空闲区、分块、文件续算与三维状态恢复。"""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import convolution_matrix
from scipy.signal import lfilter

from radarforge import (
    ArrayGeometry,
    ChannelDescriptor,
    ContinuousReceiverStage,
    FMCWRadar,
    FrontendPipeline,
    GeometricRadar,
    GeometricScene,
    LinearTrajectory,
    PulsedLFMRadar,
    RadarRun,
    ReceiverChain,
    RigidMotion,
    RigidScatterer,
    SNRNoise,
    StreamingSimulationSource,
    WaveformStage,
    load_frontend_record,
    save_frontend_record,
)
from radarforge.frontend_data import SampledIQBlock
from radarforge.results import SignalComponents


def sampled(data, *, capture=None):
    """以 8 Hz 测试采样钟构造明确的连续观测，独立于雷达传播实现。"""
    m, p, n = data.shape
    return SampledIQBlock(
        data,
        np.arange(n) / 8,
        np.arange(p) * n / 8,
        tuple(ChannelDescriptor(str(i)) for i in range(m)),
        8,
        "receive",
        {"fs_adc_hz": 8, **({"receiver_capture": capture} if capture else {})},
        {"iq_unit": "normalized", "time_delay_s": 0},
        stage="processing_iq",
        statistics={"independent_fast_time": True, "independent_pulses": True},
    )


def pulse_slice(block, start, stop):
    """只截取传输脉冲轴，绝对时间不归零。"""
    return replace(
        block,
        data=block.data[:, start:stop],
        validity=block.validity[:, start:stop],
        pulse_times_s=block.pulse_times_s[start:stop],
    )


def test_continuous_filter_and_decimation_match_flat_time_oracle():
    """脉冲边界附近的冲激必须跨窗响应；输入丢样和首次启动区必须无效。"""
    rng = np.random.default_rng(4)
    values = rng.normal(size=(2, 5, 12)) + 1j * rng.normal(size=(2, 5, 12))
    block = sampled(values, capture={"start_s": 2 / 8, "samples": 8})
    valid = block.validity.copy()
    valid[0, 2, 1] = False
    block = replace(block, validity=valid)
    taps = (0.1, 0.2, 0.4, 0.2, 0.1)
    stage = ContinuousReceiverStage(ReceiverChain(taps=taps, decimation=3))
    expected = lfilter(taps, [1], np.where(valid, values, 0).reshape(2, -1)).reshape(2, 5, 12)
    support = np.stack([np.convolve(v.reshape(-1), np.ones(5), "full")[:60] == 5 for v in valid])
    outputs = []
    for size in (1, 2, 5):
        state = stage.prepare({})
        parts = [
            stage.process(pulse_slice(block, i, min(i + size, 5)), state, {})
            for i in range(0, 5, size)
        ]
        result = np.concatenate([p.data for p in parts], axis=1)
        np.testing.assert_allclose(result, expected[..., 3:10:3], rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(
            np.concatenate([p.validity for p in parts], axis=1),
            support.reshape(2, 5, 12)[..., 3:10:3],
        )
        np.testing.assert_array_equal(parts[0].fast_times_s, np.array([3, 6, 9]) / 8)
        assert parts[0].fs_hz == 8 / 3
        outputs.append(result)
    np.testing.assert_array_equal(outputs[0], outputs[-1])
    assert np.max(abs(expected - lfilter(taps, [1], np.where(valid, values, 0)))) > 0.01


@pytest.mark.parametrize("capture", [None, {"start_s": 0, "samples": 6}])
def test_continuous_noise_covariance_matches_dense_joint_matrix(capture):
    """按整个时间轴构造 A C Aᴴ，核对跨窗 FIR 的逐脉冲边际协方差。"""
    rng = np.random.default_rng(8)
    signal = np.ones((1, 4, 8), complex)
    noise = (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)) * np.sqrt(0.25 / 2)
    block = sampled(signal + noise, capture=capture)
    taps = (0.25, 0.5, 0.25)
    stage = ContinuousReceiverStage(ReceiverChain(taps=taps))
    state = stage.prepare({})
    matrix = convolution_matrix(taps, 32, mode="full")[:32]
    covariance = 0.25 * matrix @ matrix.T
    for pulse in range(4):
        before = pulse_slice(block, pulse, pulse + 1)
        observed = stage.process(before, state, {})
        parts, reference = stage.evaluate_state(
            SignalComponents(
                "input",
                signal[:, pulse : pulse + 1],
                noise[:, pulse : pulse + 1],
                before.data,
                0.25,
                "normalized",
            ),
            before,
            observed,
            state,
            {},
        )
        n = observed.data.shape[-1]
        indices = pulse * 8 + np.arange(n)
        np.testing.assert_allclose(
            parts.noise_covariance.matrix()[0, 0], covariance[np.ix_(indices, indices)], atol=1e-14
        )
        np.testing.assert_allclose(parts.signal + parts.noise, observed.data, atol=1e-14)
        np.testing.assert_allclose(reference.reference + reference.residual, observed.data)
        assert observed.statistics["independent_pulses"] is (capture is not None)


def test_unknown_gaps_clock_changes_and_decimation_phase_are_rejected():
    """缺失的空闲时段不是零输入，也不能被删除后拼接成连续采样。"""
    block = sampled(np.ones((1, 3, 8), complex))
    stage = ContinuousReceiverStage(ReceiverChain(taps=(0.5, 0.5)))
    with pytest.raises(ValueError, match="间隙"):
        stage.process(
            replace(block, pulse_times_s=np.array([0.0, 2.0, 4.0])), stage.prepare({}), {}
        )
    state = stage.prepare({})
    stage.process(pulse_slice(block, 0, 1), state, {})
    with pytest.raises(ValueError, match="时钟"):
        stage.process(pulse_slice(block, 2, 3), state, {})
    with pytest.raises(ValueError, match="抽取率"):
        ContinuousReceiverStage(ReceiverChain(taps=(1, 1), decimation=3)).process(
            block, stage.prepare({}), {}
        )


def geometry(mode="pd", model="retarded"):
    """运动平台与两个刚体散射点；有接收空闲区和空间相关噪声。"""
    base = (
        PulsedLFMRadar(10e9, 1e6, 4e-6, 32e-6, 12, 4e6, 64)
        if mode == "pd"
        else FMCWRadar(10e9, 1e6, 16e-6, 32e-6, 12, 4e6)
    )
    motion = RigidMotion(
        LinearTrajectory((300, 20, 5), (10, 2, 0)), angular_velocity_rad_s=(0, 0, 50)
    )
    scene = GeometricScene(
        (
            RigidScatterer(motion, (2, 0, 0)),
            RigidScatterer(motion, (-2, 0, 0), complex_scattering=0.7j),
        )
    )
    correlation = tuple(tuple(0.2 ** abs(i - j) for j in range(4)) for i in range(4))
    radar = GeometricRadar(
        base,
        ArrayGeometry.ula(4, 299792458 / 10e9 / 2),
        platform=RigidMotion(LinearTrajectory((0, 0, 0), (3, 0, 0))),
        model=model,
        noise_correlation=correlation,
    )
    frontend = FrontendPipeline().with_step("waveform", WaveformStage(sample_full_period=True))
    frontend = frontend.with_step(
        "receiver", ContinuousReceiverStage(ReceiverChain(taps=(0.25, 0.5, 0.25), decimation=2))
    )
    noise = SNRNoise(snr_db=10, reference="fixed", reference_power=1, power_unit="normalized")
    return radar, scene, frontend, noise


@pytest.mark.parametrize(
    "mode,model", [("pd", "wideband"), ("pd", "retarded"), ("fmcw", "retarded")]
)
def test_geometric_continuous_frontend_is_invariant_to_chunks(mode, model):
    """1/3/12 脉冲分块的相关噪声、绝对运动、滤波状态和 CPI 逐比特相同。"""
    radar, scene, front, noise = geometry(mode, model)
    finite = radar.acquire(
        scene,
        frontend=front,
        noise=noise,
        noise_seed=40,
        noise_stream="receiver",
        retain_frontend=True,
    )
    assert finite.rx_baseband.shape == (4, 12, 128)
    receiver = finite.frontend_checkpoints["receiver"]
    assert receiver.data.shape == (4, 12, 32)
    assert receiver.validity[:, 1:].all()
    received = finite.frontend_checkpoints["mixing"].data.reshape(4, -1)
    expected = lfilter([0.25, 0.5, 0.25], [1], received).reshape(4, 12, 128)[..., :64:2]
    np.testing.assert_allclose(receiver.data, expected, atol=1e-14, rtol=1e-14)
    outputs = []
    for size in (1, 3, 12):
        source = StreamingSimulationSource(
            radar, scene, frontend=front, block_pulses=size, noise=noise, noise_seed=40
        )
        assert source.describe()["input_samples_per_period"] == 128
        # 中间分块同时经过全链资源规划，验证三维尺寸估算与连续状态兼容。
        results = list(
            RadarRun(
                source, cpi_pulses=6, memory_budget_bytes=64 * 1024**2 if size == 3 else None
            ).iter_results()
        )
        outputs.append(results)
        np.testing.assert_array_equal(
            np.concatenate([r.input_block.data for r in results], axis=1),
            finite.range_profiles.data,
        )
    for candidate in outputs[1:]:
        for a, b in zip(outputs[0], candidate, strict=True):
            np.testing.assert_array_equal(a.rdm.data, b.rdm.data)


def test_midstream_receiver_state_survives_file_roundtrip(tmp_path):
    """中途保存混频后观测，恢复已存在的 FIR 状态，不重生噪声或依赖 Scene。"""
    radar, scene, front, noise = geometry()
    with front.session(
        radar, scene, noise=noise, noise_seed=17, noise_stream="receiver"
    ) as session:
        session.acquire(pulse_count=3)
        middle = session.acquire(pulse_start=3, pulse_count=3, retain_frontend=True)
    capture = middle.frontend_captures["mixing"]
    path = tmp_path / "mixing"
    save_frontend_record(path, capture, include_evaluation=True)
    for evaluation in (False, True):
        restored = load_frontend_record(path, read_evaluation=evaluation)
        result = FrontendPipeline().resume(restored, retain_frontend=True)
        np.testing.assert_array_equal(result.range_profiles.data, middle.range_profiles.data)
        if evaluation:
            np.testing.assert_allclose(
                result.components["range_compressed"].expected_noise_power,
                middle.components["range_compressed"].expected_noise_power,
            )
    assert capture.states["receiver"]["mode"] == "snapshot"
    assert set(capture.states["receiver"]["value"]) == {
        "identity",
        "next_time_s",
        "observed",
        "validity",
    }
    assert "signal" in capture.evaluation_states["receiver"]
    assert load_frontend_record(path).evaluation_states == {}
    # 删除评估文件后，正常续算仍能恢复实际滤波记忆。
    manifest = json.loads((path / "manifest.json").read_text())
    (path / manifest["evaluation"]["file"]).unlink()
    actual = FrontendPipeline().resume(load_frontend_record(path))
    np.testing.assert_array_equal(actual.range_profiles.data, middle.range_profiles.data)


def test_geometric_run_resume_replays_filter_state_and_global_snr(tmp_path):
    """跨 CPI 恢复并改变传输粒度；全局窗口噪声标定不随分块改变。"""
    radar, scene, front, _ = geometry()
    noise = SNRNoise(snr_db=8, reference="window")

    def source(size):
        return StreamingSimulationSource(
            radar, scene, frontend=front, block_pulses=size, noise=noise, noise_seed=29
        )

    baseline = list(RadarRun(source(12), cpi_pulses=4).iter_results())
    checkpoint = tmp_path / "state.json"
    run = RadarRun(source(1), cpi_pulses=4, checkpoint_path=checkpoint)
    iterator = run.iter_results()
    next(iterator)
    iterator.close()
    resumed = list(RadarRun(source(3), cpi_pulses=4, resume_from=checkpoint).iter_results())
    assert len(resumed) == 2
    for a, b in zip(baseline[1:], resumed, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)


def test_full_window_correlated_pulses_do_not_report_independent_doppler_snr():
    """整 PRI 保留时边界噪声共享，不能继续套独立脉冲解析 SNR 增益。"""
    radar, scene, front, noise = geometry()
    radar = replace(radar, radar=replace(radar.radar, n_fast_samples=128))
    result = radar.acquire(scene, frontend=front, noise=noise, noise_seed=4, process_doppler=True)
    assert "rdm" not in result.snr_reports
    assert "独立性" in result.metadata["unavailable_snr"]["rdm"]


def test_continuous_preflight_rejects_gaps_and_off_grid_capture():
    """传播前拒绝已知缺口、非整数时钟和捕获越界，避免大数组生成后才失败。"""
    radar, _, front, _ = geometry()
    missing_idle = FrontendPipeline().with_step("receiver", ContinuousReceiverStage())
    with pytest.raises(ValueError, match="sample_full_period"):
        missing_idle.preflight(radar)
    for change, message in (
        ({"pri_s": 32.125e-6}, "ADC 栅格"),
        ({"fast_time_start_s": 0.1e-6}, "捕获窗"),
        ({"n_fast_samples": 129}, "捕获窗"),
    ):
        with pytest.raises(ValueError, match=message):
            front.preflight(replace(radar, radar=replace(radar.radar, **change)))
    with pytest.raises(ValueError, match="抽取率"):
        front.with_step(
            "receiver", ContinuousReceiverStage(ReceiverChain((0.5, 0.5), decimation=3))
        ).preflight(radar)


@pytest.mark.parametrize("adc_bits", [None, 3])
def test_continuous_identity_and_adc_keep_actual_reference_separate(adc_bits):
    """一抽头边界及非线性限幅都对真实观测执行；残差不误称独立噪声。"""
    signal = np.full((1, 3, 8), 0.8 + 0.2j)
    noise = np.full(signal.shape, 0.5 - 0.1j)
    block = sampled(signal + noise)
    stage = ContinuousReceiverStage(ReceiverChain(adc_bits=adc_bits))
    state = stage.prepare({})
    actual = stage.process(block, state, {})
    part, reference = stage.evaluate_state(
        SignalComponents("input", signal, noise, block.data, 0.26, "normalized"),
        block,
        actual,
        state,
        {},
    )
    if adc_bits is None:
        np.testing.assert_array_equal(actual.data, block.data)
        np.testing.assert_array_equal(part.signal + part.noise, actual.data)
    else:
        assert part is None
        np.testing.assert_array_equal(actual.data, np.full(block.data.shape, 0.75 + 0j))
        np.testing.assert_array_equal(reference.reference, np.full(block.data.shape, 0.75 + 0.25j))
        assert actual.statistics["receiver_saturation_fraction"] == 1
    np.testing.assert_array_equal(reference.reference + reference.residual, actual.data)
    correlated = replace(
        block, statistics={"independent_fast_time": False, "independent_pulses": True}
    )
    result = stage.process(correlated, stage.prepare({}), {})
    assert result.statistics["independent_fast_time"] is False


def test_continuous_fmcw_uses_fixed_fft_gate_and_rejects_missing_samples():
    """同一固定 FFT 门跨块保持长度；门内丢样不会被自动裁掉以改变坐标。"""
    from radarforge import RangeFFTStage

    radar, scene, front, noise = geometry("fmcw")
    result = radar.acquire(scene, frontend=front, noise=noise, noise_seed=4, retain_frontend=True)
    capture = result.frontend_captures["receiver"]
    first = capture.block.calibration["receiver_startup_samples"]
    assert first == 1
    assert result.range_profiles.calibration["range_input_samples"] == 31
    damaged = capture.block.validity.copy()
    damaged[0, -1, -2] = False
    with pytest.raises(ValueError, match="固定 Range FFT"):
        RangeFFTStage().process(
            replace(capture.block, validity=damaged), None, {"transmission": capture.transmission}
        )


def test_continuous_configuration_uses_the_common_run_entry():
    """配置入口实际执行全 PRI 与连续滤波；工作台和 CLI 不另建处理算法。"""
    import copy

    from radarforge.config import DEFAULT_CONFIG, build_run

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 8
    config["run"]["cpi_pulses"] = 4
    config["source"].update(streaming=True, block_pulses=3)
    config["frontend"] = {
        "waveform": {"kind": "waveform", "sample_full_period": True},
        "receiver": {"kind": "continuous_receiver", "taps": [0.25, 0.5, 0.25]},
    }
    results = list(build_run(config).iter_results())
    assert len(results) == 2
    assert results[0].input_block.calibration["receiver_time_model"] == "continuous"
