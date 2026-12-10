"""前端替换的物理增益、观测隔离、状态和来源复用验收。"""

import copy
import importlib
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import lfilter

from radarforge import (
    FMCWRadar,
    FrontendPipeline,
    MatchedFilterStage,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    RangeFFTStage,
    ReceiverChain,
    ReceiverStage,
    RecordedSource,
    Scene,
    SNRNoise,
    StreamingSimulationSource,
    WaveformStage,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, build_run, validate_config
from radarforge.stages import StatelessStage


@pytest.fixture
def radar():
    """整数延迟四样本和四样本脉宽，便于独立手算卷积与增益。"""
    return PulsedLFMRadar(10e9, 1e6, 1e-6, 8e-6, 16, 4e6, 32)


@pytest.fixture
def scene():
    """回波整点落在第 4 个快时间样本，避免插值混入归一化测试。"""
    return Scene([PointTarget(299792458 / 2e6)])


def test_discrete_waveform_unit_response_and_theoretical_noise_gain(radar, scene):
    """四符号相位码的峰值为 E=4；除 E 后噪声功率缩为 1/E²，SNR 不变。"""
    code = np.array([1, 1j, -1, -1j])
    front = FrontendPipeline().with_step("waveform", WaveformStage(tuple(code), 4e6, "zero_order"))
    noise = SNRNoise(snr_db=10, reference="fixed", reference_power=1, power_unit="normalized")
    raw = radar.simulate(scene, frontend=front, noise=noise, noise_seed=6, retain_frontend=True)
    normalized = radar.simulate(
        scene,
        noise=noise,
        noise_seed=6,
        frontend=front.with_step("range", MatchedFilterStage(normalization="unit_response")),
    )
    np.testing.assert_array_equal(raw.rx_baseband, normalized.rx_baseband)
    np.testing.assert_allclose(normalized.range_compressed, raw.range_compressed / 4)
    np.testing.assert_allclose(
        normalized.components["range_compressed"].expected_noise_power,
        raw.components["range_compressed"].expected_noise_power / 16,
    )
    assert raw.snr_reports["rdm"].expected_snr_db == pytest.approx(
        normalized.snr_reports["rdm"].expected_snr_db
    )
    sample = raw.components["rx_baseband"].signal[0]
    expected = np.convolve(sample, code[::-1].conj())
    np.testing.assert_allclose(raw.components["range_compressed"].signal[0], expected, atol=1e-14)
    peak = np.argmax(abs(expected))
    assert raw.range_profiles.range_axis_m[peak] == pytest.approx(scene.targets[0].range_m)
    assert abs(normalized.components["range_compressed"].signal[0, peak]) == pytest.approx(1)
    assert normalized.components["range_compressed"].expected_noise_power[peak] == pytest.approx(
        0.1 / 4
    )
    assert not raw.frontend_checkpoints["receiver"].data.flags.writeable
    with pytest.raises(TypeError):
        raw.frontend_checkpoints["extra"] = raw.range_profiles


def test_receiver_decimation_delay_mask_and_colored_noise(radar, scene):
    """独立 FIR 计算验证实际观测；抽取改采样率，群延迟进入距离零点。"""
    chain = ReceiverChain(taps=(0.25, 0.5, 0.25), decimation=2)
    result = radar.acquire(
        scene,
        frontend=FrontendPipeline().with_step("receiver", ReceiverStage(chain)),
        retain_frontend=True,
        noise=SNRNoise(snr_db=0, reference="window"),
        noise_seed=9,
    )
    receiver = result.frontend_checkpoints["receiver"]
    np.testing.assert_allclose(
        receiver.data[0], lfilter(chain.taps, [1], result.rx_baseband)[..., ::2]
    )
    assert receiver.data.shape == (1, 16, 16)
    assert receiver.fs_hz == 2e6
    assert not receiver.validity[..., 0].any() and receiver.validity[..., 1:].all()
    assert result.range_profiles.calibration["range_zero_delay_s"] == pytest.approx(1 / 4e6)
    assert np.diff(result.range_profiles.range_axis_m)[0] == pytest.approx(299792458 / 4e6)
    assert "range_compressed" in result.snr_reports
    covariance = result.components["range_compressed"].noise_covariance
    assert covariance.bandwidth > 0  # 抽取后的相关项已经参与脉压方差计算。
    np.testing.assert_allclose(
        result.components["range_compressed"].expected_noise_power, covariance.variance()
    )
    np.testing.assert_allclose(
        result.evaluation["receiver"].reference + result.evaluation["receiver"].residual,
        receiver.data,
    )


def test_adc_uses_actual_observation_and_reports_residual(radar, scene):
    """量化后的真实输出只算一次；参考和残差单独保存，不伪造独立噪声。"""
    chain = ReceiverChain(adc_bits=3, full_scale=0.5)
    result = radar.simulate(
        scene,
        frontend=FrontendPipeline().with_step("receiver", ReceiverStage(chain)),
        noise=SNRNoise(snr_db=3, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=8,
        retain_frontend=True,
    )
    observed = result.frontend_checkpoints["receiver"].data
    np.testing.assert_array_equal(observed[0], chain.observe(result.rx_baseband, 4e6).received)
    evaluation = result.evaluation["receiver"]
    np.testing.assert_allclose(evaluation.reference + evaluation.residual, observed)
    assert not evaluation.linear and evaluation.input_saturation_fraction > 0
    assert set(result.snr_reports) == {"rx_baseband"}
    assert "rdm" in result.metadata["unavailable_snr"]


def test_unknown_group_delay_and_incompatible_mode_fail(radar, scene):
    """不把未知群延迟默认为零；模式契约在传播前检查。"""
    front = FrontendPipeline().with_step("receiver", ReceiverStage(ReceiverChain(taps=(1, 0.3))))
    with pytest.raises(ValueError, match="群延迟"):
        radar.acquire(scene, frontend=front)
    invoked = []

    def forbidden(value, context):
        invoked.append(True)
        raise AssertionError("不应运行传播")

    wrong = (
        FrontendPipeline().with_step("propagation", forbidden).with_step("range", RangeFFTStage())
    )
    with pytest.raises(ValueError, match="pd 模式"):
        radar.acquire(scene, frontend=wrong)
    assert not invoked


def test_external_range_plugin_and_replay_share_backend(tmp_path, monkeypatch, radar, scene):
    """项目外函数不能读取 Scene/纯分量，保存后同一后端逐样本一致。"""
    module_name = "user_frontend_for_test"
    (tmp_path / f"{module_name}.py").write_text("""from radarforge import MatchedFilterStage
def custom_range(block, context):
    assert not {"scene", "radar", "components", "noise", "link_budget"} & set(context)
    assert not block.data.flags.writeable
    return MatchedFilterStage(normalization="unit_response").process(block, None, context)
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(module_name)
    try:
        result = radar.acquire(
            scene, frontend=FrontendPipeline().with_step("range", module.custom_range)
        )
        assert "range_compressed" not in result.snr_reports  # 自定义函数没有评估钩子。
        processor = RadarProcessor.from_config({"training_cells": [1, 1], "guard_cells": [0, 0]})
        expected = processor.process(result.range_profiles)
        path = tmp_path / "capture"
        save_recording(path, [result.range_profiles])
        source = RecordedSource(path)
        source.open()
        try:
            replay = processor.process(source.read())
        finally:
            source.close()
        np.testing.assert_array_equal(expected.rdm.data, replay.rdm.data)
        assert expected.detections == replay.detections
    finally:
        import sys

        sys.modules.pop(module_name, None)


class PulseMemory(StatelessStage):
    """测试用逐脉冲一阶记忆；状态由 prepare 创建，配置对象不保存数据。"""

    def __init__(self):
        self.closed_states = []

    def describe(self):
        return {
            **super().describe(),
            "stateful": True,
            "partition_invariant": True,
            "replay_safe": True,
            "contract": {"input": "processing_iq", "output": "receiver_samples"},
        }

    def prepare(self, context):
        assert "scene" not in context
        return {"last": None, "count": 0}

    def process(self, block, state, context):
        values = block.data.copy()
        for pulse in range(values.shape[1]):
            previous = 0 if state["last"] is None else state["last"]
            values[:, pulse] += 0.25 * previous
            state["last"] = block.data[:, pulse].copy()
            state["count"] += 1
        return block.with_data(
            values,
            operation="pulse_memory",
            stage="receiver_samples",
            statistics={"independent_fast_time": False},
        )

    def finish(self, state, context):
        self.closed_states.append(state["count"])


@pytest.mark.parametrize("reference", ["fixed", "window"])
def test_frontend_state_survives_chunks_and_separate_reference_pass(radar, scene, reference):
    """1/5/16 脉冲传输得到相同 CPI；全局 SNR 的参考遍历使用另一份状态。"""
    plugin = PulseMemory()
    frontend = FrontendPipeline().with_step("receiver", plugin)
    extra = {} if reference == "window" else dict(reference_power=1, power_unit="normalized")
    noise = SNRNoise(snr_db=5, reference=reference, **extra)
    outputs = []
    for size in (1, 5, 16):
        source = StreamingSimulationSource(
            radar, scene, frontend=frontend, block_pulses=size, noise=noise, noise_seed=29
        )
        outputs.append(list(RadarRun(source, cpi_pulses=8).iter_results()))
    for output in outputs[1:]:
        for a, b in zip(outputs[0], output, strict=True):
            np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
    assert plugin.closed_states == [16] * (6 if reference == "window" else 3)


def test_frontend_failure_releases_state_and_checks_wrong_stage(radar, scene):
    """错误返回值不能流入下游，已创建状态仍被结束。"""
    plugin = PulseMemory()

    def broken(block, context):
        return block  # receiver_samples 不能冒充距离像。

    front = FrontendPipeline().with_step("receiver", plugin).with_step("range", broken)
    with pytest.raises(TypeError, match="RangeProfileBlock"):
        radar.acquire(scene, frontend=front)
    assert plugin.closed_states == [16]


def test_configuration_frontend_and_recorded_mode(tmp_path):
    """配置校验包含前端契约；回放只读取已有距离像，不导入原前端插件。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["frontend"] = {"range": {"kind": "matched_filter", "normalization": "unit_response"}}
    report = validate_config(config)
    assert (
        report["frontend_preflight"]["steps"]["range"]["parameters"]["normalization"]
        == "unit_response"
    )
    run = build_run(config)
    run.source.open()
    try:
        block = run.source.read()
    finally:
        run.source.close()
    capture = tmp_path / "capture"
    save_recording(capture, [block])
    config["source"] = {"kind": "recorded", "path": str(capture)}
    config["frontend"] = {"range": "not_installed_plugin:fn"}
    assert validate_config(config)["frontend_preflight"] is None
    config["source"] = {"kind": "simulation"}
    config["frontend"] = {"range": {"kind": "range_fft"}}
    with pytest.raises(ValueError, match="pd 模式"):
        validate_config(config)


def test_frontend_protocol_rejects_sampling_and_duplicate_range_stage(radar, scene):
    """shape 相同也不能掩盖错误 fs、阶段或时间参考。"""
    block = radar.acquire(scene, retain_frontend=True).frontend_checkpoints["receiver"]
    with pytest.raises(ValueError, match="采样间隔"):
        replace(block, fs_hz=block.fs_hz / 2)
    with pytest.raises(ValueError, match="阶段"):
        replace(block, stage="complex_range_profile")
    with pytest.raises(ValueError, match="时间原点"):
        replace(block, time_reference={"clock": "relative"})


def test_fmcw_range_normalization_and_true_phase():
    """FFT 除窗和改变功率尺度而不改变 SNR；混频仍为 tx*conj(rx)。"""
    radar = FMCWRadar(10e9, 8e6, 20e-6, 25e-6, 16, 8e6)
    scene = Scene([PointTarget(300, radial_velocity_mps=3)])
    noise = SNRNoise(snr_db=5, reference="window")
    base = radar.simulate(scene, noise=noise, noise_seed=77)
    front = FrontendPipeline().with_step("range", RangeFFTStage(normalization="unit_response"))
    result = radar.simulate(scene, frontend=front, noise=noise, noise_seed=77)
    gain = result.range_profiles.calibration["range_normalization_divisor"]
    assert gain == pytest.approx(np.hanning(160).sum())
    np.testing.assert_array_equal(base.rx_baseband, result.rx_baseband)
    np.testing.assert_array_equal(base.dechirped_if, result.dechirped_if)
    np.testing.assert_allclose(base.range_fft / gain, result.range_fft)
    np.testing.assert_allclose(
        base.components["range_fft"].expected_noise_power / gain**2,
        result.components["range_fft"].expected_noise_power,
    )
    assert result.snr_reports["rdm"].expected_snr_db == pytest.approx(
        base.snr_reports["rdm"].expected_snr_db
    )
    assert result.range_profiles.phase_convention == "conjugated"


def test_stateful_frontend_resume_replays_prefix_and_rejects_unsafe(radar, scene, tmp_path):
    """恢复时重新运行确定性前端前缀，重建与传输粒度无关的接收状态。"""
    plugin = PulseMemory()
    front = FrontendPipeline().with_step("receiver", plugin)

    def source(size):
        return StreamingSimulationSource(
            radar, scene, frontend=front, block_pulses=size, noise_seed=13
        )

    expected = list(RadarRun(source(5), cpi_pulses=8).iter_results())
    path = tmp_path / "state.json"
    run = RadarRun(source(3), cpi_pulses=8, checkpoint_path=path)
    it = run.iter_results()
    next(it)
    it.close()
    resumed = list(RadarRun(source(1), cpi_pulses=8, resume_from=path).iter_results())
    assert len(resumed) == 1
    np.testing.assert_array_equal(expected[1].rdm.data, resumed[0].rdm.data)

    class Unsafe(PulseMemory):
        def describe(self):
            return {**super().describe(), "replay_safe": False}

    unsafe = StreamingSimulationSource(radar, scene, frontend=front.with_step("receiver", Unsafe()))
    with pytest.raises(ValueError, match="replay_safe"):
        RadarRun(unsafe, cpi_pulses=8, checkpoint_path=tmp_path / "unsafe.json").run()


def test_replaced_transmission_parameters_drive_physical_budget(radar):
    """实际发射计划改变载频时，传播和预算元数据使用同一个载频。"""
    from radarforge import RadarEquation, ThermalNoise

    def waveform(configuration, context):
        plan = WaveformStage().process(configuration, None, context)
        return replace(plan, fc_hz=5e9)

    budget = RadarEquation(1)
    result = radar.acquire(
        Scene([PointTarget(300, rcs_m2=1)]),
        link_budget=budget,
        noise=ThermalNoise(),
        noise_seed=1,
        frontend=FrontendPipeline().with_step("waveform", waveform),
    )
    assert result.range_profiles.acquisition["fc_hz"] == 5e9
    assert result.metadata["target_link_budgets_at_t0"][0][
        "received_power_w_at_t0"
    ] == pytest.approx(budget.received_power_w(300, 1, 5e9), rel=1e-12, abs=0)
