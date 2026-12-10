"""相关噪声走完整前端：联合统计、连续边界、文件续算及来源隔离。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    ContinuousReceiverStage,
    CorrelatedNoiseStage,
    FMCWRadar,
    FrontendPipeline,
    PulsedLFMRadar,
    RadarRun,
    ReceiverChain,
    Scene,
    SNRNoise,
    StreamingSimulationSource,
    UniformLinearArray,
    WaveformStage,
    load_frontend_record,
    save_frontend_record,
)
from radarforge.config import build_frontend


def configuration(mode="pd", *, statistics=True, pulses=8):
    """小尺寸完整 PRI，接收滤波支持跨脉冲，明确的复数空间相关与慢时间 FIR。"""
    array = UniformLinearArray(2, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 0.4e6, 2e-6, 8e-6, pulses, 2e6, 16, rx_array=array)
        if mode == "pd"
        else FMCWRadar(10e9, 0.4e6, 6e-6, 8e-6, pulses, 2e6, rx_array=array)
    )
    noise = SNRNoise(snr_db=0, reference="fixed", reference_power=1, power_unit="normalized")
    stage = CorrelatedNoiseStage(
        slow_taps=(0.5, 1, 0.4j),
        channel_correlation=((1, 0.6j), (-0.6j, 1)),
        joint_statistics=statistics,
    )
    frontend = (
        FrontendPipeline()
        .with_step("waveform", WaveformStage(sample_full_period=True))
        .with_step("noise", stage)
        .with_step("receiver", ContinuousReceiverStage(ReceiverChain(taps=(0.25, 0.5, 0.25))))
    )
    return radar, noise, frontend


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_full_frontend_joint_rdm_covariance_matches_independent_trials(mode):
    """完整生成/混频/连续 FIR/距离处理/Doppler 的协方差通过独立种子重复验证。"""
    radar, noise, frontend = configuration(mode)
    reference = radar.simulate(Scene([]), frontend=frontend, noise=noise, noise_seed=51)
    part = reference.components["rdm"]
    model = part.joint_covariance
    indices = np.array([[0, 2, 2], [1, 2, 2], [0, 3, 2], [1, 5, 3]])
    predicted = model.covariance_at(indices)
    assert "rdm" in reference.snr_reports
    np.testing.assert_allclose(
        part.expected_noise_power[tuple(indices.T)], predicted.diagonal().real
    )
    no_statistics = frontend.with_step(
        "noise", replace(frontend.steps["noise"], joint_statistics=False)
    )
    actual = radar.simulate(Scene([]), frontend=no_statistics, noise=noise, noise_seed=51)
    np.testing.assert_array_equal(reference.rdm.data, actual.rdm.data)
    assert "rdm" not in actual.snr_reports
    observed = []
    for trial in range(1024):
        result = radar.simulate(
            Scene([]),
            frontend=no_statistics,
            noise=noise,
            noise_seed=10000 + trial,
            retain_components=False,
        )
        observed.append(result.rdm.data[tuple(indices.T)])
    values = np.asarray(observed).T
    measured = values @ values.conj().T / len(observed)
    scale = np.sqrt(np.outer(predicted.diagonal().real, predicted.diagonal().real))
    assert np.max(abs(measured - predicted) / scale) < 0.12
    # 空间相位方向与相关幅度必须保留，不能用单通道方差替代矩阵。
    assert abs(predicted[0, 1]) > 0.4 * scale[0, 1]


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_signed_innovations_and_continuous_covariance_are_chunk_invariant(mode):
    """1/3/8 脉冲块共享绝对创新；跨块接收模型的方差与有限采集一致。"""
    radar, noise, frontend = configuration(mode)
    finite = radar.acquire(Scene([]), frontend=frontend, noise=noise, noise_seed=81)
    label = "range_compressed" if mode == "pd" else "range_fft"
    expected = finite.components[label]
    for size in (1, 3, 8):
        with frontend.session(radar, Scene([]), noise=noise, noise_seed=81) as session:
            observations, variances = [], []
            for start in range(0, 8, size):
                result = session.acquire(pulse_start=start, pulse_count=min(size, 8 - start))
                observations.append(result.range_profiles.data)
                variances.append(result.components[label].expected_noise_power)
            tail = session.states["receiver"]["joint_tail"]
            assert tail.parent is None and tail.other is None
            assert tail.values.shape[-1] <= 2 * 16 + 2
        np.testing.assert_array_equal(
            np.concatenate(observations, axis=1), finite.range_profiles.data
        )
        np.testing.assert_allclose(
            np.concatenate(variances, axis=1), expected.expected_noise_power, rtol=2e-14, atol=2e-14
        )


def test_joint_evaluation_file_is_optional_and_resumes_midstream(tmp_path):
    """状态中的共享创新模型独立保存；删除整个评估附件不改变真实接收结果。"""
    radar, noise, frontend = configuration()
    with frontend.session(radar, Scene([]), noise=noise, noise_seed=27) as session:
        session.acquire(pulse_count=3)
        mid = session.acquire(pulse_start=3, pulse_count=3, retain_frontend=True)
    path = save_frontend_record(
        tmp_path / "middle", mid.frontend_captures["mixing"], include_evaluation=True
    )
    loaded = load_frontend_record(path, read_evaluation=True)
    continued = FrontendPipeline().resume(loaded)
    np.testing.assert_array_equal(continued.range_profiles.data, mid.range_profiles.data)
    np.testing.assert_allclose(
        continued.components["range_compressed"].expected_noise_power,
        mid.components["range_compressed"].expected_noise_power,
        atol=1e-14,
    )
    (path / "evaluation.json").unlink()
    without = FrontendPipeline().resume(load_frontend_record(path))
    np.testing.assert_array_equal(without.range_profiles.data, mid.range_profiles.data)
    assert without.components == {}


def test_configuration_and_resource_budget_accept_declared_correlated_frontend():
    """配置复系数被明确解析；资源计划包括创新历史与联合查询工作区。"""
    configured = build_frontend(
        {
            "noise": {
                "kind": "correlated_noise",
                "slow_taps": [0.5, 1, [0, 0.4]],
                "channel_correlation": [[1, [0, 0.6]], [[0, -0.6], 1]],
                "joint_statistics": True,
            }
        }
    )
    radar, noise, frontend = configuration()
    assert configured.steps["noise"] == frontend.steps["noise"]
    source = StreamingSimulationSource(
        radar, Scene([]), frontend=frontend, noise=noise, noise_seed=5, block_pulses=3
    )
    run = RadarRun(source, cpi_pulses=4, memory_budget_bytes=128 * 1024**2)
    assert run.resource_preflight()["terms_bytes"]["source_state"] > 64 * 1024**2
    assert run.run().cpi_count == 2


def test_nonpositive_spatial_correlation_is_rejected():
    """单位对角仍可能非半正定；非法模型不能通过事后裁剪掩盖。"""
    with pytest.raises(ValueError, match="半正定"):
        CorrelatedNoiseStage(channel_correlation=((1, 1.2), (1.2, 1)))


def test_unseeded_session_resolves_one_seed_for_all_chunks():
    """未提供种子时整次采集共享一个种子，随后可用记录中的种子精确重放。"""
    radar, noise, frontend = configuration()
    with frontend.session(radar, Scene([]), noise=noise) as session:
        stage = session.steps["noise"]
        state = session.states["noise"]
        saved = stage.snapshot(state)
        assert stage.restore(saved) == state
        first = session.acquire(pulse_count=3)
        last = session.acquire(pulse_start=3, pulse_count=5)
    assert first.metadata["resolved_noise_seed"] == last.metadata["resolved_noise_seed"]
    whole = radar.acquire(Scene([]), frontend=frontend, noise=noise, noise_seed=saved["seed"])
    np.testing.assert_array_equal(
        np.concatenate([first.range_profiles.data, last.range_profiles.data], axis=1),
        whole.range_profiles.data,
    )
    with pytest.raises(ValueError, match="seed"):
        stage.restore({"seed": True})
