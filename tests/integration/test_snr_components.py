"""分量保留、SNR 参考与处理后解析噪声的跨模块验收。"""

import numpy as np
import pytest

from radarforge import (
    FMCWRadar,
    PointTarget,
    PulsedLFMRadar,
    RadarEquation,
    Scene,
    SNRNoise,
    ThermalNoise,
)
from radarforge.processing import fmcw_range_doppler, matched_filter, pd_range_doppler


@pytest.fixture(params=["pd", "fmcw"])
def radar(request):
    """使用相同采样率的两种接收链，覆盖有窗和全卷积路径。"""
    if request.param == "pd":
        return PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 64, 16e6, 320)
    return FMCWRadar(10e9, 8e6, 20e-6, 25e-6, 64, 16e6)


def test_components_aliases_and_retention(radar):
    """旧字段指向接收分量，关闭保留不改变随机序列、输出或统计。"""
    scene = Scene([PointTarget(300, rcs_m2=1)])
    options = dict(link_budget=RadarEquation(1), noise=ThermalNoise(), noise_seed=12)
    result = radar.simulate(scene, **options)
    compact = radar.simulate(scene, retain_components=False, **options)
    assert result.received is result.rx_baseband
    assert result.signal is result.components["rx_baseband"].signal
    assert result.noise is result.components["rx_baseband"].noise
    np.testing.assert_array_equal(result.signal + result.noise, result.received)
    assert result.input_fast_times_s.size == result.rx_baseband.shape[1]
    for name, stage in result.components.items():
        # 独立处理观测值与分别处理分量存在 FFT 舍入差，按阶段幅度设绝对误差界。
        np.testing.assert_allclose(
            stage.signal + stage.noise,
            stage.received,
            rtol=1e-12,
            atol=1e-12 * np.max(np.abs(stage.received)),
        )
        expected_alias = result.rdm.data if name == "rdm" else getattr(result, name)
        assert stage.received is expected_alias
        assert result.snr_reports[name] == compact.snr_reports[name]
        assert stage.snr_report().sample_count == stage.signal.size
    assert compact.signal is compact.noise is None
    assert compact.components == {}
    np.testing.assert_array_equal(compact.rdm.data, result.rdm.data)


def test_window_and_mask_snr(radar):
    """期望 SNR 精确标定；单次噪声测量允许有限样本误差，不逐次归一化。"""
    scene = Scene([PointTarget(300)])
    result = radar.simulate(scene, noise=SNRNoise(snr_db=-8, reference="window"), noise_seed=31)
    report = result.snr_reports["rx_baseband"]
    assert report.expected_snr_db == pytest.approx(-8)
    assert report.measured_snr_db == pytest.approx(-8, abs=0.12)
    assert report.measured_noise_power != report.expected_noise_power
    mask = abs(result.signal) > 0
    calibrated = radar.simulate(
        scene, noise=SNRNoise(snr_db=3, reference="mask", reference_mask=mask), noise_seed=31
    )
    selected = calibrated.components["rx_baseband"].snr_report(mask, scope="回波有效样本")
    assert selected.expected_snr_db == pytest.approx(3)
    assert selected.sample_count == mask.sum()
    assert calibrated.snr_reports["rx_baseband"].expected_snr_db < 3
    assert calibrated.metadata["noise_power_unit"] == "normalized"
    assert calibrated.metadata["noise_power_w"] is None
    with pytest.raises(ValueError, match="scope"):
        calibrated.components["rx_baseband"].snr_report(mask)
    with pytest.raises(ValueError, match="同形"):
        calibrated.components["rx_baseband"].snr_report(np.array([True]), scope="错误尺寸")


def test_target_budget_and_fixed_reference(radar):
    """固定参考功率保留距离的 R⁻⁴ 效应；窗口重标定模式则保持所设 SNR。"""
    budget = RadarEquation(1)
    scene = Scene([PointTarget(300, rcs_m2=1)])
    result = radar.simulate(
        scene,
        link_budget=budget,
        noise=SNRNoise(snr_db=-5, reference="target_t0", target_index=0),
        noise_seed=4,
    )
    assert result.metadata["target_link_budgets_at_t0"][0]["input_snr_db_at_t0"] == pytest.approx(
        -5
    )
    assert result.metadata["reference_target_index"] == 0
    fixed = SNRNoise(
        snr_db=-5,
        reference="fixed",
        reference_power=budget.received_power_w(300, 1, 10e9),
        power_unit="W",
    )
    near = radar.simulate(scene, link_budget=budget, noise=fixed, noise_seed=4)
    far = radar.simulate(
        Scene([PointTarget(600, rcs_m2=1)]), link_budget=budget, noise=fixed, noise_seed=4
    )
    np.testing.assert_array_equal(near.noise, far.noise)
    assert far.metadata["target_link_budgets_at_t0"][0]["input_snr_db_at_t0"] == pytest.approx(
        -5 - 40 * np.log10(2)
    )
    # 固定参考允许空场景，可用于纯噪声检测实验。
    empty = radar.simulate(Scene(), link_budget=budget, noise=fixed, noise_seed=4)
    assert empty.snr_reports["rx_baseband"].expected_snr_db == -np.inf
    with pytest.raises(ValueError, match="单位"):
        radar.simulate(scene, noise=fixed)


def test_snr_rejects_undefined_reference(radar):
    """没有信号的窗口不能自动推导有限 SNR；互斥配置和参考错误应显式报错。"""
    with pytest.raises(ValueError, match="参考信号功率"):
        radar.simulate(Scene(), noise=SNRNoise(snr_db=0, reference="window"))
    with pytest.raises(ValueError, match="同形"):
        radar.simulate(
            Scene([PointTarget(300)]),
            noise=SNRNoise(snr_db=0, reference="mask", reference_mask=np.array([True])),
        )
    with pytest.raises(ValueError, match="link_budget"):
        radar.simulate(
            Scene([PointTarget(300)]),
            noise=SNRNoise(snr_db=0, reference="target_t0", target_index=0),
        )
    with pytest.raises(ValueError, match="target_index"):
        radar.simulate(
            Scene(),
            link_budget=RadarEquation(1),
            noise=SNRNoise(snr_db=0, reference="target_t0", target_index=1),
        )
    with pytest.raises(TypeError, match="互斥"):
        radar.simulate(Scene(), noise=[ThermalNoise(), SNRNoise(snr_db=0, reference="window")])


def test_single_cell_and_zero_noise_reports(radar):
    result = radar.simulate(Scene([PointTarget(300)]))
    stage = result.components["rdm"]
    mask = np.zeros(stage.signal.shape, dtype=bool)
    mask.flat[np.argmax(abs(stage.signal))] = True
    report = stage.snr_report(mask, scope="由无噪声真值预选的目标单元")
    assert report.expected_snr_db == np.inf
    assert report.measured_snr_db is None
    empty = radar.simulate(Scene())
    assert empty.snr_reports["rdm"].expected_snr_db is None


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_noise_variance_against_independent_impulse_energy(mode):
    """用独立输入基向量逐个经过 DSP，能量和验证所有输出单元的解析方差。

    同时覆盖 PD 全卷积边缘和双轴窗。此验收不依赖随机统计容差。
    """
    if mode == "pd":
        radar = PulsedLFMRadar(10e9, 2e5, 4e-6, 20e-6, 4, 1e6, 8)
        options = dict(range_window="hamming", slow_window="hann")
    else:
        radar = FMCWRadar(10e9, 2e5, 8e-6, 20e-6, 4, 1e6)
        options = dict(fast_window="hamming", slow_window="hann")
    result = radar.simulate(
        Scene(),
        noise=SNRNoise(snr_db=0, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=2,
        **options,
    )
    shape = result.rx_baseband.shape
    accumulated = np.zeros_like(result.rdm.data.real)
    for k in range(np.prod(shape)):
        impulse = np.zeros(shape, dtype=complex)
        impulse.flat[k] = 1
        if mode == "pd":
            # 单位模 LFM 模板显式计算，与雷达组装代码独立。
            t = np.arange(4) / 1e6
            template = np.exp(1j * (2 * np.pi * -1e5 * t + np.pi * (2e5 / 4e-6) * t**2))
            compressed, _ = matched_filter(impulse, template, 1e6, window="hamming")
            output = pd_range_doppler(
                compressed, 20e-6, 10e9, result.rdm.range_axis_m, slow_window="hann"
            )
        else:
            # 单位模 LO 旋转/共轭不改变独立圆对称白噪声的方差。
            output = fmcw_range_doppler(
                impulse, 1e6, 20e-6, 2e5 / 8e-6, 10e9, fast_window="hamming", slow_window="hann"
            )
        accumulated += abs(output.data) ** 2
    expected = np.broadcast_to(result.components["rdm"].expected_noise_power, accumulated.shape)
    np.testing.assert_allclose(accumulated, expected, rtol=2e-14, atol=1e-14)
    if mode == "pd":
        variance = result.components["range_compressed"].expected_noise_power
        assert variance[0] < variance[4]


def test_known_target_processing_gain():
    """完整、无失配矩形脉冲的目标单元增益是 N_fast_pulse*N_pulses。"""
    fs, duration, pulses = 16e6, 8e-6, 32
    radar = PulsedLFMRadar(10e9, 8e6, duration, 32e-6, pulses, fs, 320)
    result = radar.simulate(
        Scene([PointTarget(64 / fs * 299792458 / 2)]),
        noise=SNRNoise(snr_db=-8, reference="fixed", reference_power=1, power_unit="normalized"),
        slow_window=None,
        noise_seed=17,
    )
    for stage_name, gain in [("range_compressed", fs * duration), ("rdm", fs * duration * pulses)]:
        stage = result.components[stage_name]
        mask = np.zeros(stage.signal.shape, dtype=bool)
        range_index = int(np.argmin(abs(result.rdm.range_axis_m - 64 / fs * 299792458 / 2)))
        if stage_name == "rdm":
            mask[np.argmin(abs(result.rdm.velocity_axis_mps)), range_index] = True
        else:
            mask[:, range_index] = True
        report = stage.snr_report(mask, scope="已知静止目标距离/速度单元")
        assert report.expected_snr_db == pytest.approx(-8 + 10 * np.log10(gain), abs=0.08)
