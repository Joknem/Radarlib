"""多接收通道 PD/FMCW 的空间相位、DSP、功率与噪声端到端验收。"""

from dataclasses import replace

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
    UniformLinearArray,
    bartlett_spectrum,
)

C = 299_792_458.0
FC = 10e9


@pytest.fixture(params=["pd", "fmcw"])
def radar(request):
    """同一 8 阵元接收几何覆盖两种混频相位方向。"""
    array = UniformLinearArray(8, C / FC / 2)
    if request.param == "pd":
        return PulsedLFMRadar(FC, 2e6, 8e-6, 32e-6, 32, 8e6, 160, rx_array=array)
    return FMCWRadar(FC, 8e6, 20e-6, 25e-6, 32, 8e6, rx_array=array)


@pytest.mark.parametrize("azimuth", [-30, 0, 25])
def test_each_stage_phase_and_angle_sign(radar, azimuth):
    """每通道 DSP 等于单通道响应乘空间相位；FMCW IF/RDM 符号反转。"""
    scene = Scene([PointTarget(300, azimuth_deg=azimuth)])
    result = radar.simulate(scene)
    single = replace(radar, rx_array=None).simulate(scene)
    expected_phase = np.pi * np.arange(8) * np.sin(np.deg2rad(azimuth))
    scan = np.linspace(-60, 60, 1201)
    for name, part in result.components.items():
        convention = result.metadata["spatial_phase_conventions"][name]
        sign = -1 if convention == "conjugated" else 1
        steering = np.exp(sign * 1j * expected_phase)
        np.testing.assert_allclose(
            part.signal,
            steering[:, None, None] * single.components[name].signal,
            atol=1e-10,
            rtol=1e-12,
        )
        assert part.signal.dtype == np.complex128
        # 理论单目标下全阶段数据共享同一空间矢量，显式展平仅用于这个验收。
        spectrum = bartlett_spectrum(
            part.signal.reshape(8, -1), radar.rx_array, FC, scan, phase_convention=convention
        )
        assert scan[np.argmax(spectrum.power)] == pytest.approx(azimuth)
    assert result.rx_baseband.shape == (8, *single.rx_baseband.shape)
    assert result.input_fast_times_s.size == result.rx_baseband.shape[-1]


def test_broadside_and_single_element_compatibility(radar):
    """正前方各通道复数值一致；显式单阵元保留通道轴。"""
    scene = Scene([PointTarget(300)])
    legacy = replace(radar, rx_array=None).simulate(scene)
    one = replace(radar, rx_array=UniformLinearArray(1, 0.01)).simulate(scene)
    result = radar.simulate(scene)
    for name, part in result.components.items():
        np.testing.assert_array_equal(
            one.components[name].signal[0], legacy.components[name].signal
        )
        for channel in part.signal:
            np.testing.assert_array_equal(channel, legacy.components[name].signal)


def test_multiple_targets_sum_before_noise(radar):
    """逐目标空间响应先相干叠加，不能对场景总回波施加一个平均角度。"""
    targets = [
        PointTarget(300, azimuth_deg=-20),
        PointTarget(600, complex_scattering=1j, azimuth_deg=30),
    ]
    combined = radar.simulate(Scene(targets))
    separate = [radar.simulate(Scene([target])) for target in targets]
    for name, part in combined.components.items():
        np.testing.assert_allclose(
            part.signal, sum(r.components[name].signal for r in separate), atol=1e-10
        )


def test_physical_noise_independent_per_channel_and_variance(radar):
    """阵元预算不重复计入阵列增益；噪声独立且后级每通道方差保持一致。"""
    options = dict(link_budget=RadarEquation(1), noise=ThermalNoise(), noise_seed=31)
    scene = Scene([PointTarget(300, rcs_m2=1, azimuth_deg=20)])
    result = radar.simulate(scene, **options)
    single = replace(radar, rx_array=None).simulate(scene, **options)
    compact = radar.simulate(scene, retain_components=False, **options)
    np.testing.assert_array_equal(compact.rdm.data, result.rdm.data)
    assert compact.components == {}
    noise = result.noise.reshape(8, -1)
    pn = result.components["rx_baseband"].expected_noise_power
    covariance = noise @ noise.conj().T / noise.shape[1] / pn
    np.testing.assert_allclose(covariance, np.eye(8), atol=0.05)
    for name, part in result.components.items():
        # 独立处理观测值与分别处理分量存在 FFT 舍入差，按阶段幅度设绝对误差界。
        np.testing.assert_allclose(
            part.received,
            part.signal + part.noise,
            rtol=1e-12,
            atol=1e-12 * np.max(np.abs(part.signal + part.noise)),
        )
        np.testing.assert_allclose(
            part.expected_noise_power, single.components[name].expected_noise_power
        )
        np.broadcast_to(part.expected_noise_power, part.signal.shape)
        assert result.snr_reports[name].sample_count == part.signal.size
    assert (
        result.metadata["target_link_budgets_at_t0"] == single.metadata["target_link_budgets_at_t0"]
    )


def test_array_snr_window_mask_and_empty_scene(radar):
    """窗口参考跨所有通道平均；mask 必须显式包含通道轴。"""
    scene = Scene([PointTarget(300, azimuth_deg=-15)])
    result = radar.simulate(scene, noise=SNRNoise(snr_db=-5, reference="window"), noise_seed=4)
    assert result.snr_reports["rx_baseband"].expected_snr_db == pytest.approx(-5)
    mask = abs(result.signal) > 0
    selected = radar.simulate(
        scene, noise=SNRNoise(snr_db=3, reference="mask", reference_mask=mask), noise_seed=4
    )
    report = selected.components["rx_baseband"].snr_report(mask, scope="所有通道回波有效区")
    assert report.expected_snr_db == pytest.approx(3)
    with pytest.raises(ValueError, match="同形"):
        radar.simulate(scene, noise=SNRNoise(snr_db=3, reference="mask", reference_mask=mask[0]))
    empty = radar.simulate(Scene())
    assert empty.rx_baseband.shape == result.rx_baseband.shape
    assert np.all(empty.rdm.data == 0)
