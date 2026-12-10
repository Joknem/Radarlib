"""独立解析阵列因子、几何路径差与 Bartlett 噪声增益验收。"""

import numpy as np
import pytest

from radarforge import (
    PointTarget,
    SignalComponents,
    UniformLinearArray,
    bartlett_spectrum,
    beamform_bartlett,
    beamform_bartlett_components,
)

C = 299_792_458.0
FC = 10e9


@pytest.mark.parametrize("angle", [-40, 0, 30])
def test_steering_against_spherical_receive_path(angle):
    """独立球面接收路径验证远场符号与单程空间系数，公共发射路径抵消。"""
    array = UniformLinearArray(8, C / FC / 2)
    target_xyz = 1e5 * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0])
    distances = np.linalg.norm(target_xyz - array.positions_m, axis=1)
    geometric_response = np.exp(-2j * np.pi * FC / C * (distances - distances[0]))
    np.testing.assert_allclose(array.steering_vector(angle, FC), geometric_response, atol=2e-5)
    np.testing.assert_allclose(
        array.steering_vector(angle, FC, phase_convention="conjugated"),
        geometric_response.conj(),
        atol=2e-5,
    )


def test_bartlett_matches_dirichlet_pattern_and_null():
    """单目标功率谱符合有限等比级数；矩形权重第一零点 sinθ=2/M。"""
    m = 8
    array = UniformLinearArray(m, C / FC / 2)
    angles = np.linspace(-80, 80, 801)
    spectrum = bartlett_spectrum(np.ones((m, 7), complex), array, FC, angles)
    delta = 0.5 * np.sin(np.deg2rad(angles))
    expected = (np.sinc(m * delta) / np.sinc(delta)) ** 2
    np.testing.assert_allclose(spectrum.power, expected, atol=1e-14)
    assert spectrum.n_snapshots == 7
    assert spectrum.power.max() == pytest.approx(1)
    first_null = np.rad2deg(np.arcsin(2 / m))
    null = bartlett_spectrum(np.ones((m, 1)), array, FC, [first_null])
    assert null.power[0] < 1e-28


def test_covariance_identity_and_coherent_cross_terms():
    """快拍均方与 aᴴR̂a/M² 相等；相干双源必须保留交叉项。"""
    rng = np.random.default_rng(42)
    array = UniformLinearArray(6, C / FC / 2)
    angles = np.linspace(-70, 70, 81)
    x = rng.normal(size=(6, 37)) + 1j * rng.normal(size=(6, 37))
    a = array.steering_vector(angles, FC)
    covariance = x @ x.conj().T / 37
    expected = np.einsum("ma,mn,na->a", a.conj(), covariance, a).real / 36
    np.testing.assert_allclose(bartlett_spectrum(x, array, FC, angles).power, expected)
    a1, a2 = array.steering_vector([-12, 16], FC).T
    combined = bartlett_spectrum((a1 + a2)[:, None], array, FC, angles).power
    separate = sum(bartlett_spectrum(a[:, None], array, FC, angles).power for a in (a1, a2))
    assert np.max(abs(combined - separate)) > 0.01


def test_two_orthogonal_sources_power_addition_and_resolution():
    """整周期慢时间复指数的交叉平均为零；分离双源保留两峰。"""
    array = UniformLinearArray(16, C / FC / 2)
    true_angles = [-25, 20]
    phases = np.exp(2j * np.pi * np.array([3, 7])[:, None] * np.arange(64) / 64)
    x = array.steering_vector(true_angles, FC) @ phases
    angles = np.linspace(-60, 60, 2401)
    result = bartlett_spectrum(x, array, FC, angles)
    expected = sum(
        bartlett_spectrum(array.steering_vector(a, FC)[:, None], array, FC, angles).power
        for a in true_angles
    )
    np.testing.assert_allclose(result.power, expected, atol=1e-14)
    for true in true_angles:
        region = abs(angles - true) < 3
        peak = angles[region][np.argmax(result.power[region])]
        assert abs(peak - true) < 0.1


def test_white_noise_floor_and_array_snr_gain():
    """使用正交基快拍精确构造单位协方差，无随机容差地验证 Pn/M。"""
    m, pn, ps = 8, 2.0, 3.0
    array = UniformLinearArray(m, C / FC / 2)
    noise = np.sqrt(m * pn) * np.eye(m, dtype=complex)
    signal = np.sqrt(ps) * array.steering_vector(20, FC)[:, None] * np.ones((1, m))
    part = SignalComponents("selected", signal, noise, signal + noise, pn, "W")
    angles = np.array([-20, 0, 20, 45])
    beams = beamform_bartlett_components(part, array, FC, angles)
    np.testing.assert_allclose(np.mean(abs(beams.noise) ** 2, axis=1), pn / m)
    np.testing.assert_allclose(beams.expected_noise_power, pn / m)
    np.testing.assert_allclose(beams.signal[2], np.sqrt(ps), atol=1e-14)
    np.testing.assert_allclose(beams.received, beamform_bartlett(part.received, array, FC, angles))
    mask = np.zeros(beams.signal.shape, bool)
    mask[2] = True
    report = beams.snr_report(mask, scope="固定距离单元、20 度波束、8 个快拍")
    assert report.expected_snr_db == pytest.approx(10 * np.log10(ps / pn) + 10 * np.log10(m))


def test_grating_lobe_and_one_element_limit():
    """间距 λ 时 ±30 度不可区分；单阵元功率谱没有角度信息。"""
    array = UniformLinearArray(8, C / FC)
    np.testing.assert_allclose(
        array.steering_vector(-30, FC), array.steering_vector(30, FC), atol=3e-14
    )
    spectrum = bartlett_spectrum(
        np.array([[2j, 2j]]), UniformLinearArray(1, 0.01), FC, [-40, 0, 40]
    )
    np.testing.assert_allclose(spectrum.power, 4)
    empty = bartlett_spectrum(np.zeros((8, 2)), array, FC, [-30, 0, 30])
    np.testing.assert_array_equal(empty.power, 0)


@pytest.mark.parametrize("count, spacing", [(0, 1), (2.5, 1), (True, 1), (2, 0), (2, np.nan)])
def test_invalid_geometry(count, spacing):
    with pytest.raises(ValueError):
        UniformLinearArray(count, spacing)


@pytest.mark.parametrize("angle", [91, -91, np.nan, np.inf])
def test_invalid_target_angle(angle):
    with pytest.raises(ValueError, match="azimuth"):
        PointTarget(300, azimuth_deg=angle)


def test_invalid_snapshots_and_steering():
    array = UniformLinearArray(4, 0.01)
    for data in [np.ones(4), np.ones((3, 2)), np.ones((4, 0)), np.full((4, 2), np.nan)]:
        with pytest.raises(ValueError, match="snapshots"):
            bartlett_spectrum(data, array, FC, [0])
    for angles in [[], [[0]], [91], [np.nan]]:
        with pytest.raises(ValueError):
            bartlett_spectrum(np.ones((4, 2)), array, FC, angles)
    for fc in [0, -1, np.nan]:
        with pytest.raises(ValueError, match="fc_hz"):
            array.steering_vector(0, fc)
    with pytest.raises(ValueError, match="phase_convention"):
        array.steering_vector(0, FC, phase_convention="wrong")
