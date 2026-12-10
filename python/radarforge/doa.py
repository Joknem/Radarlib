"""Bartlett 测角：显式空间快拍、单位响应权重和同级噪声传播。"""

import numpy as np

from .arrays import PhaseConvention, UniformLinearArray
from .results import BartlettResult, SignalComponents


def _weights(snapshots, array, fc_hz, scan_angles_deg, phase_convention):
    """验证空间数据；禁止悄悄展平距离/速度维度形成不明统计范围。"""
    if not isinstance(array, UniformLinearArray):
        raise TypeError("array 必须是 UniformLinearArray")
    data = np.asarray(snapshots, dtype=np.complex128)
    if (
        data.ndim != 2
        or data.shape[0] != array.n_elements
        or data.shape[1] == 0
        or not np.all(np.isfinite(data))
    ):
        raise ValueError("snapshots 必须为有限非空 (n_elements, n_snapshots) 复数数组")
    angles = np.asarray(scan_angles_deg, dtype=np.float64)
    if angles.ndim != 1 or angles.size == 0:
        raise ValueError("scan_angles_deg 必须是非空一维数组")
    steering = array.steering_vector(angles, fc_hz, phase_convention=phase_convention)
    # w=a/M 使观察方向的单位幅度信号保持单位幅度；求和已在共轭转置中补偿相位。
    return data, steering / array.n_elements


def beamform_bartlett(
    snapshots: np.ndarray,
    array: UniformLinearArray,
    fc_hz: float,
    scan_angles_deg: np.ndarray,
    *,
    phase_convention: PhaseConvention = "receive",
) -> np.ndarray:
    """对 (M, K) 空间快拍形成 A 个波束，返回 (A, K) complex128。

    每列必须对应各通道同一次观测；函数不减均值，避免删除静止目标。
    权重 w=a/M，输出 y=wᴴx。原始 IQ/PD 使用 receive，FMCW IF/RDM 使用
    conjugated。一个快拍也允许，但它不能代表可靠的多快拍统计估计。
    错误 shape、非有限样本或非法角度/载频/约定抛出 ValueError。
    """
    data, weights = _weights(snapshots, array, fc_hz, scan_angles_deg, phase_convention)
    return weights.conj().T @ data


def bartlett_spectrum(
    snapshots: np.ndarray,
    array: UniformLinearArray,
    fc_hz: float,
    scan_angles_deg: np.ndarray,
    *,
    phase_convention: PhaseConvention = "receive",
) -> BartlettResult:
    """计算角度功率谱 P(θ)=mean_k|a(θ)ᴴx[k]/M|²，返回 BartlettResult。

    功率单位与输入 |IQ|² 一致，包含输入级已有的脉压/FFT 增益。
    接收数据的谱包含噪声与交叉项，不是 SNR；不自动识别峰数或估计目标数。
    """
    beams = beamform_bartlett(
        snapshots, array, fc_hz, scan_angles_deg, phase_convention=phase_convention
    )
    return BartlettResult(
        np.array(scan_angles_deg, dtype=np.float64, copy=True),
        np.mean(np.abs(beams) ** 2, axis=1),
        beams.shape[1],
        phase_convention,
    )


def beamform_bartlett_components(
    components: SignalComponents,
    array: UniformLinearArray,
    fc_hz: float,
    scan_angles_deg: np.ndarray,
    *,
    phase_convention: PhaseConvention = "receive",
) -> SignalComponents:
    """处理已经选成 (M, K) 的信号/噪声分量，返回 (A, K) 三分量。

    要求同一快拍的噪声在通道之间独立；传播解析方差 sum_m|w_m|² V_mk。
    本项目各通道独立接收机满足该条件；空间有色噪声需要完整协方差模型。
    各角度波束之间的噪声通常相关，返回方差不表示波束之间相互独立。
    调用 snr_report 时应选择目标角度并注明上游距离/速度/快拍范围。
    """
    signal, weights = _weights(components.signal, array, fc_hz, scan_angles_deg, phase_convention)
    noise = np.asarray(components.noise, dtype=np.complex128)
    if noise.shape != signal.shape or not np.all(np.isfinite(noise)):
        raise ValueError("noise 必须与 signal 同形且有限")
    variance = np.broadcast_to(components.expected_noise_power, signal.shape)
    if not np.all(np.isfinite(variance)) or np.any(variance < 0):
        raise ValueError("expected_noise_power 必须可广播且非负有限")
    beam_signal, beam_noise = weights.conj().T @ signal, weights.conj().T @ noise
    return SignalComponents(
        "bartlett",
        beam_signal,
        beam_noise,
        beam_signal + beam_noise,
        np.abs(weights.T) ** 2 @ variance,
        components.power_unit,
    )
