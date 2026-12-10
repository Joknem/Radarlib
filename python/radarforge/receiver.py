"""接收机等效模型：滤波、抽取、相关噪声和非线性 ADC。"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from .data import readonly
from .noise import complex_white_noise


@dataclass(frozen=True, slots=True)
class ReceiverSamples:
    """真实接收输出及其采样/有效性，不要求提供信号与噪声分量。"""

    received: np.ndarray
    fs_hz: float
    validity: np.ndarray
    linear: bool
    group_delay_s: float | None
    input_saturation_fraction: float


@dataclass(frozen=True, slots=True)
class ReceiverOutput:
    """实际输出、无噪声参考及残差；非线性残差不称为独立接收机噪声。"""

    received: np.ndarray
    reference: np.ndarray
    residual: np.ndarray
    fs_hz: float
    validity: np.ndarray
    linear: bool
    group_delay_s: float | None
    input_saturation_fraction: float


@dataclass(frozen=True, slots=True)
class ReceiverChain:
    """每接收窗零初始 FIR、整数抽取及可选 I/Q 分别量化。

    taps 是明确的离散等效滤波器；抽取前应提供抗混叠滤波。若 decimation>1
    而 taps 只有一个系数则拒绝，不能仅修改 fs 来伪装降低噪声带宽。
    ADC 满量程使用输入幅度单位，保留实际量化/限幅输出。
    """

    taps: tuple[complex, ...] = (1 + 0j,)
    decimation: int = 1
    adc_bits: int | None = None
    full_scale: float = 1.0
    channel_gains: tuple[complex, ...] | None = None

    def __post_init__(self):
        """检查抽取、ADC 和 FIR 参数。"""
        taps = np.asarray(self.taps, dtype=complex)
        if taps.ndim != 1 or not taps.size or not np.isfinite(taps).all() or not np.any(taps):
            raise ValueError("FIR 必须为非零有限一维系数")
        if (
            isinstance(self.decimation, bool)
            or not isinstance(self.decimation, int)
            or self.decimation < 1
        ):
            raise ValueError("抽取率必须为正整数")
        if self.decimation > 1 and taps.size < 2:
            raise ValueError("抽取前必须明确提供抗混叠滤波器")
        if self.adc_bits is not None and (
            isinstance(self.adc_bits, bool)
            or not isinstance(self.adc_bits, int)
            or not 2 <= self.adc_bits <= 24
        ):
            raise ValueError("ADC 位数必须在 2 到 24 之间")
        if not np.isfinite(self.full_scale) or self.full_scale <= 0:
            raise ValueError("ADC full_scale 必须正有限")
        object.__setattr__(self, "taps", tuple(taps))
        if self.channel_gains is not None:
            gains = np.asarray(self.channel_gains, dtype=complex)
            if gains.ndim != 1 or not gains.size or not np.isfinite(gains).all():
                raise ValueError("channel_gains 必须是逐通道有限复增益")
            object.__setattr__(self, "channel_gains", tuple(gains))

    def equivalent_noise_bandwidth_hz(self, fs_hz):
        """复基带白噪声的双边等效带宽 fs*Σ|h|²/|Σh|²；DC 零增益时无定义。"""
        dc = abs(sum(self.taps)) ** 2
        if not np.isfinite(fs_hz) or fs_hz <= 0 or dc == 0:
            raise ValueError("ENBW 需要正采样率和非零 DC 增益")
        return float(fs_hz * np.sum(abs(np.asarray(self.taps)) ** 2) / dc)

    def _linear(self, data):
        if self.channel_gains is not None:
            if data.ndim != 3 or data.shape[0] != len(self.channel_gains):
                raise ValueError("通道失配要求输入为匹配的 (M,P,N)")
            data = data * np.asarray(self.channel_gains)[:, None, None]
        return lfilter(self.taps, [1.0], data, axis=-1)[..., :: self.decimation]

    def _adc(self, data):
        if self.adc_bits is None:
            return data
        quantum = 2 * self.full_scale / (2**self.adc_bits)

        def quantize(value):
            return (
                np.clip(
                    np.rint(value / quantum),
                    -(2 ** (self.adc_bits - 1)),
                    2 ** (self.adc_bits - 1) - 1,
                )
                * quantum
            )

        return quantize(data.real) + 1j * quantize(data.imag)

    def observe(self, data, fs_hz):
        """对实际观测滤波、抽取和量化；正常处理不依赖分量拆分。"""
        data = np.asarray(data, dtype=complex)
        if not data.size or not np.isfinite(data).all() or not np.isfinite(fs_hz) or fs_hz <= 0:
            raise ValueError("接收输入必须有限且采样率为正")
        combined = self._linear(data)
        observed = self._adc(combined)
        valid = np.broadcast_to(
            np.arange(observed.shape[-1]) * self.decimation >= len(self.taps) - 1, observed.shape
        )
        taps = np.asarray(self.taps)
        delay = (len(taps) - 1) / (2 * fs_hz) if np.allclose(taps, taps[::-1]) else None
        saturation = (
            float(
                np.mean(
                    (abs(combined.real) >= self.full_scale)
                    | (abs(combined.imag) >= self.full_scale)
                )
            )
            if self.adc_bits is not None
            else 0.0
        )
        return ReceiverSamples(
            readonly(observed),
            fs_hz / self.decimation,
            readonly(valid),
            self.adc_bits is None,
            delay,
            saturation,
        )

    def apply(self, signal, noise, fs_hz):
        """独立评估接口：先处理实际 signal+noise，再计算参考与残差。"""
        signal, noise = np.asarray(signal, complex), np.asarray(noise, complex)
        if (
            signal.shape != noise.shape
            or not np.isfinite(signal).all()
            or not np.isfinite(noise).all()
        ):
            raise ValueError("接收分量必须同形且有限")
        observed = self.observe(signal + noise, fs_hz)
        reference = self._adc(self._linear(signal))
        return ReceiverOutput(
            observed.received,
            readonly(reference),
            readonly(observed.received - reference),
            observed.fs_hz,
            observed.validity,
            observed.linear,
            observed.group_delay_s,
            observed.input_saturation_fraction,
        )


def spatial_correlated_noise(covariance, n_samples, *, seed=None):
    """按指定 Hermitian 半正定 E[n nᴴ] 生成 (M,N) 圆对称复高斯噪声。"""
    matrix = np.asarray(covariance, dtype=complex)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.conj().T, rtol=1e-12, atol=0)
    ):
        raise ValueError("噪声协方差必须为有限 Hermitian 方阵")
    values, vectors = np.linalg.eigh(matrix)
    tolerance = 1e-12 * max(float(np.max(abs(values))), np.finfo(float).tiny)
    if values.min() < -tolerance:
        raise ValueError("噪声协方差不是半正定")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("n_samples 必须为正整数")
    white = complex_white_noise((matrix.shape[0], n_samples), 1, seed)
    return (vectors * np.sqrt(np.maximum(values, 0))) @ white


def colored_noise(shape, taps, power, *, seed=None):
    """有限 FIR 有色噪声，预热消除零初始过渡，稳态期望功率由 power 指定。"""
    taps = np.asarray(taps, dtype=complex)
    if taps.ndim != 1 or not taps.size or not np.isfinite(taps).all() or not np.any(taps):
        raise ValueError("有色噪声 FIR 必须非零有限")
    taps = taps / np.sqrt(np.sum(abs(taps) ** 2))
    raw = complex_white_noise((*shape[:-1], shape[-1] + len(taps) - 1), power, seed)
    return lfilter(taps, [1], raw, axis=-1)[..., len(taps) - 1 :]
