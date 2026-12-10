"""PD/FMCW 的基础数字信号处理。

本模块只消费已经生成的接收数据，不重新实现传播和目标物理。所有函数
优先保持清晰的时间轴和物理单位，性能优化留到基准测试之后。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import get_window

from ._cfar_windows import complete_window, training_sum
from .propagation import SPEED_OF_LIGHT_MPS
from .results import CFARResult, RDMResult


def _window(kind: str | None, length: int) -> np.ndarray:
    """创建处理窗；None 表示矩形窗。"""
    if kind is None or kind == "rect":
        return np.ones(length, dtype=np.float64)
    if kind not in {"hann", "hamming", "blackman"}:
        raise ValueError("window 只支持 None、rect、hann、hamming、blackman")
    window = get_window(kind, length, fftbins=False).astype(np.float64)
    if not np.any(abs(window) > 1e-12):
        raise ValueError("窗口在当前长度下全零，请增大样本数或使用 rect")
    return window


def matched_filter(
    rx_baseband: np.ndarray,
    tx_reference: np.ndarray,
    fs_adc_hz: float,
    fast_time_start_s: float = 0.0,
    window: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """对每个 PD 脉冲执行时域匹配滤波。

    返回 `(range_compressed, delay_axis_s)`。使用 full 卷积，因此输出快时间
    长度为 `n_fast + n_reference - 1`，延迟轴已经扣除模板长度造成的偏移。
    输入为 (P, N) 或 (M, P, N)，仅卷积最后一轴，通道之间不混合。
    固定逐脉冲 FFT 运算路径，避免批量大小改变 SIMD 路径和恢复摘要。
    """
    data = np.asarray(rx_baseband, dtype=np.complex128)
    template = np.asarray(tx_reference, dtype=np.complex128)
    if data.ndim not in {2, 3}:
        raise ValueError("rx_baseband 必须是 (P, N) 或 (M, P, N) 数组")
    if template.ndim != 1 or template.size == 0:
        raise ValueError("tx_reference 必须是非空一维数组")
    if fs_adc_hz <= 0:
        raise ValueError("fs_adc_hz 必须大于 0")
    template = template * _window(window, template.size)
    kernel = np.conj(template[::-1])
    length = data.shape[-1] + template.size - 1
    fft_length = next_fast_len(length)
    kernel_spectrum = fft(kernel, fft_length, workers=1)
    compressed = np.empty((*data.shape[:-1], length), dtype=np.complex128)
    # SciPy 的批量 FFT 可随外层形状选择不同 SIMD 路径，产生末位舍入差异。
    # 每条脉冲固定为一维变换；模板频谱复用，工作区不再随整批脉冲数增长。
    for index in np.ndindex(data.shape[:-1]):
        spectrum = fft(data[index], fft_length, workers=1)
        compressed[index] = ifft(spectrum * kernel_spectrum, workers=1)[:length]
    sample_offsets = np.arange(compressed.shape[-1], dtype=np.float64) - (template.size - 1)
    delay_axis = fast_time_start_s + sample_offsets / fs_adc_hz
    return compressed, delay_axis


def matched_filter_noise_power(
    input_noise_power: float,
    n_fast_samples: int,
    tx_reference: np.ndarray,
    window: str | None = None,
) -> np.ndarray:
    """计算白噪声通过全卷积匹配滤波后的逐距离单元期望功率。

    方差传播使用输入方差与 |h|² 的卷积。边缘模板只部分重叠，噪声
    方差因此变小；加窗模板也必须计入平方权重，不能只用模板长度。
    返回长度 n_fast_samples+len(tx_reference)-1 的非负数组。
    """
    if not np.isfinite(input_noise_power) or input_noise_power < 0:
        raise ValueError("input_noise_power 必须是非负有限数")
    if not isinstance(n_fast_samples, int) or n_fast_samples <= 0:
        raise ValueError("n_fast_samples 必须是正整数")
    template = np.asarray(tx_reference, dtype=np.complex128)
    if template.ndim != 1 or not template.size or not np.all(np.isfinite(template)):
        raise ValueError("tx_reference 必须是有限非空一维数组")
    kernel_power = np.abs((template * _window(window, template.size))[::-1]) ** 2
    # 直接实数卷积保留严格非负性，避免 FFT 舍入使零噪声方差成为小负数。
    return input_noise_power * np.convolve(np.ones(n_fast_samples), kernel_power)


def pd_range_doppler(
    range_compressed: np.ndarray,
    pri_s: float,
    fc_hz: float,
    range_axis_m: np.ndarray,
    slow_window: str | None = "hann",
    *,
    backend=None,
) -> RDMResult:
    """沿 PD 慢时间执行 Doppler FFT，并把频率映射为径向速度。

    本项目约定远离为正速度。传播复基带的远离目标多普勒为负频率，
    因此速度轴使用 `v=-fd*lambda/2`。
    支持 (P, R) 或 (M, P, R)；沿倒数第二轴 FFT，空间相位保持 receive。
    """
    data = np.asarray(range_compressed)
    if not np.isfinite(pri_s) or pri_s <= 0 or not np.isfinite(fc_hz) or fc_hz <= 0:
        raise ValueError("pri_s 和 fc_hz 必须为正有限数")
    if data.ndim not in {2, 3}:
        raise ValueError("range_compressed 必须为二维或三维数组")
    return doppler_fft(
        data,
        np.arange(data.shape[-2]) * pri_s,
        range_axis_m,
        fc_hz=fc_hz,
        phase_convention="receive",
        slow_window=slow_window,
        backend=backend,
    )


def doppler_fft(
    data,
    pulse_times_s,
    range_axis_m,
    *,
    fc_hz=None,
    phase_convention="receive",
    slow_window="hann",
    backend=None,
) -> RDMResult:
    """统一慢时间 FFT；检查实际时序，不对缺脉冲或非均匀数据猜测 PRI。

    远离为正速度。receive 相位下 v=-fd*λ/2，conjugated 下符号相反。
    缺少载频时仅输出 Hz，velocity_axis_mps 为 None。FFT 不归一化。
    """
    values = np.asarray(data, dtype=np.complex128)
    times, ranges = np.asarray(pulse_times_s, dtype=float), np.asarray(range_axis_m, dtype=float)
    if values.ndim not in {2, 3} or 0 in values.shape or not np.isfinite(values).all():
        raise ValueError("Doppler 输入必须为有限非空二维或三维复数数据")
    if times.shape != (values.shape[-2],) or times.size < 2 or not np.isfinite(times).all():
        raise ValueError("Doppler 至少需要两个具有实际时间的脉冲")
    steps = np.diff(times)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-8, atol=1e-14):
        raise ValueError("普通 Doppler FFT 要求均匀脉冲时间；请检查丢脉冲或选择非均匀处理器")
    if ranges.shape != (values.shape[-1],) or not np.isfinite(ranges).all():
        raise ValueError("距离轴必须与输入长度匹配且有限")
    if phase_convention not in {"receive", "conjugated"}:
        raise ValueError("Doppler 需要已知相位约定")
    if fc_hz is not None and (not np.isfinite(fc_hz) or fc_hz <= 0):
        raise ValueError("fc_hz 必须为正有限数")
    weighted = values * _window(slow_window, values.shape[-2])[:, None]
    spectrum = np.fft.fftshift(
        np.fft.fft(weighted, axis=-2) if backend is None else backend.fft(weighted, axis=-2),
        axes=-2,
    )
    frequency = np.fft.fftshift(np.fft.fftfreq(values.shape[-2], steps[0]))
    sign = -1 if phase_convention == "receive" else 1
    velocity = None if fc_hz is None else sign * frequency * SPEED_OF_LIGHT_MPS / (2 * fc_hz)
    return RDMResult(spectrum, ranges, velocity, frequency)


@dataclass(frozen=True, slots=True)
class NonuniformDoppler:
    """在实际脉冲时间上执行显式频率网格的非均匀 Doppler 投影。

    该节点不是把不规则采样偷偷插值到规则网格，而是直接计算
    ``X(f)=Σ_p w[p] x[p] exp(-j 2π f t[p])``。因此 ``frequency_axis_hz``
    必须由调用者给出，频率分辨率和搜索范围都属于实验配置。输入是
    :class:`~radarforge.data.RangeProfileBlock`，输出的 ``data`` 仍为
    ``(通道, 频率 bin, 距离 bin)``，并保留实际频率轴与载频映射出的速度轴。

    ``RangeProfileBlock.validity`` 为假的样本按零参与求和；这使得明确的缺脉冲
    能走本节点，同时不会改变普通 ``doppler_fft`` 对非均匀时序的拒绝行为。
    """

    frequency_axis_hz: tuple[float, ...]
    slow_window: str | None = "hann"

    def __post_init__(self):
        """构造时固定频率轴，拒绝重复或未排序的频率。"""
        axis = np.asarray(self.frequency_axis_hz, dtype=float)
        if (
            axis.ndim != 1
            or axis.size < 2
            or not np.isfinite(axis).all()
            or np.any(np.diff(axis) <= 0)
        ):
            raise ValueError("frequency_axis_hz 必须是至少两个严格递增的有限频率")
        # 用可产生非零端点的短向量检查名称；实际长度在 process 时使用 CPI 脉冲数。
        _window(self.slow_window, 8)
        object.__setattr__(self, "frequency_axis_hz", tuple(float(v) for v in axis))

    def describe(self):
        """声明非均匀时间输入、输出协议和可复现实验参数。"""
        return {
            "implementation": f"{type(self).__module__}:{type(self).__qualname__}",
            "version": "1",
            "stateful": False,
            "contract": {"input": "range_profile", "output": "rdm"},
            "parameters": {
                "frequency_axis_hz": list(self.frequency_axis_hz),
                "slow_window": self.slow_window,
                "time_basis": "actual_pulse_times_s",
                "projection": "complex_nonuniform_dft",
            },
        }

    def prepare(self, context):
        """该节点无跨 CPI 状态。"""
        return None

    def process(self, block, state, context):
        """按实际脉冲时间计算复数 Doppler 投影。"""
        from .data import RangeProfileBlock

        if not isinstance(block, RangeProfileBlock):
            raise TypeError("NonuniformDoppler 仅接受 RangeProfileBlock")
        values = np.asarray(block.data, dtype=np.complex128)
        times = np.asarray(block.pulse_times_s, dtype=float)
        frequencies = np.asarray(self.frequency_axis_hz, dtype=float)
        if values.ndim != 3 or times.shape != (values.shape[1],):
            raise ValueError("RangeProfileBlock 的脉冲时间轴与数据形状不匹配")
        if block.phase_convention not in {"receive", "conjugated"}:
            raise ValueError("非均匀 Doppler 需要已知 receive 或 conjugated 相位约定")
        weights = _window(self.slow_window, values.shape[1])
        kernel = np.exp(-2j * np.pi * frequencies[:, None] * times[None, :])
        valid_values = np.where(block.validity, values, 0.0)
        spectrum = np.einsum("p,dp,mpr->mdr", weights, kernel, valid_values, optimize=True)
        fc_hz = block.acquisition.get("fc_hz")
        if fc_hz is None:
            velocity = None
        else:
            sign = -1 if block.phase_convention == "receive" else 1
            velocity = sign * frequencies * SPEED_OF_LIGHT_MPS / (2 * float(fc_hz))
        return RDMResult(spectrum, block.range_axis_m, velocity, frequencies)

    def finish(self, state, context):
        """该节点无资源需要释放。"""


def fmcw_range_fft(dechirped_if, fs_adc_hz, slope_hz_per_s, fast_window="hann", *, backend=None):
    """仅执行 FMCW 距离 FFT，返回逐 Chirp 复数距离像和距离轴。

    输入 tx*conj(rx) 的正拍频半轴对应正距离；保留 conjugated 空间相位。
    运动时距离轴包含拍频中的 Doppler 耦合，不在此隐式补偿。
    """
    data = np.asarray(dechirped_if, dtype=np.complex128)
    if data.ndim not in {2, 3} or 0 in data.shape or not np.isfinite(data).all():
        raise ValueError("IF 必须是有限非空二维或三维数组")
    if (
        not np.isfinite(fs_adc_hz)
        or fs_adc_hz <= 0
        or not np.isfinite(slope_hz_per_s)
        or slope_hz_per_s <= 0
    ):
        raise ValueError("采样率与斜率必须为正有限数")
    n_fast = data.shape[-1]
    frequencies = np.fft.fftfreq(n_fast, 1 / fs_adc_hz)
    valid = (frequencies >= 0) & (frequencies < fs_adc_hz / 2)
    windowed = data * _window(fast_window, n_fast)
    spectrum = (
        np.fft.fft(windowed, axis=-1) if backend is None else backend.fft(windowed, axis=-1)
    )[..., valid]
    return spectrum, frequencies[valid] * SPEED_OF_LIGHT_MPS / (2 * slope_hz_per_s)


def fmcw_range_doppler(
    dechirped_if: np.ndarray,
    fs_adc_hz: float,
    chirp_period_s: float,
    slope_hz_per_s: float,
    fc_hz: float,
    fast_window: str | None = "hann",
    slow_window: str | None = "hann",
    *,
    backend=None,
) -> RDMResult:
    """对 FMCW IF 执行 Range FFT 和 Doppler FFT。

    当前使用 `tx * conj(rx)`，静止目标的正拍频对应正距离；该 Dechirp
    方向下，慢时间正频率映射为远离速度。
    支持 (P, N) 或 (M, P, N)，末两轴做 FFT，空间相位保持 conjugated。
    """
    if (
        not np.isfinite(chirp_period_s)
        or chirp_period_s <= 0
        or not np.isfinite(fc_hz)
        or fc_hz <= 0
    ):
        raise ValueError("Chirp 周期与载频必须为正有限数")
    data, ranges = fmcw_range_fft(
        dechirped_if, fs_adc_hz, slope_hz_per_s, fast_window, backend=backend
    )
    return doppler_fft(
        data,
        np.arange(data.shape[-2]) * chirp_period_s,
        ranges,
        fc_hz=fc_hz,
        phase_convention="conjugated",
        slow_window=slow_window,
        backend=backend,
    )


def ca_cfar_2d(
    rdm_data: np.ndarray,
    training_cells: tuple[int, int] = (4, 4),
    guard_cells: tuple[int, int] = (1, 1),
    threshold_scale: float = 5.0,
    *,
    validity: np.ndarray | None = None,
) -> CFARResult:
    """执行基础二维 Cell-Averaging CFAR。

    `threshold_scale` 是噪声训练单元平均功率的倍数。边缘无法形成完整
    训练窗的位置保持为未检测，后续版本再增加边缘策略和有序统计 CFAR。
    """
    data = np.asarray(rdm_data, dtype=np.complex128)
    if data.ndim != 2:
        raise ValueError("rdm_data 必须是二维数组")
    if any(
        isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
        for x in (*training_cells, *guard_cells)
    ):
        raise ValueError("训练和保护单元必须是整数")
    train_v, train_r = training_cells
    guard_v, guard_r = guard_cells
    if min(train_v, train_r) <= 0 or min(guard_v, guard_r) < 0:
        raise ValueError("训练单元必须为正，保护单元不能为负")
    if not np.isfinite(threshold_scale) or threshold_scale <= 0:
        raise ValueError("threshold_scale 必须大于 0")
    valid = np.ones(data.shape, dtype=bool) if validity is None else np.asarray(validity)
    if valid.shape != data.shape or valid.dtype != bool or not np.isfinite(data[valid]).all():
        raise ValueError("validity 必须同形布尔，有效 CFAR 输入必须有限")
    power = np.abs(data) ** 2
    threshold = np.full_like(power, np.inf, dtype=np.float64)
    detections = np.zeros(power.shape, dtype=bool)
    half_v = train_v + guard_v
    half_r = train_r + guard_r
    # 直接求四个不相交训练矩形的和，保护区从不进入背景计算。
    training_count = (2 * half_v + 1) * (2 * half_r + 1) - (2 * guard_v + 1) * (2 * guard_r + 1)
    noise_power = (
        training_sum(np.where(valid, power, 0), (half_v, half_r), (guard_v, guard_r))
        / training_count
    )
    complete = complete_window(valid, (half_v, half_r))
    threshold[complete] = noise_power[complete] * threshold_scale
    detections = complete & (power > threshold)
    return CFARResult(detections, threshold)
