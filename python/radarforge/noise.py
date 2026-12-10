"""接收输入端等效热噪声、复高斯采样和已知真值的 SNR 测量。"""

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .power import _finite

BOLTZMANN_J_PER_K = 1.380649e-23
REFERENCE_TEMPERATURE_K = 290.0


def complex_white_noise(shape, power: float, seed: int | None = None) -> np.ndarray:
    """按期望总功率生成复白噪声；I/Q 各半功率，不重标定随机结果。"""
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError("seed 必须是非负整数或 None")
    _finite(power, "噪声功率", minimum=0)
    if power == 0:
        return np.zeros(shape, dtype=np.complex128)
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.sqrt(power / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def indexed_complex_noise(shape, power, seed, *, pulse_start=0, stream="receiver"):
    """Philox-v1 具名噪声：每个 (通道,绝对脉冲) 是独立流，快时间有序。

    固定采样网格、seed 和 stream 时，切块、恢复和后端改变都不重抽噪声。
    每个复样本两次标准正态抽样，不对实际样本功率重新归一化。
    """
    if len(shape) not in (2, 3) or any(n < 1 for n in shape):
        raise ValueError("噪声 shape 必须为 (P,N) 或 (M,P,N)")
    if seed is None or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("索引噪声必须提供非负整数 seed")
    if not isinstance(pulse_start, int) or pulse_start < 0:
        raise ValueError("pulse_start 必须非负整数")
    _finite(power, "噪声功率", minimum=0)
    m, p, n = (1, *shape) if len(shape) == 2 else shape
    result = np.zeros((m, p, n), complex)
    tag = int.from_bytes(hashlib.sha256(stream.encode()).digest()[:8], "little")
    for channel in range(m):
        for pulse in range(p):
            rng = np.random.Generator(
                np.random.Philox(np.random.SeedSequence([seed, tag, channel, pulse_start + pulse]))
            )
            values = rng.standard_normal((2, n))
            result[channel, pulse] = np.sqrt(power / 2) * (values[0] + 1j * values[1])
    return result[0] if len(shape) == 2 else result


@dataclass(frozen=True, slots=True, kw_only=True)
class SNRNoise:
    """指定输入端 SNR 的实验噪声，与 ThermalNoise 互斥。

    必须显式选择 reference：window 为整个原始接收窗口的场景平均功率，
    mask 为 reference_mask 内的场景功率，target_t0 为指定目标 t=0 开启期
    的物理预算（需要 link_budget），fixed 为外部固定的参考功率。
    fixed 必须同时指定 reference_power 和 power_unit（W 或 normalized）；
    距离扫描可复用该配置，以免重新标定噪声抵消距离衰减。
    snr_db 是期望值，每次噪声实现允许自然统计波动。
    """

    snr_db: float
    reference: Literal["window", "mask", "target_t0", "fixed"]
    reference_mask: np.ndarray | None = None
    target_index: int | None = None
    reference_power: float | None = None
    power_unit: Literal["W", "normalized"] | None = None

    def __post_init__(self) -> None:
        if np.ndim(self.snr_db) != 0:
            raise ValueError("snr_db 必须是标量")
        _finite(self.snr_db, "snr_db")
        object.__setattr__(self, "snr_db", float(self.snr_db))
        if self.reference not in {"window", "mask", "target_t0", "fixed"}:
            raise ValueError("reference 必须为 window、mask、target_t0 或 fixed")
        if (self.reference_mask is not None) != (self.reference == "mask"):
            raise ValueError("reference_mask 仅在 mask 模式提供，且不可省略")
        if self.reference_mask is not None:
            mask = np.array(self.reference_mask, copy=True)
            if mask.dtype != bool or not np.any(mask):
                raise ValueError("reference_mask 必须是至少选中一个样本的布尔数组")
            mask.setflags(write=False)
            object.__setattr__(self, "reference_mask", mask)
        if self.reference == "target_t0":
            if (
                isinstance(self.target_index, bool)
                or not isinstance(self.target_index, int)
                or self.target_index < 0
            ):
                raise ValueError("target_t0 需要非负整数 target_index")
        elif self.target_index is not None:
            raise ValueError("target_index 仅用于 target_t0")
        if self.reference == "fixed":
            if self.reference_power is None or self.power_unit not in {"W", "normalized"}:
                raise ValueError("fixed 需要 reference_power 及 power_unit=W 或 normalized")
            if np.ndim(self.reference_power) != 0:
                raise ValueError("reference_power 必须是标量")
            _finite(self.reference_power, "reference_power", positive=True)
            object.__setattr__(self, "reference_power", float(self.reference_power))
        elif self.reference_power is not None or self.power_unit is not None:
            raise ValueError("reference_power 和 power_unit 仅用于 fixed")

    def power_for_reference(self, reference_power: float) -> float:
        """由正参考功率反推期望噪声功率，拒绝溢出或下溢到零。"""
        _finite(reference_power, "参考信号功率", positive=True)
        with np.errstate(over="ignore", under="ignore"):
            power = np.power(10.0, np.log10(reference_power) - self.snr_db / 10)
        return float(_finite(power, "实验噪声功率", positive=True))


def snr_db(signal_power, noise_power):
    """以 10 log10(Ps/Pn) 计算 SNR；零信号为 -inf，零噪声为 +inf。

    两种功率必须处于同一处理级、同一单位；0/0 没有定义，明确报错。
    """
    signal = _finite(signal_power, "signal_power", minimum=0)
    noise = _finite(noise_power, "noise_power", minimum=0)
    if np.any((signal == 0) & (noise == 0)):
        raise ValueError("信号与噪声同时为零时 SNR 未定义")
    with np.errstate(divide="ignore"):
        return 10 * (np.log10(signal) - np.log10(noise))


def measure_snr_db(clean: np.ndarray, noisy: np.ndarray, mask=None) -> float:
    """用已知无噪声真值测量选定样本的 SNR，不从含目标数据猜噪声底。

    clean/noisy 必须同形、有限、非空。mask 可指定有效回波区间；不提供时
    对整个窗口取平均（含关断区的占空比）。适用于原始 IQ 或同级 DSP 输出。
    """
    signal = np.asarray(clean, dtype=np.complex128)
    observed = np.asarray(noisy, dtype=np.complex128)
    if signal.shape != observed.shape or not signal.size:
        raise ValueError("clean/noisy 必须同形且非空")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(observed)):
        raise ValueError("clean/noisy 必须有限")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != signal.shape or not np.any(mask):
            raise ValueError("mask 必须是同形且至少选中一个样本的布尔数组")
        signal, observed = signal[mask], observed[mask]
    return float(snr_db(np.mean(np.abs(signal) ** 2), np.mean(np.abs(observed - signal) ** 2)))


@dataclass(frozen=True, slots=True)
class ThermalNoise:
    """热噪声参数：源温度与噪声系数分开，避免重复计算接收机噪声。

    Teq = source_temperature_k + 290*(10**(noise_figure_db/10)-1)。
    power_w(B) 可计算任意等效噪声带宽的预算；sample(shape, fs) 的离散
    白噪声覆盖整个复采样带宽 B=fs，每个 I/Q 分量方差是总功率的一半。
    当前不模拟窄带模拟滤波器和由其产生的时间相关噪声。
    """

    source_temperature_k: float = 290.0
    noise_figure_db: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.source_temperature_k, "source_temperature_k", minimum=0)
        _finite(self.noise_figure_db, "noise_figure_db", minimum=0)
        _finite(self.equivalent_temperature_k, "等效温度", minimum=0)

    @property
    def equivalent_temperature_k(self) -> float:
        """返回折算到输入端的总等效噪声温度（K）。"""
        with np.errstate(over="ignore"):
            factor = np.power(10.0, self.noise_figure_db / 10)
        return float(self.source_temperature_k + REFERENCE_TEMPERATURE_K * (factor - 1))

    def power_w(self, bandwidth_hz: float) -> float:
        """计算 Pn=k Teq B（W）；B 是总等效噪声带宽，不是自动取 Chirp 带宽。"""
        _finite(bandwidth_hz, "bandwidth_hz", positive=True)
        return float(
            _finite(
                BOLTZMANN_J_PER_K * self.equivalent_temperature_k * bandwidth_hz,
                "噪声功率",
                minimum=0,
            )
        )

    def sample(self, shape: tuple[int, ...], fs_hz: float, seed: int | None = None) -> np.ndarray:
        """生成 complex128 白噪声（√W）；局部 RNG 不改变全局随机状态。

        相同 seed/shape 保证本环境重现；None 每次重新取熵。零温度、零 NF
        返回严格零数组；不强制归一化每次随机结果的实测功率。
        """
        return complex_white_noise(shape, self.power_w(fs_hz), seed)
