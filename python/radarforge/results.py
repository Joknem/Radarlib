"""RadarForge 的结果数据协议。

结果对象只描述数据和时间元数据，不负责生成波形或执行 DSP。这样后续
脉冲压缩、Doppler FFT 和 GPU 后端可以共享同一输出协议。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .noise import snr_db


@dataclass(frozen=True, slots=True)
class SNRReport:
    """同一处理级、同一选区的场景总信号 SNR；不是单目标 SINR。

    expected_snr_db 使用解析期望噪声功率。measured_snr_db 是本次选区
    实现的能量比；单样本时不报告它，避免将随机小分母误认为性能提高。
    sample_count 是数组元素数，不保证经过滤波后这些样本统计独立。
    0/0 返回 None；纯噪声为 -inf，有信号无噪声为 +inf。
    """

    stage: str
    scope: str
    sample_count: int
    power_unit: str
    signal_power: float
    expected_noise_power: float
    measured_noise_power: float
    expected_snr_db: float | None
    measured_snr_db: float | None


@dataclass(frozen=True, slots=True)
class SignalComponents:
    """一个处理级的信号、噪声与接收数据，均为相同 shape 的 complex128。

    expected_noise_power 是每个单元的解析噪声方差，可为标量或可广播数组。
    它包含滤波器/窗的增益及卷积边缘效应，不用本次随机噪声替代。
    noise_covariance 可保存快时间协方差变换树，供后续线性评估使用；
    joint_covariance 可额外保存通道、脉冲与快时间的联合线性统计。
    正常处理节点不接收这些独立评估附件。
    """

    stage: str
    signal: np.ndarray
    noise: np.ndarray
    received: np.ndarray
    expected_noise_power: float | np.ndarray
    power_unit: str
    noise_covariance: Any = None
    joint_covariance: Any = None

    def snr_report(self, mask: np.ndarray | None = None, *, scope: str | None = None) -> SNRReport:
        """报告指定选区的平均功率比；自定义 mask 必须给出中文 scope 说明。

        未给 mask 时统计整个阶段数组，含关断区或全卷积边缘。处理后目标
        单元应按真值位置预先选择，不根据含噪结果搜索最大峰值。
        """
        if mask is None:
            selected = np.ones(self.signal.shape, dtype=bool)
            scope = scope or "完整阶段数组（场景相干总信号，含关断区或卷积边缘）"
        else:
            selected = np.asarray(mask)
            if selected.dtype != bool or selected.shape != self.signal.shape or not selected.any():
                raise ValueError("mask 必须与阶段数组同形、为布尔类型且非空")
            if not isinstance(scope, str) or not scope.strip():
                raise ValueError("自定义 mask 必须提供非空 scope，说明 SNR 统计范围")
        count = int(np.count_nonzero(selected))
        if count == 0:
            raise ValueError("SNR 统计范围不能为空")
        ps = float(np.mean(np.abs(self.signal[selected]) ** 2))
        pn = float(np.mean(np.abs(self.noise[selected]) ** 2))
        variance = np.broadcast_to(self.expected_noise_power, self.signal.shape)
        expected = float(np.mean(variance[selected]))

        def ratio(signal_power, noise_power):
            return (
                None
                if signal_power == noise_power == 0
                else float(snr_db(signal_power, noise_power))
            )

        return SNRReport(
            self.stage,
            scope,
            count,
            self.power_unit,
            ps,
            expected,
            pn,
            ratio(ps, expected),
            ratio(ps, pn) if count > 1 else None,
        )


@dataclass(frozen=True, slots=True)
class PDReceiveWindow:
    """PD 原始接收窗口及其时间元数据。

    `rx_baseband` 的 shape 为 `(n_pulses, n_fast_samples)`，配置 ULA 后
    在最前增加接收通道轴。仍是脉压前 IQ，时间轴为所有通道共享的二维网格。
    """

    fast_times_s: np.ndarray
    sweep_start_times_s: np.ndarray
    absolute_times_s: np.ndarray
    rx_baseband: np.ndarray
    components: SignalComponents | None = None
    noise_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FMCWReceiveWindow:
    """FMCW 原始基带和 IF；配置 ULA 后数据增加首位通道轴，时间网格不变。"""

    fast_times_s: np.ndarray
    chirp_start_times_s: np.ndarray
    absolute_times_s: np.ndarray
    rx_baseband: np.ndarray
    dechirped_if: np.ndarray
    components: SignalComponents | None = None
    if_components: SignalComponents | None = None
    noise_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BartlettResult:
    """一维 Bartlett 功率谱；角度单位度，power 为线性功率而非 dB。

    scan_angles_deg 和 power 同为 (A,)；n_snapshots 记录实际使用的快拍数。
    phase_convention 记录空间相位约定，功率单位继承输入 |IQ|² 的单位。
    零输入得到全零谱；本对象不从纯噪声中强行报告目标角度。
    """

    scan_angles_deg: np.ndarray
    power: np.ndarray
    n_snapshots: int
    phase_convention: str
    method: str = "bartlett"
    statistic: str = "power"
    estimated_angles_deg: np.ndarray | None = None
    snapshot_scope: str | None = None
    spatial_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AngleMapResult:
    """二维角度谱：power[E,A]，候选 estimated_directions_deg[K,2]=(方位,俯仰)。

    扫描轴与候选单位均为度；功率谱和 MUSIC 伪谱由 statistic 区分。候选成对
    保存，不能把方位峰与俯仰峰独立配对。空间坐标与半空间先验记录在元数据。
    """

    azimuth_scan_deg: np.ndarray
    elevation_scan_deg: np.ndarray
    power: np.ndarray
    n_snapshots: int
    phase_convention: str
    method: str
    statistic: str
    estimated_directions_deg: np.ndarray
    snapshot_scope: str | None = None
    spatial_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """在插件边界核对网格、统计量和候选，不允许写入共享谱数组。"""
        from .data import readonly

        az, el, power, directions = (
            np.asarray(v, float)
            for v in (
                self.azimuth_scan_deg,
                self.elevation_scan_deg,
                self.power,
                self.estimated_directions_deg,
            )
        )
        if (
            az.ndim != 1
            or el.ndim != 1
            or min(az.size, el.size) < 2
            or np.any(np.diff(az) <= 0)
            or np.any(np.diff(el) <= 0)
            or np.any(abs(az) > 180)
            or np.any(abs(el) >= 90)
        ):
            raise ValueError("二维谱需要递增的合法方位轴与俯仰轴")
        if (
            power.shape != (len(el), len(az))
            or np.any(power < 0)
            or directions.ndim != 2
            or directions.shape[1] != 2
            or any(not np.isfinite(v).all() for v in (az, el, power, directions))
        ):
            raise ValueError("二维谱必须为有限非负 (E,A)，候选必须为有限 (K,2)")
        if directions.size and (
            np.any(directions[:, 0] < az[0])
            or np.any(directions[:, 0] > az[-1])
            or np.any(directions[:, 1] < el[0])
            or np.any(directions[:, 1] > el[-1])
        ):
            raise ValueError("二维候选超出声明的扫描范围")
        if (
            isinstance(self.n_snapshots, bool)
            or not isinstance(self.n_snapshots, (int, np.integer))
            or self.n_snapshots < 1
            or self.phase_convention not in {"receive", "conjugated"}
            or self.statistic not in {"power", "pseudospectrum"}
            or not isinstance(self.method, str)
            or not self.method
        ):
            raise ValueError("二维角度结果的快拍、相位、方法或统计量无效")
        object.__setattr__(self, "n_snapshots", int(self.n_snapshots))
        for name, value in zip(
            ("azimuth_scan_deg", "elevation_scan_deg", "power", "estimated_directions_deg"),
            (az, el, power, directions),
            strict=True,
        ):
            object.__setattr__(self, name, readonly(value))


@dataclass(frozen=True, slots=True)
class RDMResult:
    """距离-速度图；data 为 (D, R)，配置阵列后为 (M, D, R)。"""

    data: np.ndarray
    range_axis_m: np.ndarray
    velocity_axis_mps: np.ndarray | None
    doppler_axis_hz: np.ndarray | None = None

    @property
    def power_db(self) -> np.ndarray:
        """返回以最大功率归一化的 dB 图，便于绘图和检测。"""
        power = np.abs(self.data) ** 2
        peak = max(float(np.max(power)), np.finfo(np.float64).tiny)
        return 10.0 * np.log10(np.maximum(power, np.finfo(np.float64).tiny) / peak)


@dataclass(frozen=True, slots=True)
class CFARResult:
    """二维 CA-CFAR 的检测掩码和估计阈值。"""

    detections: np.ndarray
    threshold_power: np.ndarray
    statistic_power: np.ndarray | None = None
    background_power: np.ndarray | None = None
    background_model: str | None = None
    metadata: Any = None


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """PD/FMCW 共用的仿真结果协议。

    不同处理阶段使用不同字段，避免把原始复基带、FMCW IF 和 RDM 混称为
    “IQ”。未产生的阶段保持为 `None`。
    metadata 的 iq_unit 标记原始 IQ 是归一化量还是 √W；脉压与 FFT
    含各自的滤波器增益，不能把相对峰值 RDM 色标当作输入端绝对功率。
    配置 ULA 后各级数据为三维，首位通道轴保持至 RDM。metadata 中的
    spatial_phase_conventions 记录各级测角所需的相位方向。
    frontend_captures 保存可独立续算的观测边界、发射参考与下游块前状态。
    """

    mode: str
    backend: str
    fast_times_s: np.ndarray
    slow_times_s: np.ndarray
    rx_baseband: np.ndarray | None = None
    dechirped_if: np.ndarray | None = None
    range_compressed: np.ndarray | None = None
    rdm: RDMResult | None = None
    metadata: dict[str, Any] | None = None
    components: dict[str, SignalComponents] = field(default_factory=dict)
    snr_reports: dict[str, SNRReport] = field(default_factory=dict)
    input_fast_times_s: np.ndarray | None = None
    range_profiles: Any = None
    range_fft: np.ndarray | None = None
    evaluation: dict[str, Any] = field(default_factory=dict)
    frontend_checkpoints: Any = field(default_factory=dict)
    frontend_captures: Any = field(default_factory=dict)

    @property
    def signal(self) -> np.ndarray | None:
        """原始接收级无噪声回波；retain_components=False 时为 None。"""
        part = self.components.get("rx_baseband")
        return None if part is None else part.signal

    @property
    def noise(self) -> np.ndarray | None:
        """原始接收级本次噪声实现；retain_components=False 时为 None。"""
        part = self.components.get("rx_baseband")
        return None if part is None else part.noise

    @property
    def received(self) -> np.ndarray | None:
        """原始接收级 signal+noise，与兼容字段 rx_baseband 引用同一数组。"""
        return self.rx_baseband
