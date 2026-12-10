"""远场窄带接收阵列：只负责几何和导向矢量，不生成目标信号。"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .power import SPEED_OF_LIGHT_MPS

PhaseConvention = Literal["receive", "conjugated"]


@dataclass(frozen=True, slots=True)
class UniformLinearArray:
    """沿 +y 排列的均匀接收线阵，阵元 0 与单发射机位于原点。

    n_elements 为正整数，spacing_m 为正的米制间距。方位角从 +x 朝 +y
    为正，限制在 [-90, 90] 度且俯仰为零。原始接收响应为
    exp(+j*2π*y*sin(azimuth)/λ)。仅近似接收路径差，不能再乘双程系数 2。
    默认各阵元同增益、无耦合。spacing_m > λ/2 时可能出现栅瓣；本类
    保留这种几何以便实验，不自动消除角度歧义。
    """

    n_elements: int
    spacing_m: float

    def __post_init__(self) -> None:
        """拒绝零阵元、非整数阵元数以及非正或非有限间距。"""
        if (
            isinstance(self.n_elements, (bool, np.bool_))
            or not isinstance(self.n_elements, (int, np.integer))
            or self.n_elements < 1
        ):
            raise ValueError("n_elements 必须是正整数")
        if not np.isfinite(self.spacing_m) or self.spacing_m <= 0:
            raise ValueError("spacing_m 必须是正有限数，单位 m")

    @property
    def positions_m(self) -> np.ndarray:
        """返回独立的 (M, 3) float64 阵元 xyz 坐标，单位 m。"""
        positions = np.zeros((self.n_elements, 3), dtype=np.float64)
        positions[:, 1] = np.arange(self.n_elements) * self.spacing_m
        return positions

    def steering_vector(
        self,
        azimuth_deg: float | np.ndarray,
        fc_hz: float,
        *,
        phase_convention: PhaseConvention = "receive",
    ) -> np.ndarray:
        """返回单位模 complex128 导向矢量，不包含 1/M 归一化。

        标量角度返回 (M,)，非空一维 A 个角度返回 (M, A)。receive 用于
        原始 IQ 和 PD 各级；conjugated 用于 tx*conj(rx) 的 FMCW IF/RDM。
        角度非有限、超出前半空间、载频非正或约定未知时抛出 ValueError。
        """
        angles = np.asarray(azimuth_deg, dtype=np.float64)
        if (
            angles.ndim > 1
            or angles.size == 0
            or not np.all(np.isfinite(angles))
            or np.any(np.abs(angles) > 90)
        ):
            raise ValueError("azimuth_deg 必须是 [-90, 90] 内的有限标量或非空一维数组")
        if not np.isfinite(fc_hz) or fc_hz <= 0:
            raise ValueError("fc_hz 必须是正有限数")
        if phase_convention not in {"receive", "conjugated"}:
            raise ValueError("phase_convention 只支持 receive 或 conjugated")
        sign = 1 if phase_convention == "receive" else -1
        phase = (
            sign
            * 2
            * np.pi
            * fc_hz
            / SPEED_OF_LIGHT_MPS
            * self.positions_m[:, 1, None]
            * np.sin(np.deg2rad(angles.reshape(-1)))[None, :]
        )
        vectors = np.exp(1j * phase)
        return vectors[:, 0] if angles.ndim == 0 else vectors
