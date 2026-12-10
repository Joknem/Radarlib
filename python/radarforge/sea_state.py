"""单一传播方向的深水 JONSWAP 波场与给定位移 RAO 的线性六自由度响应。"""

from dataclasses import dataclass, field
from functools import cached_property
from importlib.resources import files

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation

from .data import readonly
from .geometry import LinearTrajectory


@dataclass(frozen=True, eq=False)
class JonswapSea:
    """Hs 为谱有效波高，Tp 为本征谱峰周期。方向为世界系 +x 朝 +y 的传播去向。"""

    significant_height_m: float
    peak_period_s: float
    propagation_deg: float
    seed: int = 0
    gamma: float = 3.3
    components: int = 128
    frequency_hz: np.ndarray = field(init=False, repr=False)
    amplitude_m: np.ndarray = field(init=False, repr=False)
    phase_rad: np.ndarray = field(init=False, repr=False)
    wave_number_rad_m: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        values = (self.significant_height_m, self.peak_period_s, self.propagation_deg, self.gamma)
        if not np.isfinite(values).all() or self.significant_height_m < 0:
            raise ValueError("Hs 必须非负，海况参数必须有限")
        if self.peak_period_s <= 0 or self.gamma < 1:
            raise ValueError("Tp 必须为正，峰升因子必须至少为 1")
        for value, minimum in ((self.components, 8), (self.seed, 0)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError("components 至少为 8，seed 为非负整数")
        # 对数频格覆盖 0.35–4 倍谱峰频率，按各频格的实际宽度积分。
        edges = np.geomspace(0.35, 4.0, self.components + 1) / self.peak_period_s
        freq = np.sqrt(edges[:-1] * edges[1:])
        ratio = freq * self.peak_period_s
        sigma = np.where(ratio <= 1, 0.07, 0.09)
        peak = np.exp(-0.5 * ((ratio - 1) / sigma) ** 2)
        masses = ratio**-5 * np.exp(-1.25 * ratio**-4) * self.gamma**peak * np.diff(edges)
        amplitudes = self.significant_height_m / 4 * np.sqrt(2 * masses / masses.sum())
        rng = np.random.default_rng(self.seed)
        for key, array in (
            ("frequency_hz", freq),
            ("amplitude_m", amplitudes),
            ("phase_rad", rng.uniform(0, 2 * np.pi, self.components)),
            ("wave_number_rad_m", (2 * np.pi * freq) ** 2 / 9.80665),
        ):
            object.__setattr__(self, key, readonly(array))

    @property
    def sea_state_code(self):
        """按 Hs 对照 WMO 3700 指导波高；边界值归较低等级。"""
        bounds = [0, 0.1, 0.5, 1.25, 2.5, 4, 6, 9, 14]
        return int(np.searchsorted(bounds, self.significant_height_m, side="left"))

    @cached_property
    def direction_xy(self):
        angle = np.deg2rad(self.propagation_deg)
        return readonly([np.cos(angle), np.sin(angle)])

    def elevation(self, times_s, x_m=0.0, y_m=0.0):
        """广播时刻和世界平面坐标，返回相对静水面的海面高度（m）。"""
        t, x, y = np.broadcast_arrays(times_s, x_m, y_m)
        along = self.direction_xy[0] * x + self.direction_xy[1] * y
        return _harmonics(
            t,
            2 * np.pi * self.frequency_hz,
            self.phase_rad,
            self.amplitude_m[:, None],
            along,
            self.wave_number_rad_m,
        )[..., 0]


def _harmonics(times, omega, phase, coefficients, along=None, wave_number=None):
    """按绝对时间分块合成，控制快时间网格上的临时内存。"""
    t = np.asarray(times, dtype=float)
    if not np.isfinite(t).all() or (along is not None and not np.isfinite(along).all()):
        raise ValueError("采样时间与坐标必须有限")
    flat = t.ravel()
    result = np.empty((flat.size, coefficients.shape[1]))
    step = max(1, 131072 // len(omega))
    for start in range(0, flat.size, step):
        part = slice(start, start + step)
        argument = flat[part, None] * omega + phase
        if along is not None:
            argument -= np.ravel(along)[part, None] * wave_number
        result[part] = np.real(np.exp(1j * argument) @ coefficients)
    return result.reshape(t.shape + (coefficients.shape[1],))


@dataclass(frozen=True, eq=False)
class VesselRAO:
    """单一航速、相对浪向工况的复位移响应。列序为纵荡、横荡、垂荡、横摇、纵摇、艏摇。"""

    frequency_hz: np.ndarray
    response: np.ndarray
    speed_mps: float
    relative_wave_deg: float

    def __post_init__(self):
        freq, response = readonly(self.frequency_hz, float), readonly(self.response, complex)
        if freq.ndim != 1 or freq.size < 2 or freq[0] < 0 or not np.all(np.diff(freq) > 0):
            raise ValueError("RAO 需要非负且严格递增的本征频率轴，单位 Hz")
        if response.shape != (freq.size, 6) or not np.isfinite(response).all():
            raise ValueError("RAO 必须为有限的 (频率数, 6) 复数矩阵")
        if (
            not np.isfinite(freq).all()
            or not np.isfinite([self.speed_mps, self.relative_wave_deg]).all()
            or self.speed_mps < 0
        ):
            raise ValueError("频率、航速与相对浪向必须有限，航速必须非负")
        object.__setattr__(self, "frequency_hz", freq)
        object.__setattr__(self, "response", response)

    @classmethod
    def from_preset(cls, preset, *, speed_mps, relative_wave_deg):
        """取公开 MSS 船型的响应，按航速与周期浪向在复平面插值。"""
        if preset not in ("s175_capytaine", "supply_capytaine", "s175_shipx"):
            raise ValueError(f"未知的船型 RAO 数据集 {preset!r}")
        if not np.isfinite([speed_mps, relative_wave_deg]).all():
            raise ValueError("航速和相对浪向必须有限")
        resource = files("radarforge").joinpath("vessel_data", f"{preset}.npz")
        with resource.open("rb") as stream, np.load(stream, allow_pickle=False) as table:
            speeds = table["speed_mps"]
            if not speeds[0] <= speed_mps <= speeds[-1]:
                raise ValueError(f"{preset} 的航速范围是 {speeds[0]:g} 到 {speeds[-1]:g} m/s")
            angles = np.append(table["relative_wave_deg"], 360.0)
            values = table["response"]
            periodic = np.concatenate([values, values[:, :1]], axis=1)
            interpolate = RegularGridInterpolator((speeds, angles), periodic)
            response = interpolate([[speed_mps, relative_wave_deg % 360]])[0]
            return cls(table["frequency_hz"], response, speed_mps, relative_wave_deg)

    def sample(self, frequency_hz):
        """按实部和虚部线性插值，表格须覆盖模拟频带。"""
        f = np.asarray(frequency_hz, dtype=float)
        if (
            not np.isfinite(f).all()
            or np.any(f < self.frequency_hz[0])
            or np.any(f > self.frequency_hz[-1])
        ):
            raise ValueError("RAO 表缺少请求频率的覆盖")
        return np.stack([np.interp(f, self.frequency_hz, col) for col in self.response.T], axis=-1)


@dataclass(frozen=True, eq=False)
class WaveDrivenMotion:
    """匀速航行叠加同一海面的六自由度响应，用于 RigidScatterer 的共享运动。"""

    sea: JonswapSea
    rao: VesselRAO
    initial_position_m: tuple[float, float, float]
    heading_deg: float
    encounter_omega_rad_s: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        diff = (
            self.sea.propagation_deg - self.heading_deg - self.rao.relative_wave_deg + 180
        ) % 360 - 180
        if not np.isfinite(diff) or abs(diff) > 1e-7:
            raise ValueError("RAO 表的相对波传播方向与海况、航向不符")
        yaw = np.deg2rad(self.heading_deg)
        velocity = self.rao.speed_mps * np.array([np.cos(yaw), np.sin(yaw), 0])
        track = LinearTrajectory(self.initial_position_m, velocity)
        object.__setattr__(self, "initial_position_m", track.position_m)
        object.__setattr__(self, "_track", track)
        object.__setattr__(self, "_heading", Rotation.from_euler("z", yaw))
        k = self.sea.wave_number_rad_m
        direction = self.sea.direction_xy
        omega_e = 2 * np.pi * self.sea.frequency_hz - k * (velocity[:2] @ direction)
        phase = self.sea.phase_rad - k * (np.array(track.position_m[:2]) @ direction)
        coefficients = self.sea.amplitude_m[:, None] * self.rao.sample(self.sea.frequency_hz)
        object.__setattr__(self, "encounter_omega_rad_s", readonly(omega_e))
        object.__setattr__(self, "_phase", readonly(phase))
        object.__setattr__(self, "_coefficients", readonly(coefficients))

    def states(self, times_s):
        """返回 (...,6) 船体系波致位移（m）和转角（rad），不含平均航行。"""
        return _harmonics(times_s, self.encounter_omega_rad_s, self._phase, self._coefficients)

    def point(self, local_m, times_s):
        """返回体固定点在各绝对时刻的世界位置，末轴为 xyz（m）。"""
        local = np.asarray(local_m, dtype=float)
        if local.shape != (3,) or not np.isfinite(local).all():
            raise ValueError("局部位置必须是有限三维坐标")
        state = self.states(times_s)
        offsets = state[..., :3] @ self._heading.as_matrix().T
        center = self._track.position(times_s) + offsets
        if not state.size:
            return center
        angles = state[..., 3:][..., ::-1].reshape(-1, 3).copy()
        angles[:, 0] += np.deg2rad(self.heading_deg)
        rotated = Rotation.from_euler("ZYX", angles).apply(local)
        return center + rotated.reshape(center.shape)
