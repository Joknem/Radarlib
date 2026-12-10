"""三维几何与刚体运动参考模型，采用右手系 x 前、y 左、z 上。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from .data import readonly
from .power import SPEED_OF_LIGHT_MPS


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} 必须是三个有限值")
    return tuple(float(v) for v in result)


@dataclass(frozen=True, slots=True)
class LinearTrajectory:
    """笛卡尔平移轨迹，位置 m、速度 m/s、恒加速度 m/s²，时间 s。"""

    position_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    acceleration_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        """冻结物理向量，拒绝非有限参数。"""
        for name in ("position_m", "velocity_mps", "acceleration_mps2"):
            object.__setattr__(self, name, _vector(getattr(self, name), name))

    def position(self, times_s):
        """返回 (*时间维度,3) 世界坐标；不按帧重置时间。"""
        t = np.asarray(times_s, dtype=float)[..., None]
        return (
            np.asarray(self.position_m)
            + t * np.asarray(self.velocity_mps)
            + 0.5 * t * t * np.asarray(self.acceleration_mps2)
        )

    def velocity(self, times_s):
        """返回世界坐标速度。"""
        return np.asarray(self.velocity_mps) + np.asarray(times_s)[..., None] * np.asarray(
            self.acceleration_mps2
        )


@dataclass(frozen=True, slots=True)
class RigidMotion:
    """六自由度刚体：平移加单位四元数初姿态和恒定体坐标角速度。

    quaternion_xyzw 采用 SciPy 的 x,y,z,w 顺序。旋转为 R0 exp([ω_body]t)，
    角速度单位 rad/s；不是将三个 Euler 角分别线性增加。
    """

    trajectory: LinearTrajectory = field(default_factory=lambda: LinearTrajectory((0.0, 0.0, 0.0)))
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    angular_velocity_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        """四元数必须已经归一化，避免静默修正错误姿态。"""
        q = np.asarray(self.quaternion_xyzw, dtype=float)
        if (
            q.shape != (4,)
            or not np.isfinite(q).all()
            or not np.isclose(np.linalg.norm(q), 1, rtol=1e-10, atol=1e-12)
        ):
            raise ValueError("初姿态必须是单位 xyzw 四元数")
        object.__setattr__(self, "quaternion_xyzw", tuple(q))
        object.__setattr__(
            self, "angular_velocity_rad_s", _vector(self.angular_velocity_rad_s, "角速度")
        )

    def rotation(self, times_s):
        """返回 (*时间维度,3,3) 从刚体坐标到世界坐标的旋转矩阵。"""
        times = np.asarray(times_s, dtype=float)
        increments = Rotation.from_rotvec(
            times.reshape(-1, 1) * np.asarray(self.angular_velocity_rad_s)
        )
        matrices = (Rotation.from_quat(self.quaternion_xyzw) * increments).as_matrix()
        return matrices.reshape((*times.shape, 3, 3))

    def point(self, local_m, times_s):
        """将一个局部散射点变换到各绝对时刻的世界位置。"""
        return self.trajectory.position(times_s) + np.einsum(
            "...ij,j->...i", self.rotation(times_s), np.asarray(local_m)
        )

    def point_velocity(self, local_m, times_s):
        """平移速度加旋转速度 R(ω×r)。"""
        rotation_term = np.cross(self.angular_velocity_rad_s, local_m)
        return self.trajectory.velocity(times_s) + np.einsum(
            "...ij,j->...i", self.rotation(times_s), rotation_term
        )


@dataclass(frozen=True, slots=True)
class PointScatterer:
    """具有三维轨迹的单个复散射点；功率模式要求 RCS 与单位模散射相位。"""

    trajectory: LinearTrajectory
    complex_scattering: complex = 1 + 0j
    rcs_m2: float | None = None

    def __post_init__(self):
        """检查复散射与平方米单位 RCS。"""
        if not np.isfinite(self.complex_scattering):
            raise ValueError("散射系数必须有限")
        if self.rcs_m2 is not None and (not np.isfinite(self.rcs_m2) or self.rcs_m2 < 0):
            raise ValueError("RCS 必须非负有限")

    def position(self, times_s):
        """按绝对时间评价目标位置。"""
        return self.trajectory.position(times_s)


class _BodyPointMotion(Protocol):
    def point(self, local_m, times_s):
        """将局部点变换到各绝对时刻的世界坐标。"""
        ...


@dataclass(frozen=True, slots=True)
class RigidScatterer:
    """刚体上的固定局部散射点，与其他点共享同一位姿运动模型。"""

    motion: _BodyPointMotion
    local_m: tuple[float, float, float]
    complex_scattering: complex = 1 + 0j
    rcs_m2: float | None = None

    def __post_init__(self):
        """局部坐标和散射参数使用与单点一致的约束。"""
        object.__setattr__(self, "local_m", _vector(self.local_m, "local_m"))
        PointScatterer(LinearTrajectory((0.0, 0.0, 0.0)), self.complex_scattering, self.rcs_m2)

    def position(self, times_s):
        """返回旋转和平移后的散射位置。"""
        return self.motion.point(self.local_m, times_s)


@dataclass(frozen=True, slots=True)
class GeometricScene:
    """三维场景只保存散射体，不保存 DSP 或仿真后端。"""

    scatterers: tuple[PointScatterer | RigidScatterer, ...]

    def __post_init__(self):
        """接受可评价位置的散射体，明确复散射与 RCS 字段。"""
        scatterers = tuple(self.scatterers)
        if not all(
            callable(getattr(s, "position", None))
            and hasattr(s, "complex_scattering")
            and hasattr(s, "rcs_m2")
            for s in scatterers
        ):
            raise TypeError("散射体必须实现 position 并声明 complex_scattering/rcs_m2")
        object.__setattr__(self, "scatterers", scatterers)


@dataclass(frozen=True, slots=True)
class ArrayGeometry:
    """任意三维接收阵元局部坐标；方向图使用可选余弦功率模型。"""

    positions_m: np.ndarray
    cosine_exponent: float = 0.0
    boresight: tuple[float, float, float] = (1.0, 0.0, 0.0)

    def __post_init__(self):
        """检查阵元坐标和单位波束轴，指数零表示各向同性。"""
        positions = np.asarray(self.positions_m, dtype=float)
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or not positions.shape[0]
            or not np.isfinite(positions).all()
        ):
            raise ValueError("阵元坐标必须为非空有限 (M,3)")
        if not np.isfinite(self.cosine_exponent) or self.cosine_exponent < 0:
            raise ValueError("方向图指数必须非负有限")
        direction = _vector(self.boresight, "boresight")
        if not np.isclose(np.linalg.norm(direction), 1):
            raise ValueError("boresight 必须为单位方向")
        object.__setattr__(self, "positions_m", readonly(positions))
        object.__setattr__(self, "boresight", direction)

    @classmethod
    def ula(cls, n_elements, spacing_m):
        """沿 +y 生成线阵。"""
        from .arrays import UniformLinearArray

        return cls(UniformLinearArray(n_elements, spacing_m).positions_m)

    @classmethod
    def planar(cls, ny, nz, spacing_y_m, spacing_z_m):
        """生成 yz 平面阵列，通道按 y 后 z 排序。"""
        if (
            any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in (ny, nz))
            or min(spacing_y_m, spacing_z_m) <= 0
        ):
            raise ValueError("平面阵列尺寸与间距必须为正")
        y, z = np.meshgrid(np.arange(ny) * spacing_y_m, np.arange(nz) * spacing_z_m, indexing="ij")
        return cls(np.column_stack([np.zeros(y.size), y.ravel(), z.ravel()]))

    def steering_vector(self, azimuth_deg, fc_hz, *, elevation_deg=0.0, phase_convention="receive"):
        """远场导向响应，方位从 +x 朝 +y，俯仰朝 +z；只包含接收路径差。"""
        az, el = np.broadcast_arrays(np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg))
        if (
            not np.isfinite(az).all()
            or not np.isfinite(el).all()
            or np.any(abs(el) > np.pi / 2)
            or not np.isfinite(fc_hz)
            or fc_hz <= 0
            or phase_convention not in {"receive", "conjugated"}
        ):
            raise ValueError("角度、载频或相位约定不合法")
        directions = np.stack(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1
        )
        phase = (
            2
            * np.pi
            * fc_hz
            / SPEED_OF_LIGHT_MPS
            * np.einsum("mj,...j->m...", self.positions_m, directions)
        )
        return np.exp((1 if phase_convention == "receive" else -1) * 1j * phase)


@dataclass(frozen=True, slots=True)
class PathSolution:
    """散射和发射时刻、收发路径长度的完整参考解。"""

    transmit_times_s: np.ndarray
    scatter_times_s: np.ndarray
    tx_range_m: np.ndarray
    rx_range_m: np.ndarray


def solve_path(times_s, scatterer, platform, tx_local_m, rx_local_m, *, retarded=False):
    """求 Tx→散射点→Rx 路径；可选固定点迭代的迟滞时间模型。

    接收时刻已知。先求散射时刻，再求运动发射机的发射时刻；收敛失败
    明确报错。默认在接收时刻评价几何，保留近似模型的可解释基准。
    """
    times = np.asarray(times_s, dtype=float)
    receiver = platform.point(rx_local_m, times)
    scatter_times = times.copy()
    if retarded:
        # 逐采样点冻结已收敛解，避免同块其他点的迭代次数改变该点最后几位相位。
        converged = np.zeros(times.shape, bool)
        for _ in range(32):
            updated = (
                times
                - np.linalg.norm(scatterer.position(scatter_times) - receiver, axis=-1)
                / SPEED_OF_LIGHT_MPS
            )
            newly_converged = abs(updated - scatter_times) < 1e-14
            scatter_times = np.where(converged, scatter_times, updated)
            converged |= newly_converged
            if converged.all():
                break
        else:
            raise ValueError("散射迟滞时间未收敛，检查速度与时钟")
    position = scatterer.position(scatter_times)
    rx_range = np.linalg.norm(position - receiver, axis=-1)
    emission = scatter_times.copy()
    if retarded:
        converged = np.zeros(times.shape, bool)
        for _ in range(32):
            updated = (
                scatter_times
                - np.linalg.norm(position - platform.point(tx_local_m, emission), axis=-1)
                / SPEED_OF_LIGHT_MPS
            )
            newly_converged = abs(updated - emission) < 1e-14
            emission = np.where(converged, emission, updated)
            converged |= newly_converged
            if converged.all():
                break
        else:
            raise ValueError("发射迟滞时间未收敛")
    tx_range = np.linalg.norm(
        position - platform.point(tx_local_m, emission if retarded else times), axis=-1
    )
    if np.any(tx_range <= 0) or np.any(rx_range <= 0) or not np.isfinite(tx_range + rx_range).all():
        raise ValueError("散射点不能与收发天线重合，路径必须有限")
    if not retarded:
        emission = times - (tx_range + rx_range) / SPEED_OF_LIGHT_MPS
    return PathSolution(emission, scatter_times, tx_range, rx_range)


def geometric_echo(
    waveform,
    scene,
    times_s,
    fc_hz,
    rx_array,
    *,
    platform=None,
    tx_local_m=(0.0, 0.0, 0.0),
    link_budget=None,
    model="wideband",
):
    """按逐收发路径相干叠加，返回 (M,*时间维度) 复包络。

    wideband 使用每条路径的包络时延；retarded 同时求运动迟滞时间。
    narrowband 使用参考点包络时延和远场平面空间相位，供近似误差比较。
    雷达方程使用 sqrt(Rtx*Rrx) 等效距离，保留 Rtx² Rrx² 功率衰减。
    """
    platform = platform or RigidMotion()
    times = np.asarray(times_s, dtype=float)
    if (
        not np.isfinite(times).all()
        or not np.isfinite(fc_hz)
        or fc_hz <= 0
        or model not in {"wideband", "retarded", "narrowband"}
    ):
        raise ValueError("时间、载频或几何模型无效")
    total = np.zeros((len(rx_array.positions_m), *times.shape), complex)
    for scatterer in scene.scatterers:
        if link_budget is not None and (
            scatterer.rcs_m2 is None or not np.isclose(abs(scatterer.complex_scattering), 1)
        ):
            raise ValueError("几何功率模式要求 RCS 与单位模散射相位")
        for channel, receiver in enumerate(rx_array.positions_m):
            path = solve_path(
                times, scatterer, platform, tx_local_m, receiver, retarded=model == "retarded"
            )
            length = path.tx_range_m + path.rx_range_m
            emission = path.transmit_times_s
            if model == "narrowband":
                origin = platform.trajectory.position(times)
                direction = scatterer.position(times) - origin
                distance = np.linalg.norm(direction, axis=-1)
                unit = direction / distance[..., None]
                offsets = (
                    platform.point(receiver, times)
                    - origin
                    + platform.point(tx_local_m, times)
                    - origin
                )
                length = 2 * distance - np.sum(unit * offsets, axis=-1)
                emission = times - 2 * distance / SPEED_OF_LIGHT_MPS
            response = (
                scatterer.complex_scattering
                * waveform.evaluate(emission)
                * np.exp(-2j * np.pi * fc_hz * length / SPEED_OF_LIGHT_MPS)
            )
            if link_budget is not None:
                response *= np.sqrt(
                    link_budget.received_power_w(
                        np.sqrt(path.tx_range_m * path.rx_range_m), scatterer.rcs_m2, fc_hz
                    )
                )
            if rx_array.cosine_exponent:
                direction = scatterer.position(path.scatter_times_s) - platform.point(
                    receiver, times
                )
                direction /= np.linalg.norm(direction, axis=-1)[..., None]
                bore = np.einsum("...ij,j->...i", platform.rotation(times), rx_array.boresight)
                response *= np.maximum(np.sum(direction * bore, axis=-1), 0) ** (
                    rx_array.cosine_exponent / 2
                )
            total[channel] += response
    return total
