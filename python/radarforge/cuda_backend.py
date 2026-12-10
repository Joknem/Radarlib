"""CuPy/CUDA 与 NumPy 矩阵后端。

本模块只负责数值数组的设备选择和矩阵运算，不负责场景、文件或检测流程。
``CudaComputeBackend`` 在显式请求 ``cuda`` 时严格报错；``auto`` 会记录
CuPy/驱动不可用的原因并回到 NumPy。这样仿真、回放和未来实测输入共享同一
处理器，而执行设备属于可替换的数值实现。
"""

from __future__ import annotations

import importlib
import time
from typing import Any

import numpy as np


class CudaUnavailable(RuntimeError):
    """CUDA/CuPy 或可用设备不可用。"""


def compare_backend_arrays(reference, accelerated) -> dict[str, float | int]:
    """比较两个复数数组的幅度、相对误差和相位误差。

    ``reference`` 通常是 NumPy ``complex128`` 结果，``accelerated`` 可以是
    CuPy 数组或已经下载到主机的数组。相位误差只在参考幅度大于数值下限的
    样本上统计，避免零点的相位没有物理意义。
    """

    def as_numpy(value):
        """兼容 CuPy 的 ``get``，同时不把 CuPy 作为核心导入依赖。"""

        if hasattr(value, "get"):
            value = value.get()
        return np.asarray(value, dtype=np.complex128)

    ref = as_numpy(reference)
    got = as_numpy(accelerated)
    if ref.shape != got.shape:
        raise ValueError("后端对照数组必须同形")
    delta = got - ref
    scale = np.maximum(abs(ref), np.finfo(float).tiny)
    active = abs(ref) > 100 * np.finfo(float).eps
    phase = np.angle(got * ref.conj())
    return {
        "sample_count": int(ref.size),
        "active_phase_samples": int(np.count_nonzero(active)),
        "max_abs_error": float(np.max(abs(delta))) if delta.size else 0.0,
        "rmse_abs_error": float(np.sqrt(np.mean(abs(delta) ** 2))) if delta.size else 0.0,
        "max_relative_error": float(np.max(abs(delta) / scale)) if delta.size else 0.0,
        "max_phase_error_rad": float(np.max(abs(phase[active]))) if np.any(active) else 0.0,
    }


class CudaComputeBackend:
    """统一的 CPU/CUDA 数组后端，支持复数矩阵、FFT 和实际计时。

    参数
    ------
    requested:
        ``reference``/``cpu`` 使用 NumPy，``cuda`` 严格要求 CuPy 与设备，
        ``auto`` 优先尝试 CUDA，失败时回到 NumPy。
    precision:
        ``accurate`` 使用 ``complex128``，``balanced`` 使用 ``complex64``。
        GPU 结果仍会下载为 ``complex128`` 交给现有结果协议保存。
    device:
        CUDA 设备序号；不提供时使用 0。
    """

    def __init__(
        self, requested: str = "auto", *, precision: str = "accurate", device: int | None = None
    ):
        """选择设备并初始化计时；初始化失败原因始终保留在 ``fallbacks``。"""

        if requested not in {"auto", "reference", "cpu", "cuda"}:
            raise ValueError("matrix backend 必须为 auto、reference、cpu 或 cuda")
        if precision not in {"accurate", "balanced"}:
            raise ValueError("matrix precision 必须为 accurate 或 balanced")
        if device is not None and (
            isinstance(device, bool) or not isinstance(device, int) or device < 0
        ):
            raise ValueError("CUDA device 必须为非负整数")
        self.requested = requested
        self.precision = precision
        self.device_index = device
        self.cp = None
        self.xp = np
        self.actual = "numpy-reference"
        self.fallbacks: list[str] = []
        self.timings = {
            "initialize_s": 0.0,
            "upload_s": 0.0,
            "compute_s": 0.0,
            "download_s": 0.0,
        }
        self.device_info: dict[str, Any] | None = None
        start = time.perf_counter()
        if requested in {"auto", "cuda"}:
            try:
                self._initialize_cuda()
            except Exception as exc:
                message = f"cuda: {type(exc).__name__}: {exc}"
                if requested == "cuda":
                    raise CudaUnavailable(f"请求 CUDA 后端失败：{exc}") from exc
                self.fallbacks.append(message)
        self.timings["initialize_s"] = time.perf_counter() - start

    @property
    def accelerated(self) -> bool:
        """是否正在使用 CUDA 数组。"""

        return self.actual == "cuda-cupy"

    @property
    def complex_dtype(self):
        """返回当前设备计算使用的复数 dtype。"""

        return np.complex128 if self.precision == "accurate" else np.complex64

    def _initialize_cuda(self):
        """加载 CuPy、绑定设备并取得可序列化的设备描述。"""

        cp = importlib.import_module("cupy")
        count = int(cp.cuda.runtime.getDeviceCount())
        index = 0 if self.device_index is None else self.device_index
        if count <= 0:
            raise CudaUnavailable("没有可用的 CUDA 设备")
        if index >= count:
            raise CudaUnavailable(f"CUDA device={index} 超出设备数量 {count}")
        cp.cuda.Device(index).use()
        properties = cp.cuda.runtime.getDeviceProperties(index)
        self.cp = cp
        self.xp = cp
        self.actual = "cuda-cupy"
        self.device_info = {
            "index": index,
            "name": self._decode_property(properties.get("name")),
            "total_memory_bytes": int(properties.get("totalGlobalMem", 0)),
            "compute_capability": f"{properties.get('major', '?')}.{properties.get('minor', '?')}",
            "cupy_version": getattr(cp, "__version__", None),
        }

    @staticmethod
    def _decode_property(value):
        """把不同 CuPy 版本返回的 bytes/字符串统一为 JSON 字符串。"""

        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return None if value is None else str(value)

    def synchronize(self):
        """等待 CUDA 队列完成；CPU 后端无需操作。"""

        if self.accelerated:
            self.cp.cuda.Stream.null.synchronize()

    def asarray(self, value, *, dtype=None):
        """按当前后端创建数组；不改变调用者持有的 NumPy 数组。"""

        return self.xp.asarray(value, dtype=dtype)

    def to_cpu(self, value):
        """将设备数组同步下载并返回 NumPy 数组。"""

        if self.accelerated:
            self.synchronize()
            start = time.perf_counter()
            result = self.cp.asnumpy(value)
            self.timings["download_s"] += time.perf_counter() - start
            return np.asarray(result)
        return np.asarray(value)

    def _phase_for_precision(self, phases):
        """先在主机约化大相位，再按 balanced/accurate 转换 dtype。"""

        values = np.asarray(phases, dtype=np.float64)
        if self.precision == "balanced":
            values = np.remainder(values + np.pi, 2 * np.pi) - np.pi
            return values.astype(np.float32)
        return values

    def accumulate_paths(self, envelopes, phases):
        """计算 ``sum(envelope * exp(j*phase), axis=target)``。"""

        envelope = np.asarray(envelopes, dtype=np.complex128)
        phase = np.asarray(phases, dtype=np.float64)
        if envelope.ndim != 2 or phase.shape != envelope.shape or not envelope.shape[1]:
            raise ValueError("包络和相位必须为同形的 [target,sample] 非空数组")
        if not np.isfinite(envelope).all() or not np.isfinite(phase).all():
            raise ValueError("包络和相位必须有限")
        if not self.accelerated:
            return np.sum(envelope * np.exp(1j * phase), axis=0)
        start = time.perf_counter()
        e = self.xp.asarray(envelope, dtype=self.complex_dtype)
        p = self.xp.asarray(
            self._phase_for_precision(phase),
            dtype=self.xp.float64 if self.precision == "accurate" else self.xp.float32,
        )
        self.timings["upload_s"] += time.perf_counter() - start
        self.synchronize()
        start = time.perf_counter()
        result = self.xp.sum(e * self.xp.exp(1j * p), axis=0)
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(result).astype(np.complex128, copy=False)

    def covariance(
        self,
        snapshots,
        *,
        diagonal_loading: float = 0.0,
        forward_backward: bool = False,
        smoothing_elements: int | None = None,
    ):
        """计算 `(M,K)` 快拍的协方差，返回主机 ``complex128`` 矩阵和加载量。"""

        data = np.asarray(snapshots, dtype=np.complex128)
        if data.ndim != 2 or 0 in data.shape or not np.isfinite(data).all():
            raise ValueError("快拍必须是有限非空 (M,K) 复数数组")
        m, k = data.shape
        length = m if smoothing_elements is None else int(smoothing_elements)
        if not 2 <= length <= m:
            raise ValueError("有效子阵长度必须位于 2 到阵元数")
        if not np.isfinite(diagonal_loading) or diagonal_loading < 0:
            raise ValueError("对角加载系数必须非负有限")
        if not self.accelerated:
            matrices = [
                data[start : start + length] @ data[start : start + length].conj().T / k
                for start in range(m - length + 1)
            ]
            matrix = sum(matrices) / len(matrices)
            if forward_backward:
                matrix = (matrix + matrix[::-1, ::-1].conj()) / 2
            loading = float(diagonal_loading * np.trace(matrix).real / length)
            return matrix + loading * np.eye(length), loading
        started = time.perf_counter()
        values = self.xp.asarray(data, dtype=self.complex_dtype)
        if self.accelerated:
            self.timings["upload_s"] += time.perf_counter() - started
        self.synchronize()
        started = time.perf_counter()
        matrix = self.xp.zeros((length, length), dtype=self.complex_dtype)
        for offset in range(m - length + 1):
            window = values[offset : offset + length]
            matrix += window @ window.conj().T / k
        matrix /= m - length + 1
        if forward_backward:
            matrix = (matrix + matrix[::-1, ::-1].conj()) / 2
        loading = float(diagonal_loading * self.to_cpu(self.xp.trace(matrix)).real / length)
        matrix = matrix + loading * self.xp.eye(length, dtype=self.complex_dtype)
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - started
        return self.to_cpu(matrix).astype(np.complex128, copy=False), loading

    def quadratic_form(self, covariance, steering):
        """批量计算 `aᴴ R a`，steering 布局为 `(M,Q)`。"""

        started = time.perf_counter()
        matrix = self.asarray(covariance, dtype=self.complex_dtype)
        vectors = self.asarray(steering, dtype=self.complex_dtype)
        if self.accelerated:
            self.timings["upload_s"] += time.perf_counter() - started
        if (
            matrix.ndim != 2
            or vectors.ndim != 2
            or matrix.shape[0] != matrix.shape[1]
            or vectors.shape[0] != matrix.shape[0]
        ):
            raise ValueError("quadratic_form 的矩阵或导向矢量形状无效")
        self.synchronize()
        start = time.perf_counter()
        values = self.xp.sum(vectors.conj() * (matrix @ vectors), axis=0).real
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(values)

    def solve_quadratic(self, covariance, steering):
        """使用线性求解计算 MVDR 的 `aᴴR⁻¹a`，不显式求逆。"""

        started = time.perf_counter()
        matrix = self.asarray(covariance, dtype=self.complex_dtype)
        vectors = self.asarray(steering, dtype=self.complex_dtype)
        if self.accelerated:
            self.timings["upload_s"] += time.perf_counter() - started
        self.synchronize()
        start = time.perf_counter()
        solved = self.xp.linalg.solve(matrix, vectors)
        values = self.xp.sum(vectors.conj() * solved, axis=0).real
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(values)

    def subspace_power(self, noise_vectors, steering):
        """计算 MUSIC 噪声子空间投影功率，结果回到主机。"""

        started = time.perf_counter()
        noise = self.asarray(noise_vectors, dtype=self.complex_dtype)
        vectors = self.asarray(steering, dtype=self.complex_dtype)
        if self.accelerated:
            self.timings["upload_s"] += time.perf_counter() - started
        self.synchronize()
        start = time.perf_counter()
        values = self.xp.sum(abs(noise.conj().T @ vectors) ** 2, axis=0).real
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(values)

    def eigh(self, matrix):
        """计算 Hermitian 特征分解并返回 NumPy 结果。"""

        started = time.perf_counter()
        values = self.asarray(matrix, dtype=self.complex_dtype)
        if self.accelerated:
            self.timings["upload_s"] += time.perf_counter() - started
        self.synchronize()
        start = time.perf_counter()
        eigenvalues, vectors = self.xp.linalg.eigh(values)
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(eigenvalues), self.to_cpu(vectors)

    def batched_covariance(self, snapshots):
        """批量计算 `(B,M,K) → (B,M,M)` 协方差，用于服务器基准和大规模路径。"""

        data = np.asarray(snapshots, dtype=np.complex128)
        if data.ndim != 3 or 0 in data.shape or not np.isfinite(data).all():
            raise ValueError("批量快拍必须是有限非空 (B,M,K) 数组")
        if not self.accelerated:
            return np.einsum("bmk,bnk->bmn", data, data.conj(), optimize=True) / data.shape[2]
        start = time.perf_counter()
        values = self.xp.asarray(data, dtype=self.complex_dtype)
        self.timings["upload_s"] += time.perf_counter() - start
        self.synchronize()
        start = time.perf_counter()
        output = (
            self.xp.einsum("bmk,bnk->bmn", values, values.conj(), optimize=True) / data.shape[2]
        )
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(output).astype(np.complex128, copy=False)

    def batched_bartlett(self, covariances, steering):
        """批量计算 `(B,M,M)` 协方差与 `(Q,M)` 导向矢量的 Bartlett 谱。"""

        matrices = np.asarray(covariances, dtype=np.complex128)
        vectors = np.asarray(steering, dtype=np.complex128)
        if (
            matrices.ndim != 3
            or matrices.shape[1] != matrices.shape[2]
            or vectors.ndim != 2
            or vectors.shape[1] != matrices.shape[1]
        ):
            raise ValueError("批量 Bartlett 的形状必须为 (B,M,M) 和 (Q,M)")
        if not self.accelerated:
            return np.einsum("qm,bmn,qn->bq", vectors.conj(), matrices, vectors, optimize=True).real
        start = time.perf_counter()
        matrix = self.xp.asarray(matrices, dtype=self.complex_dtype)
        array = self.xp.asarray(vectors, dtype=self.complex_dtype)
        self.timings["upload_s"] += time.perf_counter() - start
        self.synchronize()
        start = time.perf_counter()
        output = self.xp.einsum("qm,bmn,qn->bq", array.conj(), matrix, array, optimize=True).real
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(output)

    def fft(self, values, *, axis: int = -1):
        """执行一维复 FFT，返回主机数组，供端到端基准使用。"""

        data = np.asarray(values, dtype=np.complex128)
        if not self.accelerated:
            return np.fft.fft(data, axis=axis)
        start = time.perf_counter()
        device = self.xp.asarray(data, dtype=self.complex_dtype)
        self.timings["upload_s"] += time.perf_counter() - start
        self.synchronize()
        start = time.perf_counter()
        result = self.xp.fft.fft(device, axis=axis)
        self.synchronize()
        self.timings["compute_s"] += time.perf_counter() - start
        return self.to_cpu(result).astype(np.complex128, copy=False)

    def note_fallback(self, message: str):
        """记录某项算法因能力差异留在 CPU，避免把报告写成全 GPU。"""

        self.fallbacks.append(str(message))

    def report(self, *, include_timings: bool = True) -> dict[str, Any]:
        """返回执行身份；可选附带本次会话的分阶段计时。

        结果协议默认使用 ``include_timings=False``，这样同一输入在回放和
        直连运行时不会因为机器瞬时负载不同而产生非物理差异。性能基准和
        诊断报告则保留完整计时。
        """

        report = {
            "requested": self.requested,
            "actual": self.actual,
            "precision": self.precision,
            "device": self.device_info,
            "fallbacks": list(self.fallbacks),
            "scope": "CuPy 批量矩阵/FFT；结果协议和分支控制在主机",
        }
        if include_timings:
            report["timings"] = dict(self.timings)
        return report
