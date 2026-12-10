"""逐通道/逐脉冲快时间噪声协方差；按需计算对角线，不分配整块 N×N 矩阵。"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

from .data import readonly


@dataclass(frozen=True, slots=True)
class FastTimeCovariance:
    """线性变换树描述 E[n[i]conj(n[j])]，不包含本次随机噪声实现。

    最后一维是快时间，前缀维可广播到 (channel,pulse)。脉冲之间的独立性
    必须显式声明；本对象不表达跨通道协方差或跨脉冲相关性。
    请用 white() 和实例变换方法构造；每个节点只存权重、父节点和尺寸。
    """

    kind: str
    samples: int
    bandwidth: int
    values: np.ndarray
    parent: object = None
    start: int = 0
    step: int = 1
    conjugate: bool = False
    independent_pulses: bool = True

    def __post_init__(self):
        """拒绝非有限权重与不一致的树节点。"""
        if self.kind not in {"white", "scale", "fir", "select", "fft"}:
            raise ValueError("未知快时间协方差节点")
        if not isinstance(self.samples, int) or self.samples < 1:
            raise ValueError("协方差样本数必须为正整数")
        if not isinstance(self.bandwidth, int) or not 0 <= self.bandwidth < self.samples:
            raise ValueError("协方差带宽超出样本数")
        values = np.asarray(self.values)
        if not np.isfinite(values).all():
            raise ValueError("协方差权重必须有限")
        if self.kind == "white" and (np.iscomplexobj(values) or np.any(values < 0)):
            raise ValueError("输入噪声方差必须非负实数")
        if self.kind != "white" and not isinstance(self.parent, FastTimeCovariance):
            raise TypeError("变换节点必须提供父协方差")
        if not isinstance(self.independent_pulses, bool):
            raise ValueError("脉冲独立性必须显式为布尔值")
        object.__setattr__(self, "values", readonly(values))

    @classmethod
    def white(cls, variance, samples, *, independent_pulses=True):
        """以逐样本方差构造时间独立噪声；variance 可为标量或可广播数组。"""
        if np.iscomplexobj(variance):
            raise ValueError("输入噪声方差必须为实数")
        variance = np.asarray(variance, float)
        if variance.ndim and variance.shape[-1] not in {1, samples}:
            raise ValueError("方差最后一维必须为 1 或快时间样本数")
        return cls("white", samples, 0, variance, independent_pulses=independent_pulses)

    @property
    def shape(self):
        """返回最小广播形状，避免复制相同通道/脉冲的统计模型。"""
        if self.kind == "white":
            prefix = self.values.shape[:-1] if self.values.ndim else ()
        elif self.kind == "scale":
            prefix = np.broadcast_shapes(self.parent.shape[:-1], self.values.shape[:-1])
        else:
            prefix = self.parent.shape[:-1]
        return (*prefix, self.samples)

    def scale(self, weights, *, conjugate=False):
        """传播 y=w*x 或 y=w*conj(x) 的协方差；同时支持零权重有效区。"""
        values = np.atleast_1d(np.asarray(weights, complex))
        if values.shape[-1] not in {1, self.samples}:
            raise ValueError("乘法权重必须匹配当前快时间轴")
        np.broadcast_shapes(self.shape, values.shape)
        return FastTimeCovariance(
            "scale",
            self.samples,
            self.bandwidth,
            values,
            self,
            conjugate=conjugate,
            independent_pulses=self.independent_pulses,
        )

    def fir(self, taps):
        """传播 full 因果卷积；零状态、截断与抽取由后续 select 显式表示。"""
        taps = np.asarray(taps, complex)
        if taps.ndim != 1 or not taps.size:
            raise ValueError("FIR 权重必须为非空一维数组")
        size = self.samples + len(taps) - 1
        return FastTimeCovariance(
            "fir",
            size,
            min(size - 1, self.bandwidth + len(taps) - 1),
            taps,
            self,
            independent_pulses=self.independent_pulses,
        )

    def select(self, start=0, stop=None, step=1):
        """按实际样本索引裁剪或抽取，保留相关长度的变化。"""
        stop = self.samples if stop is None else stop
        if (
            not all(isinstance(v, int) and not isinstance(v, bool) for v in (start, stop, step))
            or not 0 <= start < stop <= self.samples
            or step < 1
        ):
            raise ValueError("协方差选择需要合法正向索引区间")
        size = len(range(start, stop, step))
        return FastTimeCovariance(
            "select",
            size,
            min(size - 1, self.bandwidth // step),
            np.array([]),
            self,
            start,
            step,
            independent_pulses=self.independent_pulses,
        )

    def fft(self):
        """未归一化 FFT 的完整协方差；窗应在此前通过 scale 提供。"""
        return FastTimeCovariance(
            "fft",
            self.samples,
            self.samples - 1,
            np.array([]),
            self,
            independent_pulses=self.independent_pulses,
        )

    def lag(self, offset):
        """返回 C[i,i-offset]；越出矩阵边界的位置为零，支持正负延迟。"""
        if not isinstance(offset, int) or isinstance(offset, bool):
            raise TypeError("协方差延迟必须是整数")
        if abs(offset) > self.bandwidth:
            return np.zeros(self.shape, complex)
        if offset < 0:
            positive = self.lag(-offset)
            output = np.zeros_like(positive)
            output[..., :offset] = positive[..., -offset:].conj()
            return output
        n = self.samples
        if self.kind == "white":
            result = np.broadcast_to(self.values, self.shape).astype(complex)
        elif self.kind == "scale":
            parent = self.parent.lag(offset)
            if self.conjugate:
                parent = parent.conj()
            w = np.broadcast_to(self.values, self.shape)
            result = np.zeros(self.shape, complex)
            result[..., offset:] = (
                parent[..., offset:] * w[..., offset:] * w[..., : n - offset].conj()
            )
        elif self.kind == "select":
            indices = self.start + np.arange(n) * self.step
            result = self.parent.lag(offset * self.step)[..., indices].copy()
        elif self.kind == "fir":
            # C_y[i,i-l] = Σ_d convolution(C_x[t,t-d], h[a]conj(h[a+d-l]))[i]。
            h = self.values
            result = np.zeros(self.shape, complex)
            a = np.arange(len(h))
            for d in range(-self.parent.bandwidth, self.parent.bandwidth + 1):
                b = a + d - offset
                valid = (b >= 0) & (b < len(h))
                if not valid.any():
                    continue
                kernel = np.zeros_like(h)
                kernel[valid] = h[valid] * h[b[valid]].conj()
                parent = self.parent.lag(d)
                result += fftconvolve(
                    parent, kernel.reshape((1,) * (parent.ndim - 1) + (-1,)), axes=-1
                )
        else:
            # 对每条输入对角线作有限和；d 的模 N 折叠仅用于 FFT，不循环卷积输入。
            coefficient = np.zeros(self.shape, complex)
            t = np.arange(n)
            for d in range(-self.parent.bandwidth, self.parent.bandwidth + 1):
                coefficient[..., d % n] += np.sum(
                    self.parent.lag(d) * np.exp(-2j * np.pi * offset * (t - d) / n), axis=-1
                )
            result = np.fft.fft(coefficient, axis=-1)
        result[..., :offset] = 0
        return result

    def variance(self):
        """取协方差主对角线；仅裁掉浮点舍入产生的负零附近误差。"""
        result = self.lag(0)
        scale = max(float(np.max(abs(result))), np.finfo(float).tiny)
        if np.max(abs(result.imag)) > 1e-10 * scale or np.min(result.real) < -1e-10 * scale:
            raise ValueError("传播协方差的方差非实数或非正，需检查模型")
        return np.maximum(result.real, 0)

    def without_single_channel(self):
        """兼容旧二维结果时去掉统计权重中显式的单通道轴。"""
        from dataclasses import replace

        if len(self.shape) != 3 or self.shape[0] != 1:
            return self
        parent = None if self.parent is None else self.parent.without_single_channel()
        values = self.values[0] if self.values.ndim == 3 else self.values
        return replace(self, values=values, parent=parent)

    def matrix(self, *, max_samples=256):
        """小样本诊断矩阵；大样本应使用 lag/variance，防止无意分配 N² 存储。"""
        if self.samples > max_samples:
            raise ValueError("诊断协方差矩阵超过 max_samples")
        matrix = np.zeros((*self.shape, self.samples), complex)
        for k in range(self.bandwidth + 1):
            i = np.arange(k, self.samples)
            diagonal = self.lag(k)[..., k:]
            matrix[..., i, i - k] = diagonal
            matrix[..., i - k, i] = diagonal.conj()
        return matrix
