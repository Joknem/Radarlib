"""联合噪声的线性变换树：通道、脉冲和快时间共用同一创新过程。

仅用于独立评估。查询通过反向传播线性权重计算 F Fᴴ，不创建全数据协方差；
查询工作量仍受输入尺寸影响，因此每次查询都有显式工作区预算。
"""

from dataclasses import dataclass, field
from math import prod

import numpy as np

from .data import readonly


@dataclass(frozen=True, slots=True)
class JointNoiseCovariance:
    """描述 proper 复高斯创新经过线性/共轭线性节点后的二阶统计。

    首轴为通道，其余轴共同组成按时间排列的创新索引。origin 是首个创新
    样本的绝对索引；相同 stream、通道与索引表示同一创新，支持跨块重叠。
    请用 white 与变换方法构造。values 只含模型系数，不含随机噪声实现。
    """

    kind: str
    shape: tuple[int, ...]
    values: np.ndarray = field(default_factory=lambda: np.array([]))
    parent: object = None
    other: object = None
    axis: int = -1
    start: int = 0
    step: int = 1
    conjugate: bool = False
    origin: int = 0
    stream: str = "receiver"

    def __post_init__(self):
        """保存不可变系数，拒绝无法解释的尺寸或非有限统计参数。"""
        kinds = {"white", "factor", "scale", "fir", "select", "fft", "reshape", "matrix", "join"}
        if self.kind not in kinds:
            raise ValueError("未知联合协方差节点")
        shape = tuple(self.shape)
        if len(shape) < 2 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("联合协方差尺寸必须为至少二维的正整数元组")
        values = np.asarray(self.values)
        if not np.isfinite(values).all():
            raise ValueError("联合统计系数必须有限")
        if self.kind == "white":
            if np.iscomplexobj(values) or np.any(values < 0):
                raise ValueError("创新方差必须为非负实数")
            if np.broadcast_shapes(shape, values.shape) != shape:
                raise ValueError("创新方差不能扩张观测形状")
        elif self.kind == "factor":
            if values.shape[:-2] != shape:
                raise ValueError("压缩因子必须以输出形状为前缀")
        elif not isinstance(self.parent, JointNoiseCovariance):
            raise TypeError("线性变换需要父联合协方差")
        if type(self.origin) is not int or not isinstance(self.stream, str) or not self.stream:
            raise ValueError("创新索引必须为整数，流名称必须非空")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "values", readonly(values))

    @classmethod
    def white(cls, variance, shape, *, origin=0, stream="receiver"):
        """建立独立 proper 复高斯创新；variance 是总 IQ 功率，各正交分量占一半。"""
        return cls("white", tuple(shape), np.asarray(variance), origin=origin, stream=stream)

    def scale(self, weights, *, conjugate=False):
        """传播 y=w*x 或 y=w*conj(x)，保留相关相位的共轭方向。"""
        weights = np.asarray(weights, complex)
        if np.broadcast_shapes(self.shape, weights.shape) != self.shape:
            raise ValueError("乘法权重不能扩张观测形状")
        return JointNoiseCovariance("scale", self.shape, weights, self, conjugate=conjugate)

    def fir(self, taps, *, axis=-1):
        """沿指定轴做 full 因果 FIR；截取、抽取和启动条件用 select 明确表达。"""
        taps = np.asarray(taps, complex)
        if taps.ndim != 1 or not taps.size:
            raise ValueError("FIR 系数必须为非空一维数组")
        axis = self._axis(axis)
        shape = list(self.shape)
        shape[axis] += len(taps) - 1
        return JointNoiseCovariance("fir", tuple(shape), taps, self, axis=axis)

    def select(self, start=0, stop=None, step=1, *, axis=-1):
        """按真实索引裁剪/抽取；首轴也可用于选择阵元。"""
        axis = self._axis(axis)
        stop = self.shape[axis] if stop is None else stop
        if (
            not all(type(v) is int for v in (start, stop, step))
            or not 0 <= start < stop <= self.shape[axis]
            or step < 1
        ):
            raise ValueError("联合协方差选择需要合法正向索引")
        shape = list(self.shape)
        shape[axis] = len(range(start, stop, step))
        return JointNoiseCovariance(
            "select", tuple(shape), parent=self, axis=axis, start=start, step=step
        )

    def fft(self, *, axis=-1, shift=False):
        """未归一化 FFT；shift=True 对输出执行 fftshift，窗需先经 scale。"""
        return JointNoiseCovariance(
            "fft", self.shape, np.array(bool(shift)), self, axis=self._axis(axis)
        )

    def reshape(self, shape):
        """以 C 顺序重排时间维，用于把完整 PRI 连接为连续采样轴。"""
        if prod(shape) != prod(self.shape):
            raise ValueError("联合协方差重排不能改变样本数")
        return JointNoiseCovariance("reshape", tuple(shape), parent=self)

    def matrix_transform(self, matrix, *, axis=0):
        """沿一轴施加显式矩阵；可表示通道相关生成、波束或慢时间变换。"""
        axis = self._axis(axis)
        matrix = np.asarray(matrix, complex)
        if matrix.ndim != 2 or matrix.shape[1] != self.shape[axis] or matrix.shape[0] < 1:
            raise ValueError("线性矩阵的输入维必须匹配指定轴")
        shape = list(self.shape)
        shape[axis] = matrix.shape[0]
        return JointNoiseCovariance("matrix", tuple(shape), matrix, self, axis=axis)

    def concatenate_time(self, other):
        """连接两个二维 (通道,时间) 观测，按绝对创新索引保留跨块相关项。"""
        if len(self.shape) != 2 or len(other.shape) != 2 or self.shape[0] != other.shape[0]:
            raise ValueError("连续统计拼接需要相同通道数的二维观测")
        left, right = self.innovation_span(), other.innovation_span()
        if left[0] != right[0] or left[3] != right[3]:
            raise ValueError("不能把不同创新流或通道基底拼接为同一统计过程")
        return JointNoiseCovariance(
            "join", (self.shape[0], self.shape[1] + other.shape[1]), parent=self, other=other
        )

    def innovation_span(self):
        """返回创新通道数、绝对起止索引和流身份；终点不包含。"""
        if self.kind == "white":
            return self.shape[0], self.origin, self.origin + prod(self.shape[1:]), self.stream
        if self.kind == "factor":
            return (
                self.values.shape[-2],
                self.origin,
                self.origin + self.values.shape[-1],
                self.stream,
            )
        left = self.parent.innovation_span()
        if self.kind != "join":
            return left
        right = self.other.innovation_span()
        return left[0], min(left[1], right[1]), max(left[2], right[2]), left[3]

    def _axis(self, axis):
        if type(axis) is not int or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError("统计变换轴超出观测维度")
        return axis % len(self.shape)

    def _volume(self):
        seen, stack, total = set(), [self], 0
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            total += prod(node.shape)
            stack.extend(n for n in (node.parent, node.other) if n is not None)
        m, lo, hi, _ = self.innovation_span()
        return total + m * (hi - lo)

    def _budget(self, queries, budget):
        if type(budget) is not int or budget < 1:
            raise ValueError("查询工作区预算必须为正整数字节数")
        estimate = 16 * 8 * queries * self._volume() + 16 * queries**2
        if estimate > budget:
            raise ValueError(f"联合统计查询工作区估算 {estimate} bytes 超过预算 {budget} bytes")

    def _factor(self, weights):
        """反传 qᵀy 的系数；返回创新因子、绝对索引与共轭状态。"""
        q = weights.shape[0]
        if self.kind == "white":
            factor = weights * np.sqrt(np.broadcast_to(self.values, self.shape))
            return factor.reshape(q, self.shape[0], -1), self.origin, False
        if self.kind == "factor":
            factor = weights.reshape(q, -1) @ self.values.reshape(prod(self.shape), -1)
            return factor.reshape(q, *self.values.shape[-2:]), self.origin, self.conjugate
        if self.kind == "scale":
            values = weights * self.values
            if self.conjugate:
                factor, origin, conjugate = self.parent._factor(values.conj())
                return factor.conj(), origin, not conjugate
            return self.parent._factor(values)
        if self.kind == "reshape":
            return self.parent._factor(weights.reshape(q, *self.parent.shape))
        if self.kind == "join":
            cut = self.parent.shape[-1]
            left, lo, lc = self.parent._factor(weights[..., :cut])
            right, ro, rc = self.other._factor(weights[..., cut:])
            if lc != rc and np.any(left) and np.any(right):
                raise ValueError("拼接分支的创新共轭状态不同，需要更一般的非 proper 统计模型")
            start, end = min(lo, ro), max(lo + left.shape[-1], ro + right.shape[-1])
            result = np.zeros((q, left.shape[-2], end - start), complex)
            result[..., lo - start : lo - start + left.shape[-1]] += left
            result[..., ro - start : ro - start + right.shape[-1]] += right
            return result, start, rc if not np.any(left) else lc
        axis = self.axis + 1  # 查询轴占第零维，不参与物理变换。
        if self.kind == "fft":
            values = np.fft.ifftshift(weights, axes=axis) if self.values else weights
            return self.parent._factor(np.fft.fft(values, axis=axis))
        if self.kind == "matrix":
            values = np.tensordot(weights, self.values, axes=(axis, 0))
            return self.parent._factor(np.moveaxis(values, -1, axis))
        values = np.zeros((q, *self.parent.shape), complex)
        selection = [slice(None)] * values.ndim
        if self.kind == "select":
            selection[axis] = slice(
                self.start, self.start + self.shape[self.axis] * self.step, self.step
            )
            values[tuple(selection)] = weights
        else:
            for offset, coefficient in enumerate(self.values):
                selection[axis] = slice(offset, offset + self.parent.shape[self.axis])
                values += coefficient * weights[tuple(selection)]
        return self.parent._factor(values)

    def project(self, weights, *, memory_budget_bytes=64 * 1024**2):
        """返回 z=qᵀy 的 E[zzᴴ]；常规 wᴴy 波束需传入 w.conj()。"""
        weights = np.asarray(weights)
        if weights.ndim == len(self.shape):
            weights = weights[None]
        if weights.shape[1:] != self.shape or weights.shape[0] < 1:
            raise ValueError("查询权重必须为 (查询数,*观测形状)")
        self._budget(weights.shape[0], memory_budget_bytes)
        if not np.isfinite(weights).all():
            raise ValueError("查询权重必须有限")
        factor, _, _ = self._factor(np.asarray(weights, complex))
        flat = factor.reshape(len(weights), -1)
        return flat @ flat.conj().T

    def covariance_at(self, indices, *, memory_budget_bytes=64 * 1024**2):
        """查询指定坐标间的完整复协方差；不以样本数冒充独立快拍数。"""
        indices = self._indices(indices)
        self._budget(len(indices), memory_budget_bytes)
        weights = np.zeros((len(indices), *self.shape), complex)
        weights[(np.arange(len(indices)), *indices.T)] = 1
        return self.project(weights, memory_budget_bytes=memory_budget_bytes)

    def _indices(self, indices):
        indices = np.asarray(indices)
        if (
            indices.ndim != 2
            or indices.shape[1] != len(self.shape)
            or len(indices) < 1
            or indices.dtype.kind not in "iu"
            or np.any(indices < 0)
            or np.any(indices >= np.asarray(self.shape))
        ):
            raise ValueError("查询坐标必须是非空整数坐标表，且在观测范围内")
        return indices

    def variance(self, indices=None, *, max_outputs=4096, memory_budget_bytes=64 * 1024**2):
        """逐点求方差；全图大查询要求显式提高输出上限或选择所需单元。"""
        whole = indices is None
        if whole:
            if prod(self.shape) > max_outputs:
                raise ValueError("全图联合方差查询超过 max_outputs；请显式选取单元")
            indices = np.array(list(np.ndindex(self.shape)))
        indices = self._indices(indices)
        self._budget(1, memory_budget_bytes)
        result = np.empty(len(indices))
        for i, index in enumerate(indices):
            result[i] = self.covariance_at(index[None], memory_budget_bytes=memory_budget_bytes)[
                0, 0
            ].real
        return result.reshape(self.shape) if whole else result

    def compact(self, *, memory_budget_bytes=64 * 1024**2):
        """压缩短历史为创新因子并裁掉全零时间列，避免状态树随任务长度增长。"""
        count = prod(self.shape)
        self._budget(count, memory_budget_bytes)
        weights = np.eye(count, dtype=complex).reshape(count, *self.shape)
        factor, origin, conjugate = self._factor(weights)
        used = np.flatnonzero(np.any(factor != 0, axis=(0, 1)))
        lo, hi = (int(used[0]), int(used[-1]) + 1) if used.size else (0, 1)
        values = factor[..., lo:hi].reshape(*self.shape, factor.shape[-2], hi - lo)
        return JointNoiseCovariance(
            "factor",
            self.shape,
            values,
            origin=origin + lo,
            stream=self.innovation_span()[3],
            conjugate=conjugate,
        )

    def without_single_channel(self):
        """联合模型始终保留通道轴；旧二维数组查询时仍须显式给通道 0。"""
        return self

    def to_spec(self):
        """导出仅含数组和基本类型的版本化模型，不保存或执行 Python 回调。"""
        from dataclasses import fields

        return {
            "version": 1,
            **{
                f.name: (
                    getattr(self, f.name).to_spec() if getattr(self, f.name) is not None else None
                )
                if f.name in {"parent", "other"}
                else getattr(self, f.name)
                for f in fields(self)
            },
        }

    @classmethod
    def from_spec(cls, specification):
        """按内置变换重建模型，核对序列化尺寸，不从记录导入类或执行代码。"""
        spec = dict(specification)
        if spec.pop("version") != 1:
            raise ValueError("不支持的联合协方差模型版本")
        parent = None if spec["parent"] is None else cls.from_spec(spec["parent"])
        other = None if spec["other"] is None else cls.from_spec(spec["other"])
        kind, values, axis = spec["kind"], spec["values"], spec["axis"]
        if kind in {"white", "factor"}:
            model = cls(**{**spec, "parent": None, "other": None})
        elif kind == "scale":
            model = parent.scale(values, conjugate=spec["conjugate"])
        elif kind == "fir":
            model = parent.fir(values, axis=axis)
        elif kind == "select":
            stop = spec["start"] + (spec["shape"][axis] - 1) * spec["step"] + 1
            model = parent.select(spec["start"], stop, spec["step"], axis=axis)
        elif kind == "fft":
            model = parent.fft(axis=axis, shift=bool(values))
        elif kind == "matrix":
            model = parent.matrix_transform(values, axis=axis)
        elif kind == "reshape":
            model = parent.reshape(spec["shape"])
        elif kind == "join":
            model = parent.concatenate_time(other)
        else:
            raise ValueError("未知联合统计变换")
        if model.shape != tuple(spec["shape"]):
            raise ValueError("联合统计记录的尺寸与变换不一致")
        return model
