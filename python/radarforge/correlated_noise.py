"""按绝对脉冲索引生成空间/慢时间相关高斯噪声，供完整仿真与独立统计验收。"""

from dataclasses import dataclass

import numpy as np

from .frontend_stages import NoiseObservation
from .joint_covariance import JointNoiseCovariance
from .noise import indexed_complex_noise
from .noise_covariance import FastTimeCovariance
from .propagation import _receive_noise_budget, _validate_receiver
from .results import SignalComponents
from .stages import StatelessStage


@dataclass(frozen=True)
class CorrelatedNoiseStage(StatelessStage):
    """平稳慢时间 FIR 与通道相关矩阵，保持单通道输入总噪声功率。

    slow_taps 按平方和归一化，channel_correlation 的对角必须为 1。
    创新允许负绝对脉冲索引，表示采集开始前已经存在的随机背景；不以零
    初态制造噪声功率渐升。它是指定的高斯背景模型，不代表实测地/海杂波。
    joint_statistics=True 保留精确联合变换树；大查询受显式工作区上限约束。
    """

    slow_taps: tuple[complex, ...] = (1.0,)
    channel_correlation: tuple[tuple[complex, ...], ...] | None = None
    joint_statistics: bool = False

    def __post_init__(self):
        """检查滤波能量及相关矩阵的 Hermitian、半正定和单位对角条件。"""
        taps = np.asarray(self.slow_taps, complex)
        if taps.ndim != 1 or not taps.size or not np.isfinite(taps).all() or not np.any(taps):
            raise ValueError("slow_taps 必须是有限非零的一维滤波器")
        if type(self.joint_statistics) is not bool:
            raise ValueError("joint_statistics 必须显式为布尔值")
        object.__setattr__(self, "slow_taps", tuple(taps))
        if self.channel_correlation is not None:
            matrix = np.asarray(self.channel_correlation, complex)
            self._root(matrix)
            object.__setattr__(self, "channel_correlation", tuple(tuple(row) for row in matrix))

    @staticmethod
    def _root(matrix):
        if (
            matrix.ndim != 2
            or matrix.shape[0] != matrix.shape[1]
            or not matrix.size
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.conj().T, rtol=1e-12, atol=1e-12)
            or not np.allclose(np.diag(matrix), 1, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError("channel_correlation 必须为单位对角的 Hermitian 矩阵")
        values, vectors = np.linalg.eigh(matrix)
        if values.min() < -1e-12:
            raise ValueError("channel_correlation 必须半正定")
        return vectors * np.sqrt(np.maximum(values, 0))

    def describe(self):
        """具名绝对创新使分块与前缀重演不改变随机过程。"""
        return {
            **super().describe(),
            "contract": {"input": "propagated_iq", "output": "receiver_iq"},
            "stateful": True,
            "checkpoint": True,
            "partition_invariant": True,
            "replay_safe": True,
            "random_algorithm": "Philox-signed-pulse-v1",
        }

    def prepare(self, context):
        """每次采集只解析一次随机种子；未指定种子也不在传输块间重新取熵。"""
        seed = context.get("noise_seed")
        if seed is None:
            seed = int(np.random.SeedSequence().entropy)
        return self.restore({"seed": seed})

    def snapshot(self, state):
        """种子是实际随机过程的运行状态，可保存；不包含纯噪声样本或真值。"""
        return dict(state)

    def restore(self, snapshot):
        """恢复相同的具名创新；非法状态在生成任何噪声前拒绝。"""
        seed = snapshot.get("seed")
        if set(snapshot) != {"seed"} or type(seed) is not int or seed < 0:
            raise ValueError("相关噪声状态必须包含非负整数 seed")
        return {"seed": seed}

    def process(self, signal, state, context):
        """只产生一次实际相关噪声；理论创新因子放在独立评估附件。"""
        radar, scene = context["radar"], context["scene"]
        _validate_receiver(
            context.get("link_budget"), context.get("noise"), signal.acquisition["fc_hz"]
        )
        if not signal.validity.all():
            raise ValueError("相关噪声节点需要完整传播采样网格")
        m, p, n = signal.data.shape
        if hasattr(radar, "platform"):
            power = radar._noise_power(
                signal.data,
                context.get("noise"),
                scene,
                context.get("link_budget"),
                fs_hz=signal.fs_hz,
                fc_hz=signal.acquisition["fc_hz"],
            )
            unit = "W" if context.get("link_budget") is not None else "normalized"
            metadata = {"expected_input_noise_power": power, "noise_power_unit": unit}
        else:
            legacy = signal.data[0] if radar.rx_array is None else signal.data
            power, unit, metadata = _receive_noise_budget(
                legacy,
                scene,
                signal.acquisition["fc_hz"],
                signal.fs_hz,
                context.get("link_budget"),
                context.get("noise"),
            )
        matrix = self.channel_correlation
        geometric = getattr(radar, "noise_correlation", None)
        if matrix is not None and geometric is not None:
            raise ValueError("空间相关矩阵只能在噪声节点或三维配置中指定一次")
        matrix = (
            np.eye(m)
            if matrix is None and geometric is None
            else np.asarray(geometric if matrix is None else matrix, complex)
        )
        if matrix.shape != (m, m):
            raise ValueError("空间相关矩阵与实际通道数不一致")
        root = self._root(matrix)
        taps = np.asarray(self.slow_taps)
        taps = taps / np.max(abs(taps))
        taps = taps / np.linalg.norm(taps)
        h = len(taps) - 1
        start = context.get("pulse_start", 0)
        stream = (context.get("noise_stream") or "receiver") + ":joint-v1"
        seed = state["seed"]
        innovations = np.empty((m, p + h, n), complex)
        for j, absolute in enumerate(range(start - h, start + p)):
            # Zigzag 是有符号整数到非负整数的一一映射；改 FIR 长度不重标创新时刻。
            counter = 2 * absolute if absolute >= 0 else -2 * absolute - 1
            innovations[:, j : j + 1] = indexed_complex_noise(
                (m, 1, n), power, seed, pulse_start=counter, stream=stream
            )
        noise = np.zeros(signal.data.shape, complex)
        for k, coefficient in enumerate(taps):
            noise += coefficient * innovations[:, h - k : h - k + p]
        noise = np.einsum("ij,jpn->ipn", root, noise)
        joint = None
        if self.joint_statistics:
            joint = (
                JointNoiseCovariance.white(
                    power,
                    innovations.shape,
                    origin=(start - h) * n,
                    stream=f"{stream}|seed={seed}|fs={signal.fs_hz:.17g}|n={n}",
                )
                .fir(taps, axis=1)
                .select(h, h + p, axis=1)
                .matrix_transform(root)
            )
        independent = len(taps) == 1
        block = signal.with_data(
            signal.data + noise,
            operation="correlated_noise:1",
            stage="receiver_iq",
            statistics={
                "independent_fast_time": True,
                "independent_pulses": independent,
                "independent_channels": bool(np.allclose(matrix, np.eye(m))),
                "input_noise_power": power,
                "slow_noise_taps": [[v.real, v.imag] for v in taps],
            },
            calibration={
                **signal.calibration,
                "noise_channel_model": "specified_correlation_or_gain",
            },
        )
        metadata.update(
            random_algorithm="Philox-signed-pulse-v1",
            random_stream=stream,
            resolved_noise_seed=seed,
            slow_noise_initial_state="stationary_prehistory",
        )
        part = SignalComponents(
            "rx_baseband",
            signal.data,
            noise,
            block.data,
            power,
            unit,
            FastTimeCovariance.white(power, n, independent_pulses=independent),
            joint,
        )
        return NoiseObservation(block, part, metadata)
