"""跨脉冲与传输块的连续接收滤波；空闲时段必须真实采样，不能拼接缺口。"""

import copy
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.signal import lfilter

from .data import plain, readonly
from .noise_covariance import FastTimeCovariance
from .receiver import ReceiverChain, ReceiverOutput
from .results import SignalComponents
from .stages import StatelessStage


@dataclass(frozen=True)
class ContinuousReceiverStage(StatelessStage):
    """沿连续物理时间执行 FIR、抽取和 ADC，再截取用户需要的接收窗口。

    默认与 WaveformStage(sample_full_period=True) 配合。每个 PRI 都包含真实
    信号和噪声；FIR 记忆跨 PRI 保存。首次零状态启动区和丢样影响保持无效。
    抽取相位固定于每 PRI 第零样本，要求 PRI 样本数可被抽取率整除。
    """

    chain: ReceiverChain = field(default_factory=ReceiverChain)

    def describe(self):
        """声明分块不变性、显式检查点和可通过重演前缀恢复的能力。"""
        return {
            **super().describe(),
            "contract": {"input": "processing_iq", "output": "receiver_samples"},
            "stateful": True,
            "checkpoint": True,
            "partition_invariant": True,
            "replay_safe": True,
            "window_state": "continuous_sample_clock",
        }

    def prepare(self, context):
        """状态属于一次采集；实际滤波状态与独立评估状态分开。"""
        return {
            "identity": None,
            "next_time_s": None,
            "observed": None,
            "validity": None,
            "signal": None,
            "noise": None,
            "variance_tail": None,
            "joint_tail": None,
            "evaluation_pending": False,
            "evaluation_complete": True,
        }

    def snapshot(self, state):
        """只保存实际观测的 O(通道数×FIR 长度) 记忆；纯分量不进入观测文件。"""
        return copy.deepcopy(
            {k: state[k] for k in ("identity", "next_time_s", "observed", "validity")}
        )

    def restore(self, snapshot):
        """从独立副本恢复；参数身份由前端记录与运行契约检查。"""
        state = self.prepare({})
        state.update(copy.deepcopy(snapshot))
        state["evaluation_complete"] = state["next_time_s"] is None
        return state

    def snapshot_evaluation(self, state):
        """评估历史单独放入可删除附件，不参与正常接收状态恢复。"""
        return copy.deepcopy(
            {
                k: state[k]
                for k in (
                    "signal",
                    "noise",
                    "variance_tail",
                    "joint_tail",
                    "evaluation_pending",
                    "evaluation_complete",
                )
            }
        )

    def restore_evaluation(self, state, snapshot):
        """显式读取评估附件时恢复纯分量记忆，不覆盖实际观测状态。"""
        keys = {"signal", "noise", "variance_tail", "evaluation_pending", "evaluation_complete"}
        if set(snapshot) not in (keys, keys | {"joint_tail"}):
            raise ValueError("连续接收评估状态字段不完整")
        state.update(copy.deepcopy(snapshot))

    def _layout(self, block):
        n, d = block.data.shape[-1], self.chain.decimation
        if n % d:
            raise ValueError("连续接收要求每 PRI 输入样本数能被抽取率整除，不能逐窗重置抽取相位")
        capture = block.acquisition.get("receiver_capture")
        start, stop = 0, n
        if capture is not None:
            coordinate = (capture["start_s"] - block.fast_times_s[0]) * block.fs_hz
            start = int(round(coordinate))
            stop = start + capture["samples"]
            if not np.isclose(start, coordinate, rtol=0, atol=1e-7) or not 0 <= start < stop <= n:
                raise ValueError("捕获窗口不在实际连续输入采样范围内")
        first = ((start + d - 1) // d) * d
        if first >= stop:
            raise ValueError("捕获窗口内没有符合全局抽取相位的样本")
        return first, stop, d

    def _filter(self, data, state, name):
        m, p, n = data.shape
        values = data
        if self.chain.channel_gains is not None:
            if len(self.chain.channel_gains) != m:
                raise ValueError("通道增益与连续接收通道数不一致")
            values = values * np.asarray(self.chain.channel_gains)[:, None, None]
        zi = state[name]
        if zi is None:
            zi = np.zeros((m, len(self.chain.taps) - 1), complex)
        out = np.empty_like(values, dtype=complex)
        # 固定每个物理 PRI 的运算顺序，避免传输块改变 FIR 浮点求和分组。
        for pulse in range(p):
            out[:, pulse], zi = lfilter(self.chain.taps, [1], values[:, pulse], axis=-1, zi=zi)
        state[name] = zi
        return out

    def process(self, block, state, context):
        """检查样本连续性后处理实际 IQ；不使用信号/噪声分量构造输出。"""
        first, stop, step = self._layout(block)
        m, p, n = block.data.shape
        starts = block.pulse_times_s + block.fast_times_s[0]
        tolerance = max(1e-14, 32 * np.finfo(float).eps * max(1, float(abs(starts).max())))
        if np.any(abs(np.diff(starts) - n / block.fs_hz) > tolerance):
            raise ValueError("连续接收输入存在未采样间隙或重叠；必须提供完整时间样本")
        identity = {
            "fs_hz": block.fs_hz,
            "channels": [asdict(c) for c in block.channels],
            "phase_convention": block.phase_convention,
            "calibration": plain(block.calibration),
            "time_reference": plain(block.time_reference),
        }
        if state["identity"] is not None and (
            identity != state["identity"] or abs(starts[0] - state["next_time_s"]) > tolerance
        ):
            raise ValueError("连续接收的时钟、通道或标定改变；不能把缺口当作相邻样本")
        state["identity"] = identity
        state["next_time_s"] = float(starts[-1] + n / block.fs_hz)
        if state["evaluation_pending"]:
            state["evaluation_complete"] = False
        state["evaluation_pending"] = True
        combined = self._filter(np.where(block.validity, block.data, 0), state, "observed")
        selected = combined[..., first:stop:step]
        length = len(self.chain.taps)
        if state["validity"] is None:
            state["validity"] = np.zeros((m, length - 1))
        valid_count, state["validity"] = lfilter(
            np.ones(length),
            [1],
            block.validity.reshape(m, p * n).astype(float),
            axis=-1,
            zi=state["validity"],
        )
        valid = valid_count.reshape(m, p, n)[..., first:stop:step] == length
        taps = np.asarray(self.chain.taps)
        delay = (length - 1) / (2 * block.fs_hz) if np.allclose(taps, taps[::-1]) else None
        prior_delay = block.calibration["time_delay_s"]
        delay = None if delay is None or prior_delay is None else delay + prior_delay
        independent = (
            block.statistics.get("independent_fast_time", False)
            and block.statistics.get("independent_pulses", False)
            and (stop - 1 - first + length <= n)
        )
        # 首样本与末样本的滤波支持是否跨脉冲重叠，决定能否套独立慢时间噪声增益。
        return block.with_data(
            self.chain._adc(selected),
            operation="continuous_receiver:1",
            stage="receiver_samples",
            fast_times_s=block.fast_times_s[first:stop:step],
            fs_hz=block.fs_hz / step,
            validity=valid,
            channels=block.channels
            if self.chain.channel_gains is None
            else tuple(replace(c, calibrated=False) for c in block.channels),
            acquisition={**block.acquisition, "fs_adc_hz": block.fs_hz / step},
            calibration={
                **block.calibration,
                "time_delay_s": delay,
                "receiver_delay_s": delay,
                "receiver_linear": self.chain.adc_bits is None,
                "receiver_time_model": "continuous",
                # 距离 FFT 使用固定快时间门，不能随首块是否含启动区改变长度和相位原点。
                "receiver_startup_samples": max(0, (length - 1 - first + step - 1) // step),
                "noise_channel_model": block.calibration.get("noise_channel_model", "unknown")
                if self.chain.channel_gains is None
                else "specified_correlation_or_gain",
            },
            statistics={
                **block.statistics,
                "independent_fast_time": bool(
                    block.statistics.get("independent_fast_time", False) and step >= length
                ),
                "independent_pulses": bool(independent),
                "receiver_linear": self.chain.adc_bits is None,
                "receiver_saturation_fraction": float(
                    np.mean(
                        (abs(selected.real) >= self.chain.full_scale)
                        | (abs(selected.imag) >= self.chain.full_scale)
                    )
                )
                if self.chain.adc_bits is not None
                else 0.0,
            },
        )

    def evaluate_state(self, part, before, after, state, context):
        """独立推进分量状态与快时间边际协方差，保留非线性参考及残差。

        有联合模型时保留跨块共享创新；仅有快时间模型时仍检查独立性。
        """
        state["evaluation_pending"] = False
        if not state["evaluation_complete"]:
            return None, None
        first, stop, step = self._layout(before)
        clean = self._filter(np.where(before.validity, part.signal, 0), state, "signal")
        noise = self._filter(np.where(before.validity, part.noise, 0), state, "noise")
        clean, noise = clean[..., first:stop:step], noise[..., first:stop:step]
        reference = self.chain._adc(clean)
        output = ReceiverOutput(
            after.data,
            readonly(reference),
            readonly(after.data - reference),
            after.fs_hz,
            after.validity,
            self.chain.adc_bits is None,
            after.calibration["receiver_delay_s"],
            after.statistics["receiver_saturation_fraction"],
        )
        if self.chain.adc_bits is not None:
            return None, output
        m, p, n = before.data.shape
        h = len(self.chain.taps) - 1
        joint = part.joint_covariance
        if joint is not None:
            from .joint_covariance import JointNoiseCovariance

            flat = joint.scale(before.validity).reshape((m, p * n))
            if h:
                tail = state["joint_tail"]
                if tail is None:
                    # 真实 FIR 在采集起点是零状态，与噪声过程自身的平稳预历史区分。
                    tail = JointNoiseCovariance.white(
                        0,
                        (m, h),
                        origin=context.get("pulse_start", 0) * n - h,
                        stream=joint.innovation_span()[3],
                    )
                flat = tail.concatenate_time(flat)
                state["joint_tail"] = flat.select(flat.shape[-1] - h, flat.shape[-1]).compact()
            if self.chain.channel_gains is not None:
                flat = flat.scale(np.asarray(self.chain.channel_gains)[:, None])
            joint = (
                flat.fir(self.chain.taps)
                .select(h, h + p * n)
                .reshape((m, p, n))
                .select(first, stop, step)
            )
        if not before.statistics.get("independent_fast_time", False) or not before.statistics.get(
            "independent_pulses", False
        ):
            if joint is None:
                return None, output
            return SignalComponents(
                "receiver_samples",
                clean,
                noise,
                after.data,
                joint.variance(),
                part.power_unit,
                None,
                joint,
            ), output
        variance = np.broadcast_to(part.expected_noise_power, before.data.shape)
        variance = np.where(before.validity, variance, 0).reshape(m, p * n)
        if state["variance_tail"] is None:
            state["variance_tail"] = np.zeros((m, h))
        extended = np.concatenate([state["variance_tail"], variance], axis=-1)
        padded = np.stack([extended[:, i * n : i * n + n + h] for i in range(p)], axis=1)
        state["variance_tail"] = extended[:, -h:].copy() if h else extended[:, :0].copy()
        covariance = FastTimeCovariance.white(
            padded, n + h, independent_pulses=after.statistics["independent_pulses"]
        )
        if self.chain.channel_gains is not None:
            covariance = covariance.scale(np.asarray(self.chain.channel_gains)[:, None, None])
        covariance = covariance.fir(self.chain.taps).select(h + first, h + stop, step)
        return SignalComponents(
            "receiver_samples",
            clean,
            noise,
            after.data,
            covariance.variance(),
            part.power_unit,
            covariance,
            joint,
        ), output
