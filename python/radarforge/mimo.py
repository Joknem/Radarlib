"""显式 TDM 发射事件、物理通道映射与虚拟阵列慢时间同步。"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from .advanced import StatelessStage
from .data import ChannelDescriptor
from .processing import _window
from .results import RDMResult
from .spatial import SnapshotSelector, SpatialSnapshots


class ScheduledWaveform:
    """以发射时刻而非接收窗口索引决定哪一个 Tx 发射，保留跨 PRI 回波。

    事件值 ``-1`` 表示该时隙没有 Tx 发射；它不会匹配任何物理发射机。
    """

    def __init__(self, waveform, event_tx_indices, slot_period_s, tx_index, event_times_s=None):
        """事件表逐时隙列出唯一激活 Tx，未激活时包络为零。"""
        self.waveform = waveform
        self.events = np.asarray(event_tx_indices, dtype=int)
        self.period = slot_period_s
        self.tx_index = tx_index
        self.event_times = None if event_times_s is None else np.asarray(event_times_s, dtype=float)

    def evaluate(self, times_s):
        """根据延迟后的实际发射时间，选取相应 Tx 的完整发射波形。"""
        times = np.asarray(times_s)
        if self.event_times is None:
            quotient = times / self.period
            near = np.rint(quotient)
            quotient = np.where(
                abs(quotient - near) <= 8 * np.finfo(float).eps * np.maximum(1, abs(quotient)),
                near,
                quotient,
            )
            indices = np.floor(quotient).astype(int)
        else:
            indices = np.searchsorted(self.event_times, times, side="right") - 1
        valid = (indices >= 0) & (indices < len(self.events))
        selected = self.events[np.clip(indices, 0, len(self.events) - 1)] == self.tx_index
        if self.event_times is None:
            values = self.waveform.evaluate(times)
        else:
            local_times = times - self.event_times[np.clip(indices, 0, len(self.events) - 1)]
            values = self.waveform.evaluate(local_times)
        return np.where(valid & selected, values, 0j)


@dataclass(frozen=True)
class TDMDemultiplexer(StatelessStage):
    """完整循环 TDM 的虚拟通道整理，输出 ``[Tx*Rx, cycle, range]``。

    事件表可以使用任意**固定循环排列**，例如 ``[1, 0]`` 或
    ``[2, 0, 1]``，也可以用 ``-1`` 表示保护空时隙，但每个循环必须包含每个
    Tx 恰好一次。这样可以表达设备的实际发射优先级，而不会把“Tx 编号”误当成
    “时隙编号”。本节点不猜测
    各目标速度；Doppler 后按每个观测频率单元补偿 Tx 的真实时差。有效慢时间
    采样率是原时隙率除以循环时隙数，不能继续沿用原 PRF 速度范围。
    """

    motion_compensation: bool = True

    def process(self, block, state, context):
        """验证事件对齐后形成虚拟坐标，记录每通道实际采样时差。

        ``event_tx_indices`` 是覆盖整次采集的绝对时隙表。解复用只接受其
        首个循环在后续循环中逐字重复；这保证每个虚拟通道拥有规则的慢时间
        采样，同时允许循环内部使用任意 Tx 排列。
        """
        schedule = block.acquisition.get("tdm_schedule")
        if schedule is None:
            raise ValueError("TDM 解复用要求明确的发射事件表")
        if schedule.get("schedule_kind") == "nonuniform":
            raise ValueError(
                "非周期 TDM 不能直接整理为规则虚拟慢时间；请保留物理通道并使用非均匀 Doppler 节点"
            )
        tx = np.asarray(schedule["tx_positions_m"], dtype=float)
        raw_events = np.asarray(schedule["event_tx_indices"])
        raw_period = schedule["slot_period_s"]
        period = float(raw_period) if np.isscalar(raw_period) else np.nan
        count = tx.shape[0] if tx.ndim == 2 else 0
        m = block.data.shape[0]
        events = raw_events.astype(int, copy=False)
        if (
            raw_events.ndim != 1
            or not len(raw_events)
            or raw_events.dtype.kind not in "iu"
            or tx.ndim != 2
            or tx.shape != (count, 3)
            or not np.isfinite(tx).all()
            or not np.isfinite(period)
            or period <= 0
            or np.any(events < -1)
            or np.any(events >= count)
        ):
            raise ValueError("TDM 事件表、Tx 坐标或时隙周期无效")
        raw_cycle = np.asarray(schedule.get("cycle_tx_indices", events[:count]))
        cycle_order = raw_cycle.astype(int, copy=False)
        active = cycle_order[cycle_order >= 0]
        if (
            cycle_order.ndim != 1
            or cycle_order.size < count
            or raw_cycle.dtype.kind not in "iu"
            or cycle_order.dtype.kind not in "iu"
            or np.any(cycle_order < -1)
            or np.any(cycle_order >= count)
            or not np.array_equal(np.sort(active), np.arange(count))
        ):
            raise ValueError("TDM 循环必须恰好包含每个 Tx 一次，空时隙使用 -1")
        cycle_length = len(cycle_order)
        if len(events) < cycle_length or len(events) % cycle_length:
            raise ValueError("TDM 事件表长度必须是完整循环的整数倍")
        if not np.array_equal(events[:cycle_length], cycle_order) or not np.array_equal(
            events.reshape(-1, cycle_length), np.tile(cycle_order, (len(events) // cycle_length, 1))
        ):
            raise ValueError("TDM 事件表必须由同一个固定循环排列重复组成")
        slot_for_tx = np.empty(count, dtype=int)
        active_slots = np.flatnonzero(cycle_order >= 0)
        slot_for_tx[cycle_order[active_slots]] = active_slots
        if any(c.kind != "rx" or c.position_m is None for c in block.channels):
            raise ValueError("TDM 输入必须为具有几何位置的物理 Rx 通道")
        indices = np.rint(block.pulse_times_s / period).astype(int)
        if (
            np.any(indices < 0)
            or np.any(indices >= len(events))
            or indices[0] % cycle_length
            or len(indices) % cycle_length
            or np.any(np.diff(indices) != 1)
            or not np.allclose(block.pulse_times_s, indices * period, atol=1e-14, rtol=1e-8)
        ):
            raise ValueError("CPI 必须从完整 TDM 循环开始，包含完整连续循环")
        observed_events = events[indices]
        expected = np.tile(cycle_order, len(indices) // cycle_length)
        if not np.array_equal(observed_events, expected):
            raise ValueError("CPI 的时隙事件与声明的 TDM 循环不一致")
        data = np.concatenate(
            [block.data[:, slot_for_tx[i] :: cycle_length] for i in range(count)], axis=0
        )
        valid = np.concatenate(
            [block.validity[:, slot_for_tx[i] :: cycle_length] for i in range(count)], axis=0
        )
        channels = tuple(
            ChannelDescriptor(
                f"tx{i}/rx{c.channel_id}",
                "virtual",
                tuple(tx[i] + np.asarray(c.position_m)),
                c.calibrated,
            )
            for i in range(count)
            for c in block.channels
        )
        acquisition = dict(block.acquisition)
        acquisition.pop("tdm_schedule")
        acquisition.update(
            pri_s=period * cycle_length,
            channel_time_offsets_s=np.repeat(slot_for_tx * period, m).tolist(),
            tdm_motion_compensation=self.motion_compensation,
            virtual_channel_map=[[i, j] for i in range(count) for j in range(m)],
            tdm_cycle_order=cycle_order.tolist(),
            tdm_cycle_length=cycle_length,
            tdm_idle_slots=int(np.count_nonzero(cycle_order < 0)),
        )
        provenance = {**block.provenance, "tdm_demultiplexed": True}
        if "frontend_pulse_records" in provenance:
            # 一个虚拟快拍包含一个完整 Tx 循环的物理脉冲，证据不能只取首个 Tx。
            provenance["frontend_pulse_records"] = {
                name: [
                    hashlib.sha256(
                        b"tdm-cycle-v1\0" + "".join(hashes[i : i + count]).encode("ascii")
                    ).hexdigest()
                    for i in range(0, len(hashes), count)
                ]
                for name, hashes in provenance["frontend_pulse_records"].items()
            }
            provenance["frontend_record_grouping"] = {"kind": "tdm_cycle_v1", "pulses": count}
        return replace(
            block,
            data=data,
            validity=valid,
            channels=channels,
            pulse_times_s=block.pulse_times_s[::cycle_length],
            acquisition=acquisition,
            provenance=provenance,
        )


@dataclass(frozen=True, slots=True)
class NonuniformTDMSnapshotSelector(SnapshotSelector):
    """从非周期 TDM 的实际事件时间恢复虚拟阵列空间快拍。

    非周期事件不能按固定循环切片成规则慢时间。该节点在一个已选 Doppler
    频率 ``f`` 上，分别对每个 Tx 的事件集合计算

    ``x_tx,rx(f) = Σ_p w[p] x_rx(t_p) exp(-j 2π f t_p) / Σ_p w[p]``。

    使用实际 ``t_p`` 会同时消除同一 Doppler 分量的事件时间相位，使 Tx/Rx
    的剩余相位只反映虚拟阵元位置。输出仍是标准 ``SpatialSnapshots``，单个
    Doppler 单元时形状为 ``(Tx×Rx, 1)``，邻域模式时为 ``(Tx×Rx, K)``，因此
    后续协方差和测角算法无需来源分支。该近似要求
    一个 Doppler 单元内目标距离走动和宽带 Tx/Rx 包络变化可以忽略；大走动或
    宽带精确补偿应使用几何快拍节点。
    """

    slow_window: str | None = "hann"

    def __post_init__(self):
        """限制为 Doppler 单元或邻域选区；不能冒充规则脉冲快拍。"""
        SnapshotSelector.__post_init__(self)
        if self.mode not in {"rdm_cell", "rdm_neighborhood"}:
            raise ValueError("非周期 TDM 虚拟阵列只支持 rdm_cell 或 rdm_neighborhood 选区")
        _window(self.slow_window, 8)

    def describe(self):
        """声明真实时间投影和派生虚拟通道，供处理器检查数据契约。"""
        return {
            **SnapshotSelector.describe(self),
            "implementation": f"{type(self).__module__}:{type(self).__qualname__}",
            "version": "1",
            "contract": {"input": "range_profile", "output": "spatial_snapshots"},
            "derived_channels": True,
            "parameters": {
                "slow_window": self.slow_window,
                "time_basis": "actual_event_times_s",
                "projection": "per_tx_nonuniform_dft",
            },
        }

    @staticmethod
    def _event_indices(block):
        """把 CPI 的实际脉冲时间映射回完整事件表，拒绝近似匹配。"""
        schedule = block.acquisition.get("tdm_schedule")
        if not isinstance(schedule, Mapping) or schedule.get("schedule_kind") != "nonuniform":
            raise ValueError("非周期 TDM 虚拟阵列需要 schedule_kind=nonuniform")
        event_times = np.asarray(schedule.get("event_times_s"), dtype=float)
        event_tx = np.asarray(schedule.get("event_tx_indices"), dtype=int)
        if (
            event_times.ndim != 1
            or event_tx.shape != event_times.shape
            or event_times.size == 0
            or not np.isfinite(event_times).all()
            or np.any(np.diff(event_times) <= 0)
            or np.any(event_tx < -1)
        ):
            raise ValueError("非周期 TDM 的事件时间或 Tx 表无效")
        slots = np.searchsorted(event_times, block.pulse_times_s)
        if np.any(slots >= event_times.size) or not np.array_equal(
            event_times[slots], block.pulse_times_s
        ):
            raise ValueError("CPI 脉冲时间必须逐项存在于非周期 TDM 事件表")
        return schedule, event_tx[slots], event_times[slots]

    def process(self, block, state, context):
        """按 Tx 分组做实际时间 Doppler 投影，返回一个或多个虚拟空间快拍。"""
        if not block.channel_coherent or block.phase_convention not in {"receive", "conjugated"}:
            raise ValueError("非周期 TDM 虚拟阵列需要相干且已知相位约定的输入")
        rdm = context.get("rdm")
        if rdm is None or rdm.doppler_axis_hz is None:
            raise ValueError("非周期 TDM 虚拟阵列需要已完成的 Doppler 频率轴")
        r, d = int(context["range_bin"]), int(context["doppler_bin"])
        if not (0 <= r < block.data.shape[2] and 0 <= d < len(rdm.doppler_axis_hz)):
            raise ValueError("非周期 TDM 的 Doppler/距离索引超出范围")
        bins = (
            np.array([d], dtype=int)
            if self.mode == "rdm_cell"
            else np.arange(
                max(0, d - self.doppler_radius),
                min(rdm.data.shape[1], d + self.doppler_radius + 1),
                dtype=int,
            )
        )
        frequencies = np.asarray(rdm.doppler_axis_hz)[bins]
        schedule, tx_for_pulse, pulse_times = self._event_indices(block)
        tx_positions = np.asarray(schedule.get("tx_positions_m"), dtype=float)
        if (
            tx_positions.ndim != 2
            or tx_positions.shape[1] != 3
            or tx_positions.shape[0] == 0
            or not np.isfinite(tx_positions).all()
            or np.any(tx_for_pulse >= tx_positions.shape[0])
        ):
            raise ValueError("非周期 TDM 必须提供有限的 Tx 三维坐标")
        if any(c.kind != "rx" or c.position_m is None for c in block.channels):
            raise ValueError("非周期 TDM 虚拟阵列需要带物理坐标的 Rx 通道")
        rx_positions = np.asarray([c.position_m for c in block.channels], dtype=float)
        values = np.asarray(block.data[:, :, r], dtype=np.complex128)
        virtual = []
        virtual_channels = []
        groups = []
        for tx_index, tx_position in enumerate(tx_positions):
            selected = np.flatnonzero(tx_for_pulse == tx_index)
            if not selected.size:
                raise ValueError(f"Tx{tx_index} 在当前 CPI 没有有效事件，无法形成虚拟阵列")
            weights = _window(self.slow_window, selected.size)
            weight_sum = float(np.sum(weights))
            if weight_sum <= 0:
                raise ValueError("非周期 TDM Doppler 窗归一化因子必须为正")
            kernel = np.exp(-2j * np.pi * frequencies[:, None] * pulse_times[selected][None, :])
            projected = (
                np.einsum(
                    "mp,dp,p->md",
                    values[:, selected],
                    kernel,
                    weights,
                    optimize=True,
                )
                / weight_sum
            )
            for rx_index, channel in enumerate(block.channels):
                virtual.append(projected[rx_index, :])
                virtual_channels.append(
                    ChannelDescriptor(
                        f"tx{tx_index}/{channel.channel_id}",
                        "virtual",
                        tuple(tx_position + rx_positions[rx_index]),
                        channel.calibrated,
                    )
                )
            groups.append(
                {
                    "tx_index": int(tx_index),
                    "pulse_indices": selected.tolist(),
                    "pulse_times_s": pulse_times[selected].tolist(),
                    "n_events": int(selected.size),
                }
            )
        data = np.asarray(virtual, dtype=np.complex128)
        return SpatialSnapshots(
            data,
            tuple(virtual_channels),
            block.acquisition["fc_hz"],
            block.phase_convention,
            block.calibration["iq_unit"],
            (
                "nonuniform_tdm_doppler_cell"
                if bins.size == 1
                else "nonuniform_tdm_doppler_neighborhood"
            ),
            {
                "range_bin": r,
                "range_m": float(block.range_axis_m[r]),
                "doppler_bin": d,
                "doppler_bins": bins.tolist(),
                "doppler_hz": frequencies.tolist(),
                "event_groups": groups,
                "projection": "per_tx_nonuniform_dft",
                "window": self.slow_window,
                "normalization": "sum_of_window_weights",
            },
            bins.size == 1,
        )


def compensate_tdm_rdm(rdm, block):
    """以实际 Doppler Hz 消除 exp(j2πfdΔt)，不读取目标真值。

    适用于同一距离/Doppler 单元近似单速、Tx 间包络走动很小的窄带条件。
    速度混叠、同单元多速或大走动不能由这个相位因子消除。
    """
    offsets = np.asarray(block.acquisition["channel_time_offsets_s"], dtype=float)
    if offsets.shape != (rdm.data.shape[0],) or not np.isfinite(offsets).all():
        raise ValueError("TDM 时间偏移必须逐通道提供有限值")
    phase = np.exp(-2j * np.pi * offsets[:, None, None] * rdm.doppler_axis_hz[None, :, None])
    return RDMResult(rdm.data * phase, rdm.range_axis_m, rdm.velocity_axis_mps, rdm.doppler_axis_hz)
