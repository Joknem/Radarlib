"""有界跨 CPI 空间观测：每帧收集一次，选区与当前检测及仿真真值分离。"""

import json
from dataclasses import asdict, dataclass

import numpy as np

from .data import plain, readonly
from .spatial import SnapshotSelector, SpatialSnapshots, _indices


class SpatialSnapshotsUnavailable(ValueError):
    """当前检测没有足够历史空间观测；保留检测，不虚构零快拍或角度。"""

    def __init__(self, status, message, metadata):
        super().__init__(message)
        self.status, self.metadata = status, metadata


@dataclass(frozen=True)
class SpatialHistoryFrame:
    """一个处理后 CPI 的只读选区，data 为 (所选通道,列,所选距离)。"""

    frame_id: int
    data: np.ndarray
    validity: np.ndarray
    column_indices: np.ndarray
    column_values: np.ndarray
    start_s: float
    end_s: float

    def __post_init__(self):
        """历史只能存实际观测；无效样本仍通过掩码排除。"""
        x, valid = np.asarray(self.data), np.asarray(self.validity)
        indices, values = np.asarray(self.column_indices), np.asarray(self.column_values)
        if (
            type(self.frame_id) is not int
            or self.frame_id < 0
            or x.ndim != 3
            or 0 in x.shape
            or not np.iscomplexobj(x)
            or valid.shape != x.shape
            or valid.dtype != bool
            or not np.isfinite(x[valid]).all()
            or indices.shape != (x.shape[1],)
            or indices.dtype.kind not in "iu"
            or np.any(indices < 0)
            or np.any(np.diff(indices) <= 0)
            or values.shape != indices.shape
            or not np.isfinite(values).all()
            or np.any(np.diff(values) <= 0)
            or not np.isfinite([self.start_s, self.end_s]).all()
            or self.end_s < self.start_s
        ):
            raise ValueError("历史帧的复数维度、列坐标、有效区或时间无效")
        object.__setattr__(self, "data", readonly(np.where(valid, x, 0), complex))
        object.__setattr__(self, "validity", readonly(valid))
        object.__setattr__(self, "column_indices", readonly(indices, int))
        object.__setattr__(self, "column_values", readonly(values, float))


@dataclass(frozen=True)
class SpatialHistoryWindow:
    """本 CPI 可见的历史窗口，供快拍与背景参考选择完全相同的实际观测列。"""

    frames: tuple[SpatialHistoryFrame, ...]
    range_indices: tuple[int, ...]
    transition: str
    evicted_ids: tuple[int, ...]

    def __post_init__(self):
        """跨插件传递时固定容器，拒绝混合空间轴或重复帧标识。"""
        frames, ranges = tuple(self.frames), tuple(self.range_indices)
        _indices(ranges, np.iinfo(np.int64).max, "history.range_indices")
        if (
            not frames
            or not all(isinstance(f, SpatialHistoryFrame) for f in frames)
            or len({f.frame_id for f in frames}) != len(frames)
            or any(
                f.data.shape[0] != frames[0].data.shape[0] or f.data.shape[2] != len(ranges)
                for f in frames
            )
            or any(a.end_s >= b.start_s for a, b in zip(frames, frames[1:], strict=False))
        ):
            raise ValueError("历史窗口必须包含相同空间轴、严格时序且唯一的帧")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "range_indices", ranges)
        object.__setattr__(self, "evicted_ids", tuple(self.evicted_ids))

    def read(self, range_bin, selection):
        """按 frame_id 和实际列索引读取；任一所选样本无效则返回 None。"""
        if range_bin not in self.range_indices:
            raise ValueError("背景训练距离未包含在历史 ROI 中")
        r = self.range_indices.index(range_bin)
        frames = {f.frame_id: f for f in self.frames}
        ids = [item["frame_id"] for item in selection]
        if (
            not ids
            or any(i not in frames for i in ids)
            or any(a >= b for a, b in zip(ids, ids[1:], strict=False))
        ):
            raise ValueError("历史快拍必须引用窗口内严格递增且不重复的帧")
        parts = []
        for item in selection:
            frame = frames[item["frame_id"]]
            indices = _indices(
                item["column_indices"], int(frame.column_indices[-1]) + 1, "history.columns"
            )
            at = np.searchsorted(frame.column_indices, indices)
            if np.any(at >= len(frame.column_indices)) or not np.array_equal(
                frame.column_indices[at], indices
            ):
                raise ValueError("历史快拍引用了窗口之外的列")
            if not frame.validity[:, at, r].all():
                return None
            parts.append(frame.data[:, at, r])
        if not parts:
            raise ValueError("历史快拍选区不能为空")
        return readonly(np.concatenate(parts, axis=1))


@dataclass(frozen=True)
class HistorySnapshotSelector(SnapshotSelector):
    """在固定距离/频率网格上累积有界历史，要求用户确认窗口内空间平稳。

    range_indices 必须显式包含目标选区及可选背景训练区。历史仅用于空间
    二阶矩，不扩展 Doppler FFT；目标走动或转向会混入过去方向，需要在
    前置节点补偿或缩短窗口。各次运行独占状态，不根据检测成功才收集。
    """

    mode: str = "range_pulses"
    range_indices: tuple[int, ...] | None = None
    history_cpis: int = 4
    min_cpis: int = 2
    max_age_s: float = 0.1
    discontinuity: str = "reset"

    def __post_init__(self):
        """固定容量、最少历史和帧末年龄；不可把传输块大小当作 CPI 数。"""
        super().__post_init__()
        if self.range_indices is None:
            raise ValueError("历史快拍必须显式配置 range_indices ROI")
        indices = _indices(self.range_indices, np.iinfo(np.int64).max, "range_indices")
        object.__setattr__(self, "range_indices", tuple(int(i) for i in indices))
        if (
            type(self.history_cpis) is not int
            or type(self.min_cpis) is not int
            or not 1 <= self.min_cpis <= self.history_cpis
            or not np.isfinite(self.max_age_s)
            or self.max_age_s <= 0
            or self.discontinuity not in {"reset", "error"}
        ):
            raise ValueError("历史容量、就绪帧数、最大年龄或不连续策略无效")

    def describe(self):
        """声明恢复能力及每 CPI 一次的观测钩子；process 仅负责读取快拍。"""
        return {**super().describe(), "stateful": True, "checkpoint": True, "cpi_observer": True}

    def prepare(self, context):
        """新运行为空历史，绝不在共享配置对象中保存可变状态。"""
        return {"signature": None, "frames": [], "next_id": 0}

    def observe(self, block, state, context):
        """每 CPI 调用一次，包括没有检测的 CPI；返回本帧只读历史上下文。"""
        channels = _indices(self.channel_indices, block.data.shape[0], "channel_indices")
        ranges = _indices(self.range_indices, block.data.shape[2], "range_indices")
        if self.mode == "range_pulses":
            if "channel_time_offsets_s" in block.acquisition:
                raise ValueError("历史 range_pulses 不能混合未同步的 TDM 通道")
            columns = _indices(self.pulse_indices, block.data.shape[1], "pulse_indices")
            data = block.data[np.ix_(channels, columns, ranges)]
            valid = block.validity[np.ix_(channels, columns, ranges)]
            coordinates = block.pulse_times_s[columns]
        else:
            columns = np.arange(context["rdm"].data.shape[1])
            data = context["rdm"].data[np.ix_(channels, columns, ranges)]
            valid_ranges = block.validity[channels].all(axis=1)[:, ranges]
            valid = np.broadcast_to(valid_ranges[:, None, :], data.shape)
            coordinates = context["rdm"].doppler_axis_hz
        pri = float(f"{np.median(np.diff(block.pulse_times_s)):.12g}")
        signature = json.dumps(
            {
                "channels": [asdict(block.channels[i]) for i in channels],
                "ranges": block.range_axis_m[ranges].tolist(),
                "acquisition": plain(block.acquisition),
                "calibration": plain(block.calibration),
                "time_reference": plain(block.time_reference),
                "phase": block.phase_convention,
                "columns": columns.tolist(),
                "pri_s": pri,
                "doppler_hz": [float(f"{v:.12g}") for v in coordinates]
                if self.mode != "range_pulses"
                else None,
                "doppler_implementation": context.get("doppler_implementation"),
            },
            sort_keys=True,
        )
        frames, transition = list(state["frames"]), "continuous"
        old_ids = [f.frame_id for f in frames]
        if state["signature"] is None:
            transition = "initial"
        elif signature != state["signature"]:
            transition = "metadata_changed"
        elif frames:
            delta = block.pulse_times_s[0] - frames[-1].end_s
            if delta <= 0:
                raise ValueError("历史 CPI 时间重复或倒退；重新处理请创建新运行")
            if not np.isclose(delta, pri, rtol=1e-8, atol=1e-14):
                transition = "time_gap"
        if transition in {"metadata_changed", "time_gap"}:
            if self.discontinuity == "error":
                raise ValueError(f"空间历史不连续：{transition}")
            frames = []
        frame = SpatialHistoryFrame(
            state["next_id"],
            data,
            valid,
            columns,
            coordinates,
            float(block.pulse_times_s[0]),
            float(block.pulse_times_s[-1]),
        )
        frames.append(frame)
        frames = [f for f in frames if frame.end_s - f.end_s <= self.max_age_s][
            -self.history_cpis :
        ]
        state.update(signature=signature, frames=frames, next_id=frame.frame_id + 1)
        present = {f.frame_id for f in frames}
        return SpatialHistoryWindow(
            tuple(frames),
            self.range_indices,
            transition,
            tuple(i for i in old_ids if i not in present),
        )

    def process(self, block, state, context):
        """只读已收集窗口，重复检测同一距离时不会重复加入该 CPI。"""
        window = context.get("spatial_history")
        if not isinstance(window, SpatialHistoryWindow):
            raise ValueError("历史选择器需要每 CPI 的 observe 上下文")
        r, d = context["range_bin"], context["doppler_bin"]
        meta = {
            "retained_cpis": len(window.frames),
            "min_cpis": self.min_cpis,
            "transition": window.transition,
            "evicted_ids": list(window.evicted_ids),
            "stationarity_assumed": True,
            "range_alignment": "fixed_bin",
            "doppler_resolution_unchanged": True,
        }
        if r not in self.range_indices:
            raise SpatialSnapshotsUnavailable("outside_history_roi", "检测位于历史 ROI 外", meta)
        selected, rejected = [], []
        for frame in window.frames:
            columns = (
                frame.column_indices
                if self.mode == "range_pulses"
                else np.arange(
                    max(0, d - self.doppler_radius),
                    min(len(frame.column_indices), d + self.doppler_radius + 1),
                )
            )
            item = {
                "frame_id": frame.frame_id,
                "column_indices": columns.tolist(),
                "start_s": frame.start_s,
                "end_s": frame.end_s,
                "column_values": frame.column_values[
                    np.searchsorted(frame.column_indices, columns)
                ].tolist(),
            }
            if window.read(r, [item]) is None:
                rejected.append(frame.frame_id)
            else:
                selected.append(item)
        meta.update(
            used_cpis=len(selected),
            invalid_frame_ids=rejected,
            frames=selected,
            range_bin=int(r),
            range_m=float(block.range_axis_m[r]),
            column_coordinate="pulse_time_s" if self.mode == "range_pulses" else "doppler_hz",
            time_reference=plain(block.time_reference),
        )
        if len(selected) < self.min_cpis:
            raise SpatialSnapshotsUnavailable("history_warmup", "有效历史 CPI 数不足", meta)
        channels = _indices(self.channel_indices, block.data.shape[0], "channel_indices")
        return SpatialSnapshots(
            window.read(r, selected),
            tuple(block.channels[i] for i in channels),
            block.acquisition["fc_hz"],
            block.phase_convention,
            block.calibration["iq_unit"],
            "history_" + self.mode,
            {"history": meta},
            False,
        )

    def snapshot(self, state):
        """以 v2 二进制数组保存实际历史，避免逐个 JSON 数字的编码及摘要开销。

        节点算法、参数与观测不变；仅状态存储版本更新。数组自身及运行器外层
        均校验摘要，恢复时仍支持 v1 的实虚数字列表，不重新产生噪声。
        """
        from .checkpoint import encode_state

        frames = []
        for f in state["frames"]:
            frames.append(
                {
                    "frame_id": f.frame_id,
                    **{
                        name: encode_state(getattr(f, name))
                        for name in ("data", "validity", "column_indices", "column_values")
                    },
                    "start_s": f.start_s,
                    "end_s": f.end_s,
                }
            )
        return {
            "version": 2,
            "signature": state["signature"],
            "next_id": state["next_id"],
            "frames": frames,
        }

    def restore(self, saved):
        """读取 v1/v2，校验数组、容量、帧序与网格；拒绝未知存储版本。"""
        from .checkpoint import decode_state

        version = saved.get("version")
        if type(version) is not int or version not in {1, 2}:
            raise ValueError("空间历史检查点版本或容量不匹配")
        if len(saved["frames"]) > self.history_cpis:
            raise ValueError("空间历史检查点版本或容量不匹配")
        if type(saved["next_id"]) is not int or saved["next_id"] < 0:
            raise ValueError("空间历史检查点帧编号无效")
        frames = [
            SpatialHistoryFrame(
                f["frame_id"],
                np.asarray(f["real"]) + 1j * np.asarray(f["imag"])
                if version == 1
                else decode_state(f["data"]),
                *(
                    np.asarray(f[name]) if version == 1 else decode_state(f[name])
                    for name in ("validity", "column_indices", "column_values")
                ),
                f["start_s"],
                f["end_s"],
            )
            for f in saved["frames"]
        ]
        if frames:
            signature = json.loads(saved["signature"])
            shape = (len(signature["channels"]), len(signature["columns"]), len(self.range_indices))
            if (
                any(
                    f.data.shape != shape
                    or not np.array_equal(f.column_indices, signature["columns"])
                    for f in frames
                )
                or (
                    self.mode == "range_pulses"
                    and any(
                        f.column_values[0] < f.start_s or f.column_values[-1] > f.end_s
                        for f in frames
                    )
                )
                or frames[-1].frame_id >= saved["next_id"]
                or any(
                    a.frame_id >= b.frame_id or a.end_s >= b.start_s
                    for a, b in zip(frames, frames[1:], strict=False)
                )
            ):
                raise ValueError("空间历史检查点尺寸、顺序或时间不一致")
        elif saved["signature"] is not None or saved["next_id"] != 0:
            raise ValueError("空空间历史检查点不应携带已运行身份")
        return {"signature": saved["signature"], "frames": frames, "next_id": saved["next_id"]}
