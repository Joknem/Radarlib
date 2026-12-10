"""标准数据源与 JSON/NPY 容器；读取器不生成噪声、不推断设备参数。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .data import ChannelDescriptor, RangeProfileBlock, plain


@dataclass(frozen=True, slots=True)
class EndOfStream:
    """明确的数据结束状态，与空闲、错误和零回波区分。"""


END_OF_STREAM = EndOfStream()


@runtime_checkable
class Source(Protocol):
    """所有来源共用的生命周期；资源必须由 close 释放。"""

    def describe(self) -> dict:
        """返回阶段、能力和已知输入描述。"""
        ...

    def open(self, context=None) -> None:
        """开始一次读取会话。"""
        ...

    def read(self) -> RangeProfileBlock | EndOfStream:
        """读取一个传输块，传输块不要求等于 CPI。"""
        ...

    def close(self) -> None:
        """释放资源。"""
        ...


class MemorySource:
    """可重放的内存距离像源；切块不改变物理时间或观测值。"""

    def __init__(
        self, blocks: RangeProfileBlock | Iterable[RangeProfileBlock], *, block_pulses=None
    ):
        """接收一块或有限块序列，block_pulses 只改变传输粒度。"""
        self.blocks = (blocks,) if isinstance(blocks, RangeProfileBlock) else tuple(blocks)
        if not all(isinstance(b, RangeProfileBlock) for b in self.blocks):
            raise TypeError("MemorySource 仅接受 RangeProfileBlock")
        if block_pulses is not None and (
            isinstance(block_pulses, bool) or not isinstance(block_pulses, int) or block_pulses < 1
        ):
            raise ValueError("block_pulses 必须为正整数")
        self.block_pulses = block_pulses
        self._iterator = None

    def describe(self):
        """声明可重新打开与标准距离像阶段。"""
        return {
            "source": "memory",
            "stage": "complex_range_profile",
            "restartable": True,
            "pulses": sum(b.data.shape[1] for b in self.blocks),
        }

    def open(self, context=None):
        """从首块开始；不复用上一任务的游标。"""
        self._iterator = self._chunks()

    def _chunks(self):
        for block in self.blocks:
            size = self.block_pulses or block.data.shape[1]
            for start in range(0, block.data.shape[1], size):
                yield block.slice_pulses(start, min(start + size, block.data.shape[1]))

    def read(self):
        """返回下一块，未打开时明确报错。"""
        if self._iterator is None:
            raise RuntimeError("数据源尚未 open")
        return next(self._iterator, END_OF_STREAM)

    def close(self):
        """关闭当前游标；内存所有权仍属于数据源。"""
        if self._iterator is not None:
            self._iterator.close()
        self._iterator = None


class SimulationSource:
    """完整仿真前端生成一次有限观测，再按任意传输粒度交付。

    radar 的 n_pulses/n_chirps 指整次采集长度，CPI 在 RadarRun 中另行指定。
    绝对时序与窗口 SNR 因而不受传输块大小影响。当前前端整次生成，
    内存上界由采集长度决定；不宣称已经具备任意长度流式回波生成。
    """

    def __init__(
        self,
        radar,
        scene,
        *,
        block_pulses=None,
        record_boundary=None,
        record_frontend=None,
        **options,
    ):
        """接收显式物理配置；options 传给 radar.acquire。"""
        self.radar, self.scene, self.options = radar, scene, dict(options)
        self.block_pulses, self.record_boundary = block_pulses, record_boundary
        self.record_frontend = dict(record_frontend or {})
        if set(self.record_frontend) - {"noise", "mixing", "receiver"}:
            raise ValueError("前端观测保存边界支持 noise、mixing、receiver")
        if self.record_frontend:
            self.options["retain_frontend"] = True
        self.evaluation = None
        self._source = None

    def describe(self):
        """说明来源，实际执行仍由共同协议约束。"""
        plan = self.frontend_preflight()
        return {
            "source": "simulation",
            "stage": "complex_range_profile",
            "restartable": all(
                not s["stateful"] or s.get("replay_safe", False) for s in plan["steps"].values()
            ),
            "frontend": plan,
            "generation": "finite_acquisition",
            "requested_backend": self.options.get("backend", "reference"),
            "backend": None if self.evaluation is None else self.evaluation.backend,
        }

    def frontend_preflight(self):
        """数据生成前检查完整前端节点；不执行用户 prepare/process。"""
        from .frontend import FrontendPipeline

        options = dict(self.options)
        pipeline = options.pop("frontend", FrontendPipeline())
        return pipeline.preflight(
            self.radar, streaming=isinstance(self, StreamingSimulationSource), **options
        )

    def _frontend_session(self, options, *, checkpoint=None):
        from .frontend import FrontendPipeline

        options = dict(options)
        pipeline = options.pop("frontend", FrontendPipeline())
        return pipeline.session(
            self.radar,
            self.scene,
            streaming=isinstance(self, StreamingSimulationSource),
            checkpoint=checkpoint,
            **options,
        )

    def open(self, context=None):
        """完整生成至距离处理边界，记录可选真值附件但不传入后端。"""
        self.close()
        if self.options.get("noise") is not None and self.options.get("noise_seed") is None:
            self.options["noise_seed"] = int(np.random.SeedSequence().entropy)
        self.evaluation = self.radar.acquire(self.scene, **self.options)
        block = self.evaluation.range_profiles
        if self.record_frontend:
            from .frontend_io import _record_identity, save_frontend_record

            identities = {}
            for boundary, path in self.record_frontend.items():
                save_frontend_record(path, self.evaluation.frontend_captures[boundary])
                identities.update(_record_identity(path))
            block = replace(block, provenance={**block.provenance, "frontend_records": identities})
        if self.record_boundary is not None:
            save_recording(
                self.record_boundary,
                [block],
                block_pulses=self.block_pulses,
                metadata={"simulation": simulation_description(self)},
            )
        self._source = MemorySource(block, block_pulses=self.block_pulses)
        self._source.open(context)

    def read(self):
        """交付实际距离像观测，不附带 Scene 或精确信噪声。"""
        if self._source is None:
            raise RuntimeError("仿真源尚未 open")
        return self._source.read()

    def close(self):
        """释放传输游标；评估结果由调用者决定保留。"""
        if self._source is not None:
            self._source.close()
        self._source = None


class StreamingSimulationSource(SimulationSource):
    """径向与三维/刚体的有界工作区前端，按绝对发射表分批生成。

    窗口/选区 SNR 先做无噪声全局参考遍历，再采用固定功率与具名
    Philox 流生成观测。代价是两遍前端计算；传输粒度不会重新标定噪声。
    memory_budget_bytes 控制前端工作数组估算，不包含外部处理器/输出缓存。
    """

    def __init__(self, radar, scene, *, memory_budget_bytes=64 * 1024**2, **kwargs):
        """按实际传播采样网格估算工作区，连续模式包含 PRI 空闲样本。"""
        from .frontend import FrontendPipeline, WaveformStage
        from .frontend_data import _base
        from .geometric_radar import GeometricRadar
        from .radar import FMCWRadar, PulsedLFMRadar

        if not isinstance(radar, (PulsedLFMRadar, FMCWRadar, GeometricRadar)):
            raise ValueError("流式前端需要径向或三维 PD/FMCW 雷达")
        super().__init__(radar, scene, **kwargs)
        base = _base(radar)
        m = (
            len(radar.rx_array.positions_m)
            if isinstance(radar, GeometricRadar)
            else 1
            if radar.rx_array is None
            else radar.rx_array.n_elements
        )
        fast = (
            base.n_fast_samples
            if isinstance(base, PulsedLFMRadar)
            else int(np.ceil(base.chirp_duration_s * base.fs_adc_hz))
        )
        waveform = self.options.get("frontend", FrontendPipeline()).resolved_steps(radar)[
            "waveform"
        ]
        if isinstance(waveform, WaveformStage) and waveform.sample_full_period:
            period = base.pri_s if isinstance(base, PulsedLFMRadar) else base.chirp_period_s
            fast = int(round(period * base.fs_adc_hz))
        self.total = base.n_pulses if isinstance(base, PulsedLFMRadar) else base.n_chirps
        self.capacity = int(memory_budget_bytes) // (m * fast * 16 * 64)
        self.input_samples_per_period = fast
        if self.capacity < 1:
            raise ValueError("前端内存预算不足以容纳一个脉冲的工作数组")
        self.capacity = min(self.capacity, self.block_pulses or self.capacity)
        if self.capacity < 1:
            raise ValueError("block_pulses 必须为正整数")
        self.memory_budget_bytes = memory_budget_bytes
        self._iterator = self._writer = None
        self._frontend_writers = {}
        self._frontend = None
        self._next_pulse = 0
        self.global_noise_reference = None

    def _checkpoint_identity(self):
        from .checkpoint import configuration_identity

        options = {
            k: v
            for k, v in self.options.items()
            if k not in {"noise_seed", "frontend", "retain_components", "retain_frontend"}
        }
        options.setdefault("noise_stream", "receiver")
        return {
            "acquisition_version": 1,
            "physics": configuration_identity(
                {"radar": self.radar, "scene": self.scene, "options": options}
            ),
            "frontend": configuration_identity(self.frontend_preflight()),
        }

    def _direct_capability(self):
        try:
            self._checkpoint_identity()
            from .frontend import FrontendPipeline

            steps = self.options.get("frontend", FrontendPipeline()).resolved_steps(self.radar)
            for name, stage in steps.items():
                if stage.describe()["stateful"] and (
                    not stage.describe().get("checkpoint")
                    or not all(
                        callable(getattr(stage, attr, None)) for attr in ("snapshot", "restore")
                    )
                ):
                    return False, f"前端 {name} 没有直接恢复契约"
            return True, None
        except ValueError as exc:
            return False, str(exc)

    def describe(self):
        """说明绝对索引噪声版本与生成粒度。"""
        direct, reason = self._direct_capability()
        return {
            **super().describe(),
            "generation": "absolute_pulse_chunks",
            "random_algorithm": "Philox-pulse-v1",
            "chunk_pulses": self.capacity,
            "workspace_budget_bytes": self.memory_budget_bytes,
            "input_samples_per_period": self.input_samples_per_period,
            "global_noise_reference": self.global_noise_reference,
            "direct_checkpoint": direct,
            "direct_checkpoint_unavailable": reason,
        }

    def open(self, context=None):
        """全局 SNR 参考只解析一次；重开复用已记录的种子。"""
        self._open(context)

    def _open(self, context=None, saved=None):
        from .noise import SNRNoise

        self.close()
        if self.options.get("noise_seed") is None:
            self.options["noise_seed"] = int(np.random.SeedSequence().entropy)
        self.options.setdefault("noise_stream", "receiver")
        options = dict(self.options)
        options["retain_components"] = False
        self.global_noise_reference = None if saved is None else saved["global_noise_reference"]
        noise = options.get("noise")
        if isinstance(noise, SNRNoise) and noise.reference in {"window", "mask"}:
            if saved is None:
                accumulated, count = 0.0, 0
                with self._frontend_session({**options, "noise": None}) as clean:
                    for start in range(0, self.total, self.capacity):
                        length = min(self.capacity, self.total - start)
                        result = clean.acquire(
                            pulse_start=start, pulse_count=length, retain_components=True
                        )
                        data = result.components["rx_baseband"].signal
                        mask = None
                        if noise.reference == "mask":
                            expected = (*data.shape[:-2], self.total, data.shape[-1])
                            if noise.reference_mask.shape != expected:
                                raise ValueError("全局 SNR 选区与完整接收形状不符")
                            mask = noise.reference_mask[..., start : start + length, :]
                        # 固定绝对脉冲求和顺序，参考功率不随传输块变化。
                        for pulse in range(length):
                            values = data[..., pulse, :]
                            if mask is not None:
                                values = values[mask[..., pulse, :]]
                            accumulated += float(np.sum(abs(values) ** 2))
                            count += values.size
                self.global_noise_reference = {
                    "original_scope": noise.reference,
                    "power": accumulated / count,
                    "samples": count,
                }
            if (
                self.global_noise_reference is None
                or self.global_noise_reference["original_scope"] != noise.reference
            ):
                raise ValueError("检查点缺少匹配的全局 SNR 参考")
            reference = self.global_noise_reference["power"]
            options["noise"] = SNRNoise(
                snr_db=noise.snr_db,
                reference="fixed",
                reference_power=reference,
                power_unit="W" if options.get("link_budget") else "normalized",
            )
        self._next_pulse = 0 if saved is None else saved["next_pulse"]
        try:
            if self.record_frontend:
                from .frontend_stream import FrontendRecordingWriter

                for boundary, path in self.record_frontend.items():
                    self._frontend_writers[boundary] = (
                        FrontendRecordingWriter(path)
                        if saved is None
                        else FrontendRecordingWriter.restore(saved["frontend_writers"][boundary])
                    )
            if self.record_boundary is not None:
                self._writer = (
                    RecordingWriter(
                        self.record_boundary,
                        metadata={
                            "simulation": simulation_description(self),
                            "global_noise_reference": self.global_noise_reference,
                        },
                    )
                    if saved is None
                    else RecordingWriter.restore(saved["range_writer"])
                )
            self._frontend = self._frontend_session(
                options, checkpoint=None if saved is None else saved["frontend"]
            )
            self._iterator = self._generate(options)
        except BaseException:
            self.close()
            raise

    def _generate(self, options):
        with self._frontend as frontend:
            for start in range(self._next_pulse, self.total, self.capacity):
                self.evaluation = frontend.acquire(
                    pulse_start=start,
                    pulse_count=min(self.capacity, self.total - start),
                    retain_components=options.get("retain_components", False),
                    retain_frontend=options.get("retain_frontend", False),
                )
                block = self.evaluation.range_profiles
                if self._frontend_writers:
                    identities = {
                        name: writer.append(self.evaluation.frontend_captures[name])
                        for name, writer in self._frontend_writers.items()
                    }
                    block = replace(
                        block,
                        provenance={**block.provenance, "frontend_pulse_records": identities},
                    )
                self._next_pulse = start + block.data.shape[1]
                yield block

    def snapshot(self):
        """保存下一生成位置、实际节点状态、随机身份和已写入的记录尾部。"""
        if self._frontend is None or self._frontend.closed:
            raise RuntimeError("直接采集检查点需要处于已读取块的打开会话")
        return {
            "schema_version": 1,
            "identity": self._checkpoint_identity(),
            "next_pulse": self._next_pulse,
            "noise_seed": self.options["noise_seed"],
            "global_noise_reference": self.global_noise_reference,
            "frontend": self._frontend.snapshot(),
            "range_writer": None if self._writer is None else self._writer.snapshot(),
            "frontend_writers": {
                name: writer.snapshot() for name, writer in self._frontend_writers.items()
            },
        }

    def restore(self, saved, context=None):
        """从块后状态继续生成；不重演物理前缀，也不重算全局 SNR 标定。"""
        from .checkpoint import configuration_identity
        from .frontend_stream import _hash_value

        if (
            type(saved.get("schema_version")) is not int
            or saved["schema_version"] != 1
            or _hash_value(configuration_identity(saved["identity"]))
            != _hash_value(self._checkpoint_identity())
            or type(saved["next_pulse"]) is not int
            or not 0 <= saved["next_pulse"] <= self.total
            or type(saved["noise_seed"]) is not int
            or saved["noise_seed"] < 0
        ):
            raise ValueError("采集检查点的版本、物理配置或位置不匹配")
        if self.options.get("noise_seed") not in (None, saved["noise_seed"]):
            raise ValueError("采集检查点的噪声种子与配置不同")
        paths = {name: str(Path(path).resolve()) for name, path in self.record_frontend.items()}
        saved_paths = {name: item["path"] for name, item in saved["frontend_writers"].items()}
        range_path = (
            None if self.record_boundary is None else str(Path(self.record_boundary).resolve())
        )
        saved_range = None if saved["range_writer"] is None else saved["range_writer"]["path"]
        if paths != saved_paths or range_path != saved_range:
            raise ValueError("恢复采集时记录路径/边界必须与检查点一致")
        self.options["noise_seed"] = saved["noise_seed"]
        self._open(context, saved)

    def read(self):
        """产生下一绝对脉冲块，正常结束时才提交记录完成标记。"""
        if self._iterator is None:
            raise RuntimeError("仿真源尚未 open")
        try:
            block = next(self._iterator, END_OF_STREAM)
            if isinstance(block, EndOfStream):
                for writer in self._frontend_writers.values():
                    writer.finish()
                self._frontend_writers = {}
            if self._writer is not None:
                if isinstance(block, EndOfStream):
                    self._writer.finish()
                    self._writer = None
                else:
                    self._writer.append(block)
            return block
        except BaseException:
            self.close()
            raise

    def close(self):
        """释放当前工作数组；提前停止留下 INCOMPLETE，而不伪造完整记录。"""
        try:
            if self._iterator is not None:
                self._iterator.close()
        finally:
            try:
                if self._frontend is not None:
                    self._frontend.close()
            finally:
                for writer in self._frontend_writers.values():
                    writer.close()
                self._frontend_writers = {}
                self._iterator = self._writer = None
                self._frontend = None
            self.evaluation = None


def simulation_description(source):
    """保存仿真参数供复现，复系数显式使用实虚部，不使用 pickle。"""

    def convert(value):
        from .frontend import FrontendPipeline

        if isinstance(value, FrontendPipeline):
            return convert(value.describe())
        if isinstance(value, complex):
            return {"real": value.real, "imag": value.imag}
        if isinstance(value, np.ndarray):
            return convert(value.tolist())
        if hasattr(value, "__dataclass_fields__"):
            return convert(asdict(value))
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [convert(v) for v in value]
        if isinstance(value, np.generic):
            return convert(value.item())
        if value is None or isinstance(value, (str, float, int, bool)):
            return value
        return {
            "external_type": f"{type(value).__module__}:{type(value).__qualname__}",
            "requires_external_code": True,
        }

    return convert(
        {
            "radar_type": type(source.radar).__name__,
            "radar": source.radar,
            "scene": source.scene,
            "options": source.options,
        }
    )


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_write(path, value):
    """以原子替换提交 JSON，未完成文件不会成为正式清单。"""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def block_metadata(block):
    """序列化采集语义；数组以独立 NPY 保存。"""
    return {
        "schema_version": block.schema_version,
        "stage": block.stage,
        "channels": [asdict(c) for c in block.channels],
        "phase_convention": block.phase_convention,
        "pulse_coherent": block.pulse_coherent,
        "channel_coherent": block.channel_coherent,
        **{
            name: plain(getattr(block, name))
            for name in ("acquisition", "calibration", "time_reference", "provenance")
        },
    }


class RecordingWriter:
    """追加只读块，最后提交清单；拒绝覆盖已有实验目录。"""

    def __init__(self, path, *, metadata=None):
        """立即保留新目录，异常退出只保留明确未完成的采集。"""
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "INCOMPLETE").write_text("采集尚未完成\n", encoding="utf-8")
        self.block_count = self.pulse_count = 0
        self.max_shape = [0, 0, 0]
        self.max_itemsize = 0
        self.max_metadata_bytes = 0
        self._index_digest = hashlib.sha256()
        (self.path / "blocks.jsonl").touch(exist_ok=False)
        self.metadata = metadata or {}
        self.finished = False

    def append(self, block):
        """保存一个块及所有坐标与掩码，校验摘要覆盖数组和元数据。"""
        if self.finished:
            raise RuntimeError("记录已结束")
        index = self.block_count
        entry = {"arrays": {}, "pulse_start": self.pulse_count, "pulse_count": block.data.shape[1]}
        for name in ("data", "range_axis_m", "pulse_times_s", "validity"):
            filename = f"{index:08d}_{name}.npy"
            path = self.path / filename
            with path.open("xb") as stream:
                np.save(stream, getattr(block, name), allow_pickle=False)
            entry["arrays"][name] = {"file": filename, "sha256": _digest(path)}
        metadata_file = self.path / f"{index:08d}_metadata.json"
        _json_write(metadata_file, block_metadata(block))
        entry["metadata"] = {"file": metadata_file.name, "sha256": _digest(metadata_file)}
        encoded = (json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        with (self.path / "blocks.jsonl").open("ab") as stream:
            stream.write(encoded)
        self._index_digest.update(encoded)
        self.block_count += 1
        self.pulse_count += block.data.shape[1]
        self.max_shape = [max(a, b) for a, b in zip(self.max_shape, block.data.shape, strict=True)]
        self.max_itemsize = max(self.max_itemsize, block.data.itemsize)
        self.max_metadata_bytes = max(self.max_metadata_bytes, metadata_file.stat().st_size)

    def finish(self):
        """所有块成功后提交完成清单。"""
        if self.finished:
            return self.path
        from .record_index import write_pulse_index

        pulse_index = write_pulse_index(self.path, self.block_count, self.pulse_count)
        _json_write(
            self.path / "manifest.json",
            {
                "format": "radarforge-recording",
                "schema_version": 2,
                "complete": True,
                "block_count": self.block_count,
                "index": {"file": "blocks.jsonl", "sha256": self._index_digest.hexdigest()},
                "pulse_index": {
                    "format": "pulse-offsets-v1",
                    "file": pulse_index.name,
                    "sha256": _digest(pulse_index),
                },
                "layout": {
                    "max_shape": self.max_shape,
                    "max_itemsize": self.max_itemsize,
                    "pulses": self.pulse_count,
                    "max_metadata_bytes": self.max_metadata_bytes,
                },
                "metadata": self.metadata,
            },
        )
        (self.path / "INCOMPLETE").unlink()
        self.finished = True
        return self.path

    def snapshot(self):
        """记录已提交索引尾部；恢复不重新计算此前的回波或 DSP。"""
        return {
            "path": str(self.path.resolve()),
            "block_count": self.block_count,
            "pulse_count": self.pulse_count,
            "max_shape": self.max_shape,
            "max_itemsize": self.max_itemsize,
            "max_metadata_bytes": self.max_metadata_bytes,
            "metadata": self.metadata,
            "index_sha256": self._index_digest.hexdigest(),
        }

    @classmethod
    def restore(cls, saved):
        """只恢复与检查点完全相同的文件尾部；多写出的后缀须先独立处理。"""
        path = Path(saved["path"])
        digest, count = hashlib.sha256(), 0
        with (path / "blocks.jsonl").open("rb") as stream:
            for line in stream:
                digest.update(line)
                count += 1
        if digest.hexdigest() != saved["index_sha256"] or count != saved["block_count"]:
            raise ValueError("距离像记录尾部与检查点不一致；不能覆盖或丢弃已有后缀")
        if not (path / "INCOMPLETE").exists() and not (path / "manifest.json").exists():
            raise ValueError("距离像记录缺少完成状态")
        result = cls.__new__(cls)
        result.path, result._index_digest = path, digest
        for name in (
            "block_count",
            "pulse_count",
            "max_shape",
            "max_itemsize",
            "max_metadata_bytes",
            "metadata",
        ):
            setattr(result, name, saved[name])
        result.finished = not (path / "INCOMPLETE").exists()
        if result.finished:
            source = RecordedSource(path)
            source.describe()
            if source._manifest["index"]["sha256"] != digest.hexdigest():
                raise ValueError("完成记录的索引与检查点不一致")
        return result


def save_recording(path, blocks, *, block_pulses=None, metadata=None):
    """保存有限观测流；任一失败保留 INCOMPLETE 供诊断，不自动删除用户数据。"""
    writer = RecordingWriter(path, metadata=metadata)
    MemorySource((), block_pulses=block_pulses)  # 只验证粒度，不把生成器转换成 tuple。
    for block in (blocks,) if isinstance(blocks, RangeProfileBlock) else blocks:
        if not isinstance(block, RangeProfileBlock):
            raise TypeError("save_recording 需要距离像观测流")
        size = block_pulses or block.data.shape[1]
        for start in range(0, block.data.shape[1], size):
            writer.append(block.slice_pulses(start, min(start + size, block.data.shape[1])))
    return writer.finish()


def save_numpy_range_profile(path, block, *, metadata=None):
    """保存单个 NPY 复数距离像适配目录。

    该格式面向未来设备适配器的中间交付边界：设备解析器只需把样本整理为
    ``RangeProfileBlock``，再调用本函数即可获得带 SHA-256 校验的目录。它不
    猜测设备原始字节序、通道顺序或距离坐标；这些事实必须已经写入 block 的
    元数据。与标准分块记录相比，这个格式把四个数组各保存一次，适合导入
    预览和小型外部数据转换，不替代长记录的 v2 分块容器。
    """
    if not isinstance(block, RangeProfileBlock):
        raise TypeError("save_numpy_range_profile 需要 RangeProfileBlock")
    root = Path(path)
    root.mkdir(parents=True, exist_ok=False)
    (root / "INCOMPLETE").write_text("NPY 距离像适配尚未完成\n", encoding="utf-8")
    try:
        arrays = {
            "data": block.data,
            "range_axis_m": block.range_axis_m,
            "pulse_times_s": block.pulse_times_s,
            "validity": block.validity,
        }
        descriptions = {}
        for name, array in arrays.items():
            file = root / f"{name}.npy"
            with file.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            descriptions[name] = {"file": file.name, "sha256": _digest(file)}
        _json_write(
            root / "manifest.json",
            {
                "format": "radarforge-numpy-range-profile",
                "schema_version": 1,
                "complete": True,
                "arrays": descriptions,
                "metadata": block_metadata(block),
                "user_metadata": {} if metadata is None else metadata,
            },
        )
        (root / "INCOMPLETE").unlink()
    except BaseException:
        # 保留目录和 INCOMPLETE 标记，方便诊断；下次应使用新的目标目录。
        raise
    return root


class NumpyRangeProfileSource:
    """读取显式元数据的 NPY 复数距离像目录。

    目录由 ``save_numpy_range_profile`` 或外部设备适配器生成，必须包含
    ``manifest.json``、``data.npy``、``range_axis_m.npy``、
    ``pulse_times_s.npy`` 和 ``validity.npy``。所有数组都以
    ``allow_pickle=False`` 打开，并在交付前校验摘要、shape、dtype、坐标和
    ``RangeProfileBlock`` 阶段。该来源只负责导入已完成距离处理的观测，不执行
    脉压、Range FFT、噪声生成或设备参数推断。
    """

    def __init__(self, path, *, block_pulses=None):
        """指定适配目录；``block_pulses`` 只改变交付块大小。"""
        self.path = Path(path)
        if block_pulses is not None and (
            isinstance(block_pulses, bool) or not isinstance(block_pulses, int) or block_pulses < 1
        ):
            raise ValueError("block_pulses 必须为正整数")
        self.block_pulses = block_pulses
        self._iterator = None
        self._arrays = None
        self._metadata = None
        self._manifest = None
        self._manifest_digest = None
        self.next_pulse = 0

    def _file(self, description):
        """限制清单路径在适配目录内，并校验 SHA-256。"""
        if (
            not isinstance(description, dict)
            or set(description) != {"file", "sha256"}
            or not isinstance(description["file"], str)
            or not isinstance(description["sha256"], str)
        ):
            raise ValueError("NPY 适配清单的数组描述必须含 file 和 sha256")
        file = (self.path / description["file"]).resolve()
        if file.parent != self.path.resolve() or _digest(file) != description["sha256"]:
            raise ValueError("NPY 适配文件路径或完整性校验失败")
        return file

    def _load(self):
        """加载清单和只读 memmap，并检查完整距离像协议。"""
        if (self.path / "INCOMPLETE").exists():
            raise ValueError("NPY 距离像适配尚未完成，不能作为完整观测")
        manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if (
            manifest.get("format") != "radarforge-numpy-range-profile"
            or type(manifest.get("schema_version")) is not int
            or manifest.get("schema_version") != 1
            or manifest.get("complete") is not True
        ):
            raise ValueError("不支持的 NPY 距离像格式、版本或未完成清单")
        arrays = manifest.get("arrays")
        if not isinstance(arrays, dict) or set(arrays) != {
            "data",
            "range_axis_m",
            "pulse_times_s",
            "validity",
        }:
            raise ValueError("NPY 距离像必须声明 data、range_axis_m、pulse_times_s 和 validity")
        mapped = {
            name: np.load(self._file(description), mmap_mode="r", allow_pickle=False)
            for name, description in arrays.items()
        }
        data = mapped["data"]
        if (
            data.ndim != 3
            or 0 in data.shape
            or data.dtype
            not in (
                np.dtype("complex64"),
                np.dtype("complex128"),
            )
        ):
            raise ValueError("NPY data 必须为非空 complex64/complex128 (M,P,R) 数组")
        if (
            mapped["range_axis_m"].shape != (data.shape[2],)
            or mapped["pulse_times_s"].shape != (data.shape[1],)
            or mapped["validity"].shape != data.shape
            or mapped["validity"].dtype != bool
        ):
            raise ValueError("NPY 距离像坐标、有效性或样本 shape 不一致")
        metadata = dict(manifest.get("metadata", {}))
        if not isinstance(metadata.get("channels"), list):
            raise ValueError("NPY 适配元数据必须声明 channels")
        metadata["channels"] = tuple(
            ChannelDescriptor(**channel) for channel in metadata["channels"]
        )
        # 用首个脉冲构造一次协议对象，统一检查阶段、坐标、单位与相干声明。
        RangeProfileBlock(
            data=data[:, :1],
            range_axis_m=mapped["range_axis_m"],
            pulse_times_s=mapped["pulse_times_s"][:1],
            validity=mapped["validity"][:, :1],
            **metadata,
        )
        self._manifest = manifest
        self._metadata = metadata
        self._arrays = mapped
        self._manifest_digest = _digest(self.path / "manifest.json")

    def describe(self):
        """返回导入预览：shape、dtype、轴范围、相干性和用户元数据。"""
        self.close()
        self._load()
        data = self._arrays["data"]
        return {
            "source": "numpy_range_profile",
            "format": self._manifest["format"],
            "schema_version": self._manifest["schema_version"],
            "stage": "complex_range_profile",
            "restartable": True,
            "random_access": True,
            "direct_checkpoint": False,
            "shape": list(data.shape),
            "dtype": data.dtype.str,
            "pulses": int(data.shape[1]),
            "range_bins": int(data.shape[2]),
            "channels": [asdict(channel) for channel in self._metadata["channels"]],
            "phase_convention": self._metadata["phase_convention"],
            "pulse_coherent": self._metadata["pulse_coherent"],
            "channel_coherent": self._metadata["channel_coherent"],
            "acquisition": plain(self._metadata["acquisition"]),
            "calibration": plain(self._metadata["calibration"]),
            "user_metadata": self._manifest.get("user_metadata", {}),
            "path": str(self.path),
        }

    def inspect(self):
        """返回面向设备适配的导入诊断，不改变观测数据。

        ``describe()`` 只报告清单和协议字段；本方法进一步扫描有效样本的幅度、
        距离/时间轴和通道间复数相位一致性。扫描按脉冲分块进行，不把整个 memmap
        复制到 Python 堆。缺少载频、阵元坐标或相位约定不会伪造默认值，而是写入
        ``missing_fields`` 并降低对应能力标记。
        """
        description = self.describe()
        data = self._arrays["data"]
        validity = self._arrays["validity"]
        ranges = np.asarray(self._arrays["range_axis_m"], dtype=float)
        times = np.asarray(self._arrays["pulse_times_s"], dtype=float)
        channels = self._metadata["channels"]
        channel_count, pulse_count, range_count = data.shape

        def axis_summary(axis, *, uniform_rtol, uniform_atol):
            """将一维物理轴压缩成可保存的范围、步长和均匀性摘要。"""
            differences = np.diff(axis)
            reference = float(np.median(differences)) if differences.size else None
            uniform = bool(
                differences.size == 0
                or np.allclose(differences, reference, rtol=uniform_rtol, atol=uniform_atol)
            )
            return {
                "start": float(axis[0]),
                "stop": float(axis[-1]),
                "count": int(axis.size),
                "uniform": uniform,
                "spacing_median": reference,
                "spacing_min": None if not differences.size else float(differences.min()),
                "spacing_max": None if not differences.size else float(differences.max()),
            }

        valid_total = 0
        sum_power = 0.0
        amplitude_min = np.inf
        amplitude_max = 0.0
        per_channel = [
            {
                "channel_id": channel.channel_id,
                "valid_samples": 0,
                "sum_power": 0.0,
                "min": np.inf,
                "max": 0.0,
            }
            for channel in channels
        ]
        if channel_count <= 32:
            pairs = [
                (left, right)
                for left in range(channel_count)
                for right in range(left + 1, channel_count)
            ]
            pair_selection = "all_pairs"
        else:
            pairs = list(zip(range(channel_count - 1), range(1, channel_count), strict=True))
            pair_selection = "adjacent_pairs_only"
        cross = {pair: 0j for pair in pairs}
        pair_power = {pair: [0.0, 0.0, 0] for pair in pairs}
        for start in range(0, pulse_count, 256):
            stop = min(start + 256, pulse_count)
            values = np.asarray(data[:, start:stop])
            masks = np.asarray(validity[:, start:stop])
            for channel_index in range(channel_count):
                samples = values[channel_index][masks[channel_index]]
                if not samples.size:
                    continue
                powers = np.abs(samples) ** 2
                stats = per_channel[channel_index]
                stats["valid_samples"] += int(samples.size)
                stats["sum_power"] += float(np.sum(powers, dtype=float))
                stats["min"] = min(float(stats["min"]), float(np.min(np.abs(samples))))
                stats["max"] = max(float(stats["max"]), float(np.max(np.abs(samples))))
            valid_total += int(np.count_nonzero(masks))
            block_samples = values[masks]
            if block_samples.size:
                block_power = np.abs(block_samples) ** 2
                sum_power += float(np.sum(block_power, dtype=float))
                amplitude_min = min(float(amplitude_min), float(np.min(np.abs(block_samples))))
                amplitude_max = max(float(amplitude_max), float(np.max(np.abs(block_samples))))
            for pair in pairs:
                left, right = pair
                common = masks[left] & masks[right]
                if not np.any(common):
                    continue
                left_values = values[left][common]
                right_values = values[right][common]
                pair_power[pair][0] += float(np.sum(np.abs(left_values) ** 2, dtype=float))
                pair_power[pair][1] += float(np.sum(np.abs(right_values) ** 2, dtype=float))
                pair_power[pair][2] += int(left_values.size)
                cross[pair] += np.vdot(left_values, right_values)

        phase_pairs = []
        for left, right in pairs:
            left_power, right_power, count = pair_power[(left, right)]
            denominator = np.sqrt(left_power * right_power)
            coherence = (
                None
                if count == 0 or denominator == 0
                else float(abs(cross[(left, right)]) / denominator)
            )
            phase_pairs.append(
                {
                    "channel_i": channels[left].channel_id,
                    "channel_j": channels[right].channel_id,
                    "samples": count,
                    "coherence": coherence,
                    "mean_phase_rad": None
                    if coherence is None
                    else float(np.angle(cross[(left, right)])),
                    "circular_std_rad": (
                        None
                        if coherence is None
                        else float(np.sqrt(max(0.0, -2.0 * np.log(max(coherence, 1e-15)))))
                    ),
                }
            )
        missing_fields = []
        if description["phase_convention"] == "unknown":
            missing_fields.append("phase_convention")
        if description["acquisition"].get("fc_hz") is None:
            missing_fields.append("acquisition.fc_hz")
        if any(channel.position_m is None for channel in channels):
            missing_fields.append("channels[].position_m")
        warnings = []
        range_info = axis_summary(ranges, uniform_rtol=1e-8, uniform_atol=1e-10)
        pulse_info = axis_summary(times, uniform_rtol=1e-8, uniform_atol=1e-14)
        if not range_info["uniform"]:
            warnings.append("距离轴非均匀；距离 FFT 或分数格补偿不能直接使用")
        if not pulse_info["uniform"]:
            warnings.append("脉冲时间非均匀；普通 Doppler FFT 不能直接使用")
        if not description["pulse_coherent"]:
            warnings.append("pulse_coherent=false；不启用相干 Doppler")
        if not description["channel_coherent"]:
            warnings.append("channel_coherent=false；不启用相干阵列测角")
        if valid_total != data.size:
            warnings.append("存在无效样本；统计量必须尊重 validity 掩码")
        has_phase = description["phase_convention"] != "unknown"
        has_fc = description["acquisition"].get("fc_hz") is not None
        has_geometry = not any(channel.position_m is None for channel in channels)
        preview = {
            "status": "ready" if not missing_fields and not warnings else "limited",
            "missing_fields": missing_fields,
            "warnings": warnings,
            "axes": {"range_m": range_info, "pulse_time_s": pulse_info},
            "iq": {
                "valid_samples": valid_total,
                "total_samples": int(data.size),
                "valid_fraction": float(valid_total / data.size),
                "amplitude_min": None if valid_total == 0 else float(amplitude_min),
                "amplitude_max": None if valid_total == 0 else float(amplitude_max),
                "amplitude_rms": None
                if valid_total == 0
                else float(np.sqrt(sum_power / valid_total)),
                "per_channel": [
                    {
                        "channel_id": item["channel_id"],
                        "valid_samples": item["valid_samples"],
                        "valid_fraction": float(
                            item["valid_samples"] / (pulse_count * range_count)
                        ),
                        "amplitude_min": None if item["valid_samples"] == 0 else item["min"],
                        "amplitude_max": None if item["valid_samples"] == 0 else item["max"],
                        "amplitude_rms": (
                            None
                            if item["valid_samples"] == 0
                            else float(np.sqrt(item["sum_power"] / item["valid_samples"]))
                        ),
                    }
                    for item in per_channel
                ],
            },
            "channel_phase": {"pair_selection": pair_selection, "pairs": phase_pairs},
            "capabilities": {
                "range_profile": {"available": True, "reason": None},
                "doppler_hz": {
                    "available": bool(description["pulse_coherent"]),
                    "reason": None if description["pulse_coherent"] else "pulse_coherent=false",
                },
                "speed_mps": {
                    "available": bool(description["pulse_coherent"] and has_fc and has_phase),
                    "reason": None
                    if description["pulse_coherent"] and has_fc and has_phase
                    else "需要 pulse_coherent、acquisition.fc_hz 和已知 phase_convention",
                },
                "array_angle": {
                    "available": bool(
                        description["channel_coherent"] and has_fc and has_phase and has_geometry
                    ),
                    "reason": None
                    if description["channel_coherent"] and has_fc and has_phase and has_geometry
                    else "需要 channel_coherent、载频、相位约定和全部阵元坐标",
                },
            },
        }
        return {**description, "preview": preview}

    def _blocks(self, start_pulse=0):
        """按块映射观测；只复制当前块，不把全记录装入 Python 堆。"""
        data = self._arrays["data"]
        size = self.block_pulses or data.shape[1]
        if start_pulse > data.shape[1]:
            raise ValueError("定位脉冲超过 NPY 距离像长度")
        for start in range(start_pulse, data.shape[1], size):
            stop = min(start + size, data.shape[1])
            yield RangeProfileBlock(
                data=data[:, start:stop],
                range_axis_m=self._arrays["range_axis_m"],
                pulse_times_s=self._arrays["pulse_times_s"][start:stop],
                validity=self._arrays["validity"][:, start:stop],
                **self._metadata,
            )

    def open(self, context=None):
        """打开并从首脉冲开始交付。"""
        self.close()
        self._load()
        self.next_pulse = 0
        self._iterator = self._blocks()

    def read(self):
        """读取下一传输块；结束时返回统一的 ``EndOfStream``。"""
        if self._iterator is None:
            raise RuntimeError("NPY 距离像源尚未 open")
        block = next(self._iterator, END_OF_STREAM)
        if not isinstance(block, EndOfStream):
            self.next_pulse += block.data.shape[1]
        return block

    def seek(self, pulse):
        """定位绝对脉冲；后端状态恢复仍应由 RadarRun 管理。"""
        if self._iterator is None:
            raise RuntimeError("定位前必须 open NPY 距离像源")
        if type(pulse) is not int or pulse < 0:
            raise ValueError("定位脉冲必须为非负整数")
        if pulse > self._arrays["data"].shape[1]:
            raise ValueError("定位脉冲超过 NPY 距离像长度")
        self._iterator = self._blocks(pulse)
        self.next_pulse = pulse

    def replay_identity(self):
        """返回清单摘要，使它可以作为显式回放缓存的输入身份。"""
        if self._manifest_digest is None:
            self.describe()
        return {
            "format": self._manifest["format"],
            "schema_version": self._manifest["schema_version"],
            "manifest_sha256": self._manifest_digest,
        }

    def close(self):
        """关闭迭代器并释放 memmap 引用。"""
        if self._iterator is not None:
            self._iterator.close()
        self._iterator = None
        self._arrays = None
        self._metadata = None
        self._manifest = None
        self._manifest_digest = None
        self.next_pulse = 0


class RecordedSource:
    """读取版本化标准容器，校验 SHA-256 后按块映射 NPY。"""

    def __init__(self, path, *, block_pulses=None):
        """不猜测设备私有编码；block_pulses 可重切传输粒度。"""
        self.path, self.block_pulses = Path(path), block_pulses
        self._iterator = None
        self._manifest = None
        self._pulse_index = None
        self.next_pulse = 0
        MemorySource((), block_pulses=block_pulses)

    def describe(self):
        """读取清单，拒绝未完成和不支持的格式版本。"""
        if (self.path / "INCOMPLETE").exists():
            raise ValueError("记录尚未完成，不能作为完整采集回放")
        manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if (
            manifest.get("format") != "radarforge-recording"
            or type(manifest.get("schema_version")) is not int
            or manifest.get("schema_version") not in {1, 2}
            or manifest.get("complete") is not True
        ):
            raise ValueError("不支持的记录格式、版本或未完成清单")
        self._manifest = manifest
        return {
            "source": "recorded",
            "stage": "complex_range_profile",
            "restartable": True,
            "blocks": len(manifest["blocks"])
            if manifest["schema_version"] == 1
            else manifest["block_count"],
            "path": str(self.path),
            "random_access": "pulse_index" in manifest and manifest["schema_version"] == 2,
            "direct_checkpoint": "pulse_index" in manifest and manifest["schema_version"] == 2,
            "pulses": manifest.get("layout", {}).get("pulses"),
        }

    def _file(self, description):
        path = (self.path / description["file"]).resolve()
        if path.parent != self.path.resolve() or _digest(path) != description["sha256"]:
            raise ValueError("记录文件路径或完整性校验失败")
        return path

    def _entries(self):
        """旧清单仍可读取；v2 按行遍历并校验索引摘要与块数，内存不随记录增长。"""
        if self._manifest["schema_version"] == 1:
            yield from self._manifest["blocks"]
            return
        count = 0
        with self._file(self._manifest["index"]).open(encoding="utf-8") as stream:
            for line in stream:
                if count >= self._manifest["block_count"]:
                    raise ValueError("记录索引块数与清单不一致")
                yield json.loads(line)
                count += 1
        if count != self._manifest["block_count"]:
            raise ValueError("记录索引块数与清单不一致")

    def _blocks(self, start_pulse=0):
        from .record_index import indexed_entries

        entries = (
            indexed_entries(self, start_pulse)
            if self._pulse_index is not None
            else ((entry, None, None) for entry in self._entries())
        )
        consumed = 0
        for entry, absolute, expected_count in entries:
            metadata_path = self._file(entry["metadata"])
            if (
                self._manifest["schema_version"] == 2
                and metadata_path.stat().st_size > self._manifest["layout"]["max_metadata_bytes"]
            ):
                raise ValueError("记录元数据大小超出清单声明")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["channels"] = tuple(ChannelDescriptor(**c) for c in metadata["channels"])
            arrays = {
                name: np.load(self._file(desc), mmap_mode="r", allow_pickle=False)
                for name, desc in entry["arrays"].items()
            }
            shape = arrays["data"].shape
            if (
                len(shape) != 3
                or arrays["data"].dtype not in (np.dtype("complex64"), np.dtype("complex128"))
                or arrays["validity"].shape != shape
                or arrays["validity"].dtype != bool
                or arrays["range_axis_m"].shape != (shape[-1],)
                or arrays["pulse_times_s"].shape != (shape[1],)
            ):
                raise ValueError("记录数组头部尺寸或 dtype 不符合距离像协议")
            if expected_count is not None and shape[1] != expected_count:
                raise ValueError("保存数组的脉冲数与定位索引不一致")
            if self._manifest["schema_version"] == 2 and (
                len(shape) != 3
                or any(
                    a > b for a, b in zip(shape, self._manifest["layout"]["max_shape"], strict=True)
                )
                or arrays["data"].itemsize > self._manifest["layout"]["max_itemsize"]
            ):
                raise ValueError("记录数组尺寸超出清单声明")
            size = self.block_pulses or shape[1]
            hashes = metadata["provenance"].get("frontend_pulse_records")
            if hashes is not None and any(len(values) != shape[1] for values in hashes.values()):
                raise ValueError("保存的前端观测摘要与完整脉冲轴不一致")
            absolute = consumed if absolute is None else absolute
            consumed = absolute + shape[1]
            if start_pulse >= consumed:
                continue
            for start in range(max(0, start_pulse - absolute), shape[1], size):
                stop = min(start + size, shape[1])
                part = dict(metadata)
                if hashes is not None:
                    part["provenance"] = {
                        **metadata["provenance"],
                        "frontend_pulse_records": {
                            name: values[start:stop] for name, values in hashes.items()
                        },
                    }
                yield RangeProfileBlock(
                    **part,
                    data=arrays["data"][:, start:stop],
                    range_axis_m=arrays["range_axis_m"],
                    pulse_times_s=arrays["pulse_times_s"][start:stop],
                    validity=arrays["validity"][:, start:stop],
                )
        if self._pulse_index is None and start_pulse > consumed:
            raise ValueError("定位脉冲超过完整记录")

    def open(self, context=None):
        """验证清单并从头开始。"""
        self.close()
        self.describe()
        from .record_index import read_pulse_index

        self._pulse_index = read_pulse_index(self)
        self._manifest_digest = _digest(self.path / "manifest.json")
        self.next_pulse = 0
        self._iterator = self._blocks()

    def read(self):
        """按需读取一块；当前只复制这一块，不装载整个记录。"""
        if self._iterator is None:
            raise RuntimeError("回放源尚未 open")
        block = next(self._iterator, END_OF_STREAM)
        if not isinstance(block, EndOfStream):
            self.next_pulse += block.data.shape[1]
        return block

    def seek(self, pulse):
        """定位到绝对脉冲；仅移动观测游标，不恢复滤波/跟踪等后端状态。

        新记录通过 NPY 索引跳到所在块，旧记录校验并顺序跳过前缀。
        状态一致的 CPI 定位应使用 RadarRun，而非直接跳过算法输入。
        """
        if self._iterator is None:
            raise RuntimeError("定位前必须 open 回放源")
        if type(pulse) is not int or pulse < 0:
            raise ValueError("定位脉冲必须为非负整数")
        total = self._manifest.get("layout", {}).get("pulses")
        if total is not None and pulse > total:
            raise ValueError("定位脉冲超过完整记录")
        self._iterator.close()
        self._iterator = self._blocks(pulse)
        self.next_pulse = pulse

    def snapshot(self):
        """只保存确定记录的身份和已交付游标；CPI 余量由运行器另外保存。"""
        if self._iterator is None or self._pulse_index is None:
            raise ValueError("直接回放检查点需要打开的带脉冲索引记录")
        if _digest(self.path / "manifest.json") != self._manifest_digest:
            raise ValueError("运行期间记录清单发生改变")
        return {
            "format": "radarforge-recorded-cursor",
            "schema_version": 1,
            "manifest_sha256": self._manifest_digest,
            "next_pulse": self.next_pulse,
        }

    def restore(self, saved, context=None):
        """校验已消费文件前缀后定位，跳过 DSP，不把未验证旧数据当成可信状态。"""
        if (
            saved.get("format") != "radarforge-recorded-cursor"
            or type(saved.get("schema_version")) is not int
            or saved["schema_version"] != 1
            or saved.get("manifest_sha256") != _digest(self.path / "manifest.json")
        ):
            raise ValueError("回放检查点与记录身份不一致")
        try:
            self.open(context)
            if self._pulse_index is None:
                raise ValueError("直接恢复需要脉冲索引")
            self.seek(saved["next_pulse"])
            # 恢复可以跳过数值重演，但前缀完整性仍需实际读取文件字节校验。
            pulse = 0
            for entry in self._entries():
                if pulse >= saved["next_pulse"]:
                    break
                for item in [entry["metadata"], *entry["arrays"].values()]:
                    self._file(item)
                count = entry.get("pulse_count")
                if count is None:
                    data = np.load(self._file(entry["arrays"]["data"]), mmap_mode="r")
                    count = data.shape[1]
                    del data
                pulse += count
        except BaseException:
            self.close()
            raise

    def replay_identity(self):
        """缓存绑定完成清单及其内容摘要，传输块大小与目录位置不改变身份。"""
        self.describe()
        return {
            "format": "radarforge-recording",
            "manifest_sha256": _digest(self.path / "manifest.json"),
        }

    def close(self):
        """释放生成器及当前映射引用。"""
        if self._iterator is not None:
            self._iterator.close()
        self._iterator = None
        self._pulse_index = None
