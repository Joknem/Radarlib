"""前端观测记录与续算：JSON/NPY，无 pickle，不从文件自动导入插件。"""

import json
from collections.abc import Mapping
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from .data import ChannelDescriptor
from .frontend import FrontendPipeline, _resume_steps, _stream_resume_checks
from .frontend_data import FrontendCapture, SampledIQBlock, TransmissionPlan
from .io import END_OF_STREAM, MemorySource, _digest, _json_write
from .joint_covariance import JointNoiseCovariance
from .noise_covariance import FastTimeCovariance
from .results import SignalComponents
from .waveforms import (
    FMCWConfig,
    FMCWWaveform,
    LFMConfig,
    LFMPulseTrain,
    LFMPulseTrainConfig,
    SampledPulseTrain,
    SampledWaveform,
)


class _ArrayCodec:
    def __init__(self, path):
        self.path, self.index = Path(path), 0

    def file(self, entry):
        path = (self.path / entry["file"]).resolve()
        if path.parent != self.path.resolve() or _digest(path) != entry["sha256"]:
            raise ValueError("前端记录路径或完整性校验失败")
        return path

    def encode(self, value):
        if isinstance(value, JointNoiseCovariance):
            return {"type": "joint_covariance", "spec": self.encode(value.to_spec())}
        if isinstance(value, np.ndarray):
            path = self.path / f"array_{self.index:08d}.npy"
            self.index += 1
            with path.open("xb") as stream:
                np.save(stream, value, allow_pickle=False)
            return {"type": "array", "file": path.name, "sha256": _digest(path)}
        if isinstance(value, Mapping):
            if not all(isinstance(k, str) for k in value):
                raise TypeError("保存状态字典键必须为字符串")
            return {"type": "mapping", "items": {k: self.encode(v) for k, v in value.items()}}
        if isinstance(value, (tuple, list)):
            return {
                "type": "tuple" if isinstance(value, tuple) else "list",
                "items": [self.encode(v) for v in value],
            }
        if isinstance(value, complex):
            return {"type": "complex", "real": value.real, "imag": value.imag}
        if isinstance(value, np.generic):
            return self.encode(value.item())
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"前端记录不支持隐式保存 {type(value).__name__} 对象")

    def decode(self, value):
        if not isinstance(value, dict):
            return value
        kind = value["type"]
        if kind == "joint_covariance":
            return JointNoiseCovariance.from_spec(self.decode(value["spec"]))
        if kind == "array":
            return np.load(self.file(value), mmap_mode="r", allow_pickle=False)
        if kind == "mapping":
            return {k: self.decode(v) for k, v in value["items"].items()}
        if kind in {"tuple", "list"}:
            values = [self.decode(v) for v in value["items"]]
            return tuple(values) if kind == "tuple" else values
        if kind == "complex":
            return complex(value["real"], value["imag"])
        raise ValueError("不支持的前端记录数据编码")


def _pack_reference(plan, encoder):
    wave = plan.waveform
    if type(wave) is LFMPulseTrain and plan.pulse is wave.pulse:
        reference = {"codec": "lfm_train_v1", "payload": asdict(wave.config)}
    elif type(wave) is FMCWWaveform and plan.pulse is None:
        reference = {"codec": "fmcw_v1", "payload": asdict(wave.config)}
    elif type(wave) is SampledPulseTrain and plan.pulse is wave.pulse:
        reference = {"codec": "sampled_train_v1", "payload": asdict(wave)}
    elif encoder is not None:
        reference = encoder(plan.waveform, plan.pulse)
        if (
            not isinstance(reference, dict)
            or not isinstance(reference.get("codec"), str)
            or "payload" not in reference
        ):
            raise ValueError("自定义参考编码器必须返回 codec 与 payload")
        if reference["codec"] in {"lfm_train_v1", "fmcw_v1", "sampled_train_v1"}:
            raise ValueError("自定义参考编码不能占用内置 codec 名称")
    else:
        raise ValueError("自定义连续参考需要显式 reference_encoder；不能静默变成插值波形")
    return {
        "reference": reference,
        "parameters": {
            f.name: getattr(plan, f.name)
            for f in fields(plan)
            if f.name not in {"waveform", "pulse"}
        },
    }


def _unpack_reference(spec, decoders):
    reference = spec["reference"]
    payload, kind = reference["payload"], reference["codec"]
    if kind in {"lfm_train_v1", "fmcw_v1", "sampled_train_v1"}:
        payload = dict(payload)
    if kind == "lfm_train_v1":
        payload["pulse"] = LFMConfig(**payload["pulse"])
        wave = LFMPulseTrain(LFMPulseTrainConfig(**payload))
        pulse = wave.pulse
    elif kind == "fmcw_v1":
        wave, pulse = FMCWWaveform(FMCWConfig(**payload)), None
    elif kind == "sampled_train_v1":
        payload["pulse"] = SampledWaveform(**payload["pulse"])
        wave = SampledPulseTrain(**payload)
        pulse = wave.pulse
    elif kind in decoders:
        wave, pulse = decoders[kind](reference["payload"])
    else:
        raise ValueError(f"参考 codec {kind} 需要用户显式提供解码器")
    return TransmissionPlan(wave, pulse, **spec["parameters"])


def _pack_covariance(model):
    if model is None:
        return None
    if not isinstance(model, FastTimeCovariance):
        raise TypeError("当前文件评估附件需要 FastTimeCovariance 模型")
    return {
        f.name: (_pack_covariance(model.parent) if f.name == "parent" else getattr(model, f.name))
        for f in fields(model)
    }


def _unpack_covariance(spec):
    if spec is None:
        return None
    parent = _unpack_covariance(spec["parent"])
    kind = spec["kind"]
    if kind == "white":
        result = FastTimeCovariance.white(
            spec["values"], spec["samples"], independent_pulses=spec["independent_pulses"]
        )
    elif kind == "scale":
        result = parent.scale(spec["values"], conjugate=spec["conjugate"])
    elif kind == "fir":
        result = parent.fir(spec["values"])
    elif kind == "select":
        result = parent.select(
            spec["start"], spec["start"] + (spec["samples"] - 1) * spec["step"] + 1, spec["step"]
        )
    elif kind == "fft":
        result = parent.fft()
    else:
        raise ValueError("不支持的协方差变换")
    if result.samples != spec["samples"] or result.bandwidth != spec["bandwidth"]:
        raise ValueError("协方差节点尺寸与变换不一致")
    return result


def save_frontend_record(path, capture, *, include_evaluation=False, reference_encoder=None):
    """保存一个实际观测边界；已有目录拒绝覆盖，失败留下 INCOMPLETE。

    include_evaluation 单独保存信号、噪声和协方差；默认文件仅包含实际观测。
    自定义连续参考必须由用户显式提供编码器，文件不会自动执行 Python。
    """
    if not isinstance(capture, FrontendCapture):
        raise TypeError("需要 result.frontend_captures 中的 FrontendCapture")
    reference = _pack_reference(capture.transmission, reference_encoder)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    (path / "INCOMPLETE").write_text("前端记录尚未完成\n", encoding="utf-8")
    codec = _ArrayCodec(path)
    block = {f.name: getattr(capture.block, f.name) for f in fields(capture.block)}
    block["channels"] = [asdict(c) for c in capture.block.channels]
    payload = {
        "boundary": capture.boundary,
        "block": block,
        "transmission": reference,
        "description": capture.description,
        "states": capture.states,
        "pulse_start": capture.pulse_start,
    }
    core = path / "observation.json"
    _json_write(core, codec.encode(payload))
    evaluation = None
    if include_evaluation and capture.components is not None:
        part = capture.components
        spec = {f.name: getattr(part, f.name) for f in fields(part) if f.name != "noise_covariance"}
        spec["noise_covariance"] = _pack_covariance(part.noise_covariance)
        spec["state_snapshots"] = capture.evaluation_states
        attachment = path / "evaluation.json"
        _json_write(attachment, codec.encode(spec))
        evaluation = {"file": attachment.name, "sha256": _digest(attachment)}
    _json_write(
        path / "manifest.json",
        {
            "format": "radarforge-frontend",
            "schema_version": 1,
            "complete": True,
            "boundary": capture.boundary,
            "observation": {"file": core.name, "sha256": _digest(core)},
            "evaluation": evaluation,
        },
    )
    (path / "INCOMPLETE").unlink()
    return path


def _manifest(path):
    path = Path(path)
    if (path / "INCOMPLETE").exists():
        raise ValueError("前端记录尚未完成")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("format") not in {"radarforge-frontend", "radarforge-frontend-stream"}
        or type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") != 1
        or manifest.get("complete") is not True
    ):
        raise ValueError("不支持的前端记录格式、版本或完成状态")
    return manifest


def _record_identity(path):
    """观测清单的摘要涵盖数组摘要、坐标、参考与前置状态，不含评估附件。"""
    manifest = _manifest(path)
    key = "observation" if manifest["format"] == "radarforge-frontend" else "index"
    return {manifest["boundary"]: manifest[key]["sha256"]}


def load_frontend_record(path, *, read_evaluation=False, reference_decoders=None):
    """校验并读取记录；默认不访问评估附件，删除附件不影响正常续算。"""
    manifest, codec = _manifest(path), _ArrayCodec(path)
    if manifest["format"] != "radarforge-frontend":
        raise ValueError("流式前端记录请使用 iter_frontend_records 或 FrontendRecordedSource")
    payload = codec.decode(
        json.loads(codec.file(manifest["observation"]).read_text(encoding="utf-8"))
    )
    if payload["boundary"] != manifest["boundary"]:
        raise ValueError("前端记录边界与清单不一致")
    block = payload["block"]
    block["channels"] = tuple(ChannelDescriptor(**v) for v in block["channels"])
    block = SampledIQBlock(**block)
    plan = _unpack_reference(payload["transmission"], reference_decoders or {})
    part, evaluation_states = None, {}
    if read_evaluation and manifest["evaluation"] is not None:
        spec = codec.decode(
            json.loads(codec.file(manifest["evaluation"]).read_text(encoding="utf-8"))
        )
        spec["noise_covariance"] = _unpack_covariance(spec["noise_covariance"])
        evaluation_states = spec.pop("state_snapshots", {})
        part = SignalComponents(**spec)
        if (
            part.signal.shape != block.data.shape
            or part.noise.shape != block.data.shape
            or not np.array_equal(part.received, block.data, equal_nan=True)
        ):
            raise ValueError("评估附件与实际观测不一致")
    return FrontendCapture(
        payload["boundary"],
        block,
        plan,
        payload["description"],
        payload["states"],
        part,
        payload["pulse_start"],
        evaluation_states,
    )


class FrontendRecordedSource:
    """前端记录经剩余接收/距离节点转换为共同 Source 协议。"""

    def __init__(self, path, *, frontend=None, block_pulses=None, reference_decoders=None):
        """只接收显式可信的参考解码器与节点覆盖，不从文件执行模块名。"""
        self.path = Path(path)
        self.frontend = frontend or FrontendPipeline()
        self.block_pulses = block_pulses
        self.reference_decoders = reference_decoders
        if block_pulses is not None and (
            isinstance(block_pulses, bool) or not isinstance(block_pulses, int) or block_pulses < 1
        ):
            raise ValueError("block_pulses 必须是正整数")
        self._source, self._iterator, self.evaluation = None, None, None

    def describe(self):
        """报告原始保存边界及对外共同的距离像输出。"""
        manifest = _manifest(self.path)
        plan = self.frontend_preflight()
        return {
            "source": "frontend_recorded",
            "stage": "complex_range_profile",
            "saved_boundary": manifest["boundary"],
            "storage": manifest["format"],
            "pulses": manifest.get("pulses"),
            "max_record_pulses": manifest.get("max_pulses"),
            "restartable": all(
                not s["stateful"] or s.get("replay_safe", False) for s in plan["steps"].values()
            ),
            "frontend": plan,
            "path": str(self.path),
        }

    def frontend_preflight(self):
        """读取采集事实并检查下游契约，不运行 prepare/process。"""
        from .frontend_stream import iter_frontend_records

        records = iter_frontend_records(self.path, reference_decoders=self.reference_decoders)
        try:
            capture, _ = next(records)
        finally:
            records.close()
        stages = _resume_steps(capture, self.frontend)
        if _manifest(self.path)["format"] == "radarforge-frontend-stream":
            _stream_resume_checks(capture, stages)
        return {
            "resumed_from": capture.boundary,
            "steps": {n: s.describe() for n, s in stages.items()},
        }

    def resource_requirements(self, context):
        """预算包含一个保存块的完整续算；交付切块不会缩小该块的读入成本。"""
        from .resources import frontend_record_requirements

        return frontend_record_requirements(self)

    def open(self, context=None):
        """续算保存的同一份观测，不重抽噪声，也不加载精确分量。"""
        self.close()
        if _manifest(self.path)["format"] == "radarforge-frontend-stream":
            self.frontend_preflight()
            self._iterator = self._stream()
            return
        capture = load_frontend_record(self.path, reference_decoders=self.reference_decoders)
        self.evaluation = self.frontend.resume(
            capture, retain_components=False, retain_frontend=False
        )
        block = self.evaluation.range_profiles
        block = replace(
            block, provenance={**block.provenance, "frontend_records": _record_identity(self.path)}
        )
        self._source = MemorySource(block, block_pulses=self.block_pulses)
        self._source.open(context)

    def _stream(self):
        from .frontend_stream import iter_frontend_records

        records = iter_frontend_records(self.path, reference_decoders=self.reference_decoders)
        try:
            first, hashes = next(records)
            with self.frontend.resume_session(first) as session:
                capture = first
                while True:
                    self.evaluation = session.resume(
                        capture=capture, retain_components=False, retain_frontend=False
                    )
                    block = self.evaluation.range_profiles
                    block = replace(
                        block,
                        provenance={
                            **block.provenance,
                            "frontend_pulse_records": {capture.boundary: hashes},
                        },
                    )
                    size = self.block_pulses or block.data.shape[1]
                    for start in range(0, block.data.shape[1], size):
                        yield block.slice_pulses(start, min(start + size, block.data.shape[1]))
                    item = next(records, None)
                    if item is None:
                        break
                    capture, hashes = item
        finally:
            records.close()

    def read(self):
        """按传输粒度交付复数距离像，CPI 仍由 RadarRun 组装。"""
        if self._iterator is not None:
            try:
                return next(self._iterator, END_OF_STREAM)
            except BaseException:
                self.close()
                raise
        if self._source is None:
            raise RuntimeError("前端记录源尚未 open")
        return self._source.read()

    def close(self):
        """释放当前读游标和工作数组。"""
        if self._source is not None:
            self._source.close()
        try:
            if self._iterator is not None:
                self._iterator.close()
        finally:
            self._source, self._iterator, self.evaluation = None, None, None
