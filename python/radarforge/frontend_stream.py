"""前端 IQ 分块容器：逐块提交、连续性校验和与传输粒度无关的观测身份。"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from .frontend_io import (
    _ArrayCodec,
    _manifest,
    _pack_reference,
    load_frontend_record,
    save_frontend_record,
)
from .io import _digest, _json_write


def _hash_value(value):
    """对类型、形状和内容编码；数组不展开成随采集长度增长的 JSON。"""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, np.ndarray):
            digest.update(b"array")
            add(item.dtype.str)
            add(item.shape)
            digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, Mapping):
            digest.update(b"mapping")
            for key in sorted(item):
                add(key)
                add(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"sequence")
            add(len(item))
            for child in item:
                add(child)
        elif isinstance(item, complex):
            add({"complex": [item.real, item.imag]})
        elif isinstance(item, np.generic):
            add(item.item())
        else:
            digest.update(json.dumps(item, ensure_ascii=False, allow_nan=False).encode())
        digest.update(b"\0")

    add(value)
    return digest.hexdigest()


def capture_signature(capture):
    """固定采集网格、标定、时钟和节点定义；动态统计与状态另行保存。"""
    block = capture.block
    layout = {
        f.name: getattr(block, f.name)
        for f in fields(block)
        if f.name not in {"data", "validity", "pulse_times_s", "statistics", "provenance"}
    }
    layout["channels"] = [asdict(c) for c in block.channels]
    plan = {
        f.name: getattr(capture.transmission, f.name)
        for f in fields(capture.transmission)
        if f.name not in {"waveform", "pulse", "pulse_times_s"}
    }
    return _hash_value([capture.boundary, block.data.dtype.str, layout, plan, capture.description])


def builtin_reference_signature(capture):
    """内存续算核对内置参考；自定义参考文件由显式 codec 的摘要另行核对。"""
    try:
        reference = _pack_reference(capture.transmission, None)["reference"]
    except ValueError:
        return None
    return _hash_value(reference)


def check_next_capture(previous, current):
    """相邻记录不得丢脉冲、重复或跨时钟间隙；检查实际时间而非仅序号。"""
    if current.pulse_start != previous.pulse_start + len(previous.block.pulse_times_s):
        raise ValueError("前端记录绝对脉冲索引不连续")
    expected = previous.block.pulse_times_s[-1] + previous.transmission.period_s
    tolerance = max(1e-12, abs(expected) * np.finfo(float).eps * 8)
    if abs(current.block.pulse_times_s[0] - expected) > tolerance:
        raise ValueError("前端记录实际脉冲时间不连续")


def _check_times(capture):
    period = capture.transmission.period_s
    times = capture.block.pulse_times_s
    if not np.allclose(np.diff(times), period, rtol=1e-9, atol=1e-12):
        raise ValueError("前端流式记录需要规则且完整的脉冲时间")


def pulse_identities(capture, reference_digest):
    """绑定每个脉冲的实际 IQ、有效区、时间及参考，供跨块算法比较。"""
    common = ["frontend-pulse-v1", capture_signature(capture), reference_digest]
    return [
        _hash_value(
            [
                common,
                capture.pulse_start + p,
                time,
                capture.block.data[:, p],
                capture.block.validity[:, p],
            ]
        )
        for p, time in enumerate(capture.block.pulse_times_s)
    ]


class FrontendRecordingWriter:
    """有界逐块写入前端观测；正常 finish 后才允许作为完整实验回放。

    每个块使用已有前端记录协议，索引为逐行 JSON，内存只保留上一块。
    同一文件内固定参考、采样网格与节点定义，块大小可以变化。
    """

    def __init__(self, path, *, include_evaluation=False, reference_encoder=None):
        """新建目录，拒绝覆盖已有实验；评估附件默认不写入。"""
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "INCOMPLETE").write_text("前端流式记录尚未完成\n", encoding="utf-8")
        self.index = self.path / "chunks.jsonl"
        self.index.touch(exist_ok=False)
        self._index_digest = hashlib.sha256()
        self.include_evaluation, self.reference_encoder = include_evaluation, reference_encoder
        self.previous = None
        self.signature = self.reference_digest = None
        self.count = self.pulses = self.max_record_bytes = self.max_pulses = 0
        self.finished = self.closed = False

    def append(self, capture):
        """写入一块并返回逐脉冲观测摘要；失败后不能提交完成标记。"""
        if self.closed:
            raise RuntimeError("前端记录写入器已经关闭")
        try:
            _check_times(capture)
            signature = capture_signature(capture)
            reference = _pack_reference(capture.transmission, self.reference_encoder)["reference"]
            reference_digest = _hash_value(reference)
            if self.previous is not None:
                check_next_capture(self.previous, capture)
                if signature != self.signature or reference_digest != self.reference_digest:
                    raise ValueError("前端记录的采集语义、参考或节点定义改变")
            hashes = pulse_identities(capture, reference_digest)
            name = f"chunk_{self.count:08d}"
            directory = save_frontend_record(
                self.path / name,
                capture,
                include_evaluation=self.include_evaluation,
                reference_encoder=self.reference_encoder,
            )
            entry = {
                "directory": name,
                "observation_sha256": _manifest(directory)["observation"]["sha256"],
                "pulse_start": capture.pulse_start,
                "pulses": len(hashes),
            }
            encoded = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
            with self.index.open("ab") as stream:
                stream.write(encoded)
            self._index_digest.update(encoded)
            self.max_record_bytes = max(
                self.max_record_bytes, sum(p.stat().st_size for p in directory.iterdir())
            )
            self.max_pulses = max(self.max_pulses, len(hashes))
            self.count += 1
            self.pulses += len(hashes)
            self.previous, self.signature, self.reference_digest = (
                capture,
                signature,
                reference_digest,
            )
            return hashes
        except BaseException:
            self.close()
            raise

    def finish(self):
        """提交非空完整记录；提前 close 或失败的实验保留 INCOMPLETE。"""
        if self.finished:
            return self.path
        if self.closed or not self.count:
            raise RuntimeError("不能提交关闭、失败或空的前端记录")
        _json_write(
            self.path / "manifest.json",
            {
                "format": "radarforge-frontend-stream",
                "schema_version": 1,
                "complete": True,
                "boundary": self.previous.boundary,
                "chunks": self.count,
                "pulses": self.pulses,
                "max_pulses": self.max_pulses,
                "max_record_bytes": self.max_record_bytes,
                "capture_signature": self.signature,
                "reference_sha256": self.reference_digest,
                "index": {"file": self.index.name, "sha256": _digest(self.index)},
            },
        )
        (self.path / "INCOMPLETE").unlink()
        self.finished = True
        self.close()
        return self.path

    def close(self):
        """释放最后一块；不会把提前停止伪装成完整记录。"""
        self.previous = None
        self.closed = True

    def snapshot(self):
        """保存索引尾部和连续性描述；不把之前的 IQ 重新装入检查点。"""
        if self.closed and not self.finished:
            raise RuntimeError("前端写入器已经关闭")
        return {
            "path": str(self.path.resolve()),
            "count": self.count,
            "pulses": self.pulses,
            "max_record_bytes": self.max_record_bytes,
            "max_pulses": self.max_pulses,
            "signature": self.signature,
            "reference_digest": self.reference_digest,
            "index_sha256": self._index_digest.hexdigest(),
            "include_evaluation": self.include_evaluation,
        }

    @classmethod
    def restore(cls, saved, *, reference_encoder=None, reference_decoders=None):
        """验证索引和最后一块后继续追加；不回滚已写出的额外后缀。"""
        path = Path(saved["path"])
        digest, count = hashlib.sha256(), 0
        with (path / "chunks.jsonl").open("rb") as stream:
            for line in stream:
                digest.update(line)
                count += 1
        if count != saved["count"] or digest.hexdigest() != saved["index_sha256"]:
            raise ValueError("前端记录尾部与检查点不一致；不能覆盖或丢弃已有后缀")
        if not (path / "INCOMPLETE").exists() and not (path / "manifest.json").exists():
            raise ValueError("前端记录缺少完成状态")
        result = cls.__new__(cls)
        result.path, result.index, result._index_digest = path, path / "chunks.jsonl", digest
        for name in (
            "count",
            "pulses",
            "max_record_bytes",
            "max_pulses",
            "signature",
            "reference_digest",
            "include_evaluation",
        ):
            setattr(result, name, saved[name])
        result.reference_encoder = reference_encoder
        result.previous = (
            load_frontend_record(
                path / f"chunk_{count - 1:08d}", reference_decoders=reference_decoders
            )
            if count
            else None
        )
        if result.previous is not None and capture_signature(result.previous) != result.signature:
            raise ValueError("前端记录最后一块的采集身份与检查点不一致")
        result.finished = not (path / "INCOMPLETE").exists()
        result.closed = result.finished
        if result.finished and _manifest(path)["index"]["sha256"] != digest.hexdigest():
            raise ValueError("完成前端记录的索引与检查点不一致")
        return result

    def __enter__(self):
        """进入显式写入会话。"""
        if self.closed:
            raise RuntimeError("前端记录写入器已经关闭")
        return self

    def __exit__(self, exc_type, exc, traceback):
        """仅正常退出时提交；异常始终释放当前观测。"""
        try:
            if exc_type is None:
                self.finish()
        finally:
            self.close()


def iter_frontend_records(path, *, reference_decoders=None, read_evaluation=False):
    """有界校验并遍历有限/流式前端文件；不重新生成噪声或执行保存的模块名。"""
    path = Path(path)
    manifest = _manifest(path)
    if manifest["format"] == "radarforge-frontend":
        yield (
            load_frontend_record(
                path, reference_decoders=reference_decoders, read_evaluation=read_evaluation
            ),
            None,
        )
        return
    for name in ("chunks", "pulses", "max_pulses", "max_record_bytes"):
        if type(manifest.get(name)) is not int or manifest[name] < 1:
            raise ValueError("前端流式记录的计数/布局无效")
    index = _ArrayCodec(path).file(manifest["index"])
    count = pulses = 0
    previous = None
    with index.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            directory = path / f"chunk_{count:08d}"
            if (
                entry["directory"] != directory.name
                or directory.resolve().parent != path.resolve()
                or directory.is_symlink()
            ):
                raise ValueError("前端流式记录块路径或顺序无效")
            part = _manifest(directory)
            if part["format"] != "radarforge-frontend":
                raise ValueError("前端流式索引只能引用单块观测记录")
            if sum(p.stat().st_size for p in directory.iterdir()) > manifest["max_record_bytes"]:
                raise ValueError("前端记录块超过清单声明的读入尺寸")
            if part["observation"]["sha256"] != entry["observation_sha256"]:
                raise ValueError("前端块与索引的观测摘要不一致")
            capture = load_frontend_record(
                directory, reference_decoders=reference_decoders, read_evaluation=read_evaluation
            )
            _check_times(capture)
            codec = _ArrayCodec(directory)
            encoded = json.loads(codec.file(part["observation"]).read_text(encoding="utf-8"))
            reference = codec.decode(encoded["items"]["transmission"])["reference"]
            reference_digest = _hash_value(reference)
            if (
                capture_signature(capture) != manifest["capture_signature"]
                or capture.boundary != manifest["boundary"]
                or reference_digest != manifest["reference_sha256"]
                or type(entry["pulse_start"]) is not int
                or type(entry["pulses"]) is not int
                or entry["pulse_start"] != capture.pulse_start
                or entry["pulses"] != len(capture.block.pulse_times_s)
                or entry["pulses"] > manifest["max_pulses"]
            ):
                raise ValueError("前端流式记录块的参考、元数据或计数不一致")
            if previous is not None:
                check_next_capture(previous, capture)
            count += 1
            pulses += entry["pulses"]
            previous = capture
            yield capture, pulse_identities(capture, reference_digest)
    if count != manifest["chunks"] or pulses != manifest["pulses"]:
        raise ValueError("前端流式记录索引不完整")
