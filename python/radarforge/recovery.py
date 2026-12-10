"""从采集检查点创建可续算分支；原记录与崩溃后缀始终保持原样。"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from .checkpoint import decode_state, encode_state
from .frontend_stream import _hash_value
from .io import _digest, _json_write


def _read_json(path, budget):
    """元数据在分配前检查体积，NPY 大数组通过文件流复制。"""
    if path.stat().st_size * 8 > budget:
        raise ValueError("恢复元数据的解码工作区超过预算")
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_file(directory, name):
    """容器只引用当前目录的普通文件，不跟随符号链接或目录越界。"""
    if not isinstance(name, str) or Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("恢复记录文件名越界")
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"恢复前缀缺少普通文件：{path}")
    return path


def _prefix(index, count, expected):
    """只解析检查点确认的索引前缀；后缀可以是完整行、半行或无效字节。"""
    if type(count) is not int or count < 0:
        raise ValueError("恢复索引计数必须为非负整数")
    digest = hashlib.sha256()
    with index.open("rb") as stream:
        for _ in range(count):
            line = stream.readline(1024**2 + 1)
            if len(line) > 1024**2:
                raise ValueError("恢复索引单行超过 1 MiB")
            if not line.endswith(b"\n"):
                raise ValueError("记录索引短于检查点或已确认的索引行损坏")
            digest.update(line)
            yield line
    if digest.hexdigest() != expected:
        raise ValueError("已确认的记录索引前缀摘要不一致，不能恢复")


def _copy_verified(source, target, expected):
    """校验复制中的字节，原子提交单文件；同一恢复分支可重用已完成副本。"""
    if target.is_symlink():
        raise ValueError("恢复输出不能是符号链接")
    if target.exists():
        if target.is_file() and _digest(target) == expected:
            return 0
        raise ValueError(f"恢复分支已有不匹配文件：{target}")
    temporary = target.with_name(target.name + ".recovery-partial")
    if temporary.is_symlink():
        raise ValueError("恢复临时文件不能是符号链接")
    digest, amount = hashlib.sha256(), 0
    try:
        with source.open("rb") as src, temporary.open("wb") as dst:
            while data := src.read(1024**2):
                dst.write(data)
                digest.update(data)
                amount += len(data)
            dst.flush()
            os.fsync(dst.fileno())
        if digest.hexdigest() != expected:
            raise ValueError(f"恢复前缀文件摘要不一致：{source}")
        temporary.replace(target)
        return amount
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _lease(path):
    """恢复分支采用进程级非阻塞文件锁；进程退出后由操作系统释放。"""
    file = path / ".recovery-lock"
    if file.is_symlink():
        raise ValueError("恢复锁不能是符号链接")
    with file.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if file.stat().st_size == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("该恢复分支正在由另一进程处理") from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("该恢复分支正在由另一进程处理") from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _encoded_arrays(value):
    """枚举显式前端编码引用的数组，不解码波形，也不导入用户插件。"""
    if isinstance(value, dict):
        kind = value.get("type")
        if kind == "array":
            yield value
        elif kind == "mapping":
            for child in value["items"].values():
                yield from _encoded_arrays(child)
        elif kind in {"tuple", "list"}:
            for child in value["items"]:
                yield from _encoded_arrays(child)
        elif kind == "joint_covariance":
            yield from _encoded_arrays(value["spec"])
        elif kind != "complex":
            raise ValueError("未知前端状态编码，不能推断文件引用")


def _copy_record(saved, target, *, frontend, budget):
    """复制一个确认前缀，保留原索引字节；普通回放仍需等待采集完成标记。"""
    original = Path(saved["path"])
    index_name, count_key = (
        ("chunks.jsonl", "count") if frontend else ("blocks.jsonl", "block_count")
    )
    index = _safe_file(original, index_name)
    # 先确认索引摘要再创建输出数组；内存只持有一行。
    prefix_bytes = sum(
        len(line) for line in _prefix(index, saved[count_key], saved["index_sha256"])
    )
    target.mkdir(exist_ok=True)
    if target.is_symlink():
        raise ValueError("恢复记录目录不能是符号链接")
    if (target / "INCOMPLETE").is_symlink():
        raise ValueError("恢复记录状态文件不能是符号链接")
    (target / "INCOMPLETE").write_text("恢复分支等待后续采集完成\n", encoding="utf-8")
    copied, files = 0, 0
    temporary_index = target / (index_name + ".recovery-partial")
    if temporary_index.is_symlink():
        raise ValueError("恢复索引临时路径不能是符号链接")
    try:
        with temporary_index.open("wb") as dst:
            for number, line in enumerate(_prefix(index, saved[count_key], saved["index_sha256"])):
                entry = json.loads(line)
                if frontend:
                    name = f"chunk_{number:08d}"
                    source_dir = original / name
                    if (
                        entry["directory"] != name
                        or source_dir.is_symlink()
                        or not source_dir.is_dir()
                    ):
                        raise ValueError("前端恢复块顺序或路径不一致")
                    if (source_dir / "INCOMPLETE").exists():
                        raise ValueError("检查点之前的前端块尚未完成")
                    manifest_file = _safe_file(source_dir, "manifest.json")
                    manifest = _read_json(manifest_file, budget)
                    if (
                        manifest.get("format") != "radarforge-frontend"
                        or type(manifest.get("schema_version")) is not int
                        or manifest["schema_version"] != 1
                        or manifest.get("complete") is not True
                        or manifest["observation"]["sha256"] != entry["observation_sha256"]
                    ):
                        raise ValueError("前端块清单与检查点索引不一致")
                    descriptor = manifest["observation"]
                    observation = _safe_file(source_dir, descriptor["file"])
                    if _digest(observation) != descriptor["sha256"]:
                        raise ValueError("前端观测描述摘要不一致")
                    encoded = _read_json(observation, budget)
                    directory = target / name
                    directory.mkdir(exist_ok=True)
                    if directory.is_symlink():
                        raise ValueError("恢复块目录不能是符号链接")
                    for item in [descriptor, *_encoded_arrays(encoded)]:
                        source = _safe_file(source_dir, item["file"])
                        copied += _copy_verified(source, directory / item["file"], item["sha256"])
                        files += 1
                    # 评估附件属于原实验；普通续算只复制实际观测与节点状态。
                    manifest["evaluation"] = None
                    _json_write(directory / "manifest.json", manifest)
                else:
                    if set(entry["arrays"]) != {
                        "data",
                        "validity",
                        "range_axis_m",
                        "pulse_times_s",
                    }:
                        raise ValueError("距离像索引数组集合不完整")
                    for name, item in {**entry["arrays"], "metadata": entry["metadata"]}.items():
                        expected = f"{number:08d}_{name}.{'json' if name == 'metadata' else 'npy'}"
                        if item["file"] != expected:
                            raise ValueError("距离像恢复文件名或顺序不一致")
                        source = _safe_file(original, item["file"])
                        copied += _copy_verified(source, target / item["file"], item["sha256"])
                        files += 1
                dst.write(line)
            dst.flush()
            os.fsync(dst.fileno())
        temporary_index.replace(target / index_name)
    finally:
        temporary_index.unlink(missing_ok=True)
    return {
        "original": str(original),
        "branch": str(target),
        "confirmed_blocks": saved[count_key],
        "confirmed_pulses": saved["pulses" if frontend else "pulse_count"],
        "index_prefix_bytes": prefix_bytes,
        "uncommitted_index_bytes": max(0, index.stat().st_size - prefix_bytes),
        "verified_file_count": files,
        "copied_bytes_this_attempt": copied,
        "original_tail_preserved": True,
    }


def recover_checkpoint(
    checkpoint, destination, *, configuration=None, memory_budget_bytes=64 * 1024**2
):
    """建立恢复分支并返回报告；同一输入/目标可重试，原检查点和观测不被修改。

    参数：
        checkpoint：运行检查点 v2 的 JSON 文件，含采集状态及未消费的 CPI 余量。
        destination：独立的新目录，或同一检查点/配置此前未完成的恢复分支。
        configuration：原运行配置；相对路径以当前目录解析。建议传入首次运行的
            config_snapshot.json 内容，提供时同时生成可由 CLI/工作台运行的 resume.json。
        memory_budget_bytes：元数据解码工作区预算，至少 1 MiB；文件按 1 MiB 流式复制。

    返回恢复报告，含分支路径、已处理/采集脉冲位置、校验文件数及复制成本。
    已就绪分支再次调用返回首次提交的报告，不回滚已经续写的索引。
    配置/摘要/路径不匹配时抛出 ValueError；底层读写错误保留 OSError。
    额外记录后缀与半写块留在原目录，分支仅复制确认前缀；复制成本随前缀字节增长。
    """
    from .config import resolve_config_paths
    from .runtime import CPIAssembler

    started = time.perf_counter()
    checkpoint, destination = Path(checkpoint).resolve(), Path(destination).absolute()
    if type(memory_budget_bytes) is not int or memory_budget_bytes < 1024**2:
        raise ValueError("恢复工作区预算必须为至少 1 MiB 的整数")
    value = _read_json(checkpoint, memory_budget_bytes)
    if type(value.get("schema_version")) is not int or value["schema_version"] != 2:
        raise ValueError("创建采集恢复分支需要运行检查点 schema 2")
    checksum = value.pop("checkpoint_sha256")
    if checksum != _hash_value(value):
        raise ValueError("恢复检查点整体摘要不一致")
    for name in ("completed_cpis", "cpi_pulses"):
        if type(value.get(name)) is not int or value[name] < (2 if name == "cpi_pulses" else 1):
            raise ValueError("恢复检查点的 CPI 计数无效")
    acquired = decode_state(value["acquisition"])
    assembler = CPIAssembler(None, value["cpi_pulses"])
    assembler.restore(acquired["assembler"], value["completed_cpis"])
    source = acquired["source"]
    if source.get("format") == "radarforge-recorded-cursor":
        raise ValueError("只读回放检查点请用 resume_from 或定位回放；无需复制采集恢复分支")
    if (
        type(source.get("schema_version")) is not int
        or source["schema_version"] != 1
        or source["next_pulse"] != assembler.read_pulses
    ):
        raise ValueError("恢复检查点的采集位置与 CPI 余量不一致")
    assembler.close()
    config = None if configuration is None else resolve_config_paths(configuration)
    if config is not None and (
        config.get("source", {}).get("kind", "simulation") != "simulation"
        or config["run"]["cpi_pulses"] != value["cpi_pulses"]
    ):
        raise ValueError("采集恢复配置必须使用相同 CPI 长度的 simulation 来源")
    identity = {"checkpoint_sha256": checksum, "configuration_sha256": _hash_value(config)}
    originals = ([source["range_writer"]] if source["range_writer"] is not None else []) + list(
        source["frontend_writers"].values()
    )
    for original in [checkpoint, *(Path(item["path"]) for item in originals)]:
        original = original.resolve()
        resolved = destination.resolve()
        if resolved == original or resolved in original.parents or original in resolved.parents:
            raise ValueError("恢复分支不能与原检查点/记录路径重叠")
    marker = destination / "recovery.json"
    created = False
    try:
        destination.mkdir(parents=True, exist_ok=False)
        created = True
    except FileExistsError:
        if destination.is_symlink() or not marker.is_file():
            raise ValueError("已有目标不是可重试的恢复分支") from None
    with _lease(destination):
        if created:
            _json_write(
                marker,
                {
                    "format": "radarforge-recovery",
                    "schema_version": 1,
                    "status": "copying",
                    "identity": identity,
                },
            )
        else:
            old = _read_json(marker, memory_budget_bytes)
            if (
                old.get("format") != "radarforge-recovery"
                or type(old.get("schema_version")) is not int
                or old["schema_version"] != 1
                or old.get("identity") != identity
            ):
                raise ValueError("恢复分支属于不同检查点或配置")
            if old.get("status") == "ready":
                if _digest(destination / "checkpoint.json") != old["checkpoint_file_sha256"]:
                    raise ValueError("恢复分支检查点已被修改")
                return old
            if old.get("status") != "copying":
                raise ValueError("未知恢复分支状态")
        records = []
        for name, saved in (
            [("range", source["range_writer"])] if source["range_writer"] else []
        ) + list(source["frontend_writers"].items()):
            if name not in {"range", "noise", "mixing", "receiver"}:
                raise ValueError("恢复检查点含未知记录边界")
            target = destination / name
            records.append(
                _copy_record(saved, target, frontend=name != "range", budget=memory_budget_bytes)
            )
            saved["path"] = str(target.resolve())
        value["acquisition"] = encode_state(acquired)
        value["recovery_guard"] = {"directory": str(destination), "identity": identity}
        value["checkpoint_sha256"] = _hash_value(value)
        _json_write(destination / "checkpoint.json", value)
        if config is not None:
            config = copy.deepcopy(config)
            config.setdefault("source", {})["streaming"] = True
            config["source"].pop("record_boundary", None)
            if source["range_writer"] is not None:
                config["source"]["record_boundary"] = source["range_writer"]["path"]
            config["source"]["record_frontend"] = {
                name: item["path"] for name, item in source["frontend_writers"].items()
            }
            config["run"].update(
                resume_from=str(destination / "checkpoint.json"),
                checkpoint_path=str(destination / "continued.json"),
                output=str(destination / "run"),
            )
            _json_write(destination / "resume.json", config)
        report = {
            "format": "radarforge-recovery",
            "schema_version": 1,
            "status": "ready",
            "identity": identity,
            "original_checkpoint": str(checkpoint),
            "checkpoint": str(destination / "checkpoint.json"),
            "checkpoint_file_sha256": _digest(destination / "checkpoint.json"),
            "configuration": None if config is None else str(destination / "resume.json"),
            "records": records,
            "elapsed_s": time.perf_counter() - started,
            "processed_pulses": value["completed_cpis"] * value["cpi_pulses"],
            "acquired_pulses": source["next_pulse"],
            "physical_prefix_replayed": False,
        }
        _json_write(marker, report)
        return report


def check_recovery_ready(checkpoint):
    """运行器只接受已提交的恢复分支，防止恢复操作中断后提前续写。"""
    guard = checkpoint.get("recovery_guard")
    if guard is None:
        return
    marker = Path(guard["directory"]) / "recovery.json"
    value = _read_json(marker, 64 * 1024**2)
    if (
        value.get("format") != "radarforge-recovery"
        or type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("status") != "ready"
        or value.get("identity") != guard["identity"]
    ):
        raise ValueError("恢复分支尚未完整提交；请先重试 recover 操作")
