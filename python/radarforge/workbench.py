"""工作台的磁盘实验索引；查看历史不会重新执行仿真或用户插件。"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from .io import _json_write


def available_cpis(path):
    """只暴露已经提交 result.json 的 CPI，允许恢复后的索引不从零开始。"""
    return sorted(
        int(p.name[4:])
        for p in Path(path).glob("cpi_*")
        if re.fullmatch(r"cpi_\d+", p.name) and (p / "result.json").is_file()
    )


def cpi_listing(path, index=None, *, limit=256):
    """状态响应最多返回 limit 个编号；新格式用连续区间支持任意 CPI 定位。"""
    if index is not None:
        start, count = index["start"], index["count"]
        return {
            "cpi_indices": list(range(start, start + min(count, limit))),
            "cpi_span": {"start": start, "count": count},
            "saved_cpi_count": count,
        }
    first, count, low, high = [], 0, None, None
    if Path(path).is_dir():
        with os.scandir(path) as entries:
            for entry in entries:
                if (
                    re.fullmatch(r"cpi_\d+", entry.name)
                    and (Path(entry.path) / "result.json").is_file()
                ):
                    count += 1
                    number = int(entry.name[4:])
                    low = number if low is None else min(low, number)
                    high = number if high is None else max(high, number)
                    heapq.heappush(first, -number)
                    if len(first) > limit:
                        heapq.heappop(first)
    span = {"start": low, "count": count} if count and high - low + 1 == count else None
    return {"cpi_indices": sorted(-n for n in first), "cpi_span": span, "saved_cpi_count": count}


class SavedRun:
    """只读磁盘运行；历史控制不会复活已经退出的线程。"""

    def __init__(self, path):
        """读取轻量清单，配置不存在时仍允许检查已保存产品。"""
        self.path = Path(path).resolve()
        self.description = json.loads((self.path / "run.json").read_text(encoding="utf-8"))
        file = self.path / "config_snapshot.json"
        self.config = json.loads(file.read_text(encoding="utf-8")) if file.exists() else None

    def state(self):
        """缺最终状态时标记中断；不把旧 starting/running 当作当前活跃任务。"""
        file = self.path / "status.json"
        status = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
        if file.exists() and not isinstance(status, dict):
            raise ValueError("运行摘要必须是 JSON 对象")
        if file.exists():
            # 早期工作台在 status.json 中没有写版本字段。它只描述已落盘的
            # CPI 数量和状态，按遗留 v1 读取；明确写出的错误类型或未来版本
            # 仍必须拒绝，避免把未知协议误当成可恢复结果。
            version = status.get("schema_version")
            if version is not None and (type(version) is not int or version not in {1, 2}):
                raise ValueError("不支持的运行摘要 schema_version；当前支持整数 1、2")
        index = status.get("result_paths")
        listing = cpi_listing(self.path, index if isinstance(index, dict) else None)
        outcome = status.get("status", "interrupted")
        if outcome not in {"completed", "stopped", "failed"}:
            outcome = "interrupted"
        source = (self.config or {}).get("source", {})
        capture = self.path / "capture"
        recorded = (
            source.get("path") if source.get("kind") in {"recorded", "frontend_recorded"} else None
        )
        if source.get("kind", "simulation") == "simulation" and source.get("record_boundary"):
            original = Path(source["record_boundary"])
            if (original / "manifest.json").is_file() and not (original / "INCOMPLETE").exists():
                recorded = str(original)
        error_file = self.path / "error.json"
        error = json.loads(error_file.read_text()).get("message") if error_file.exists() else None
        return {
            "status": outcome,
            "cpi_count": status.get("cpi_count", listing["saved_cpi_count"]),
            **listing,
            "dropped_tail_pulses": status.get("dropped_tail_pulses", 0),
            "error": error,
            "output": str(self.path),
            "capture": str(capture) if (capture / "manifest.json").is_file() else recorded,
            "capture_kind": "frontend_recorded"
            if not (capture / "manifest.json").is_file()
            and source.get("kind") == "frontend_recorded"
            else "recorded",
            "cpi_pulses": self.description["cpi_pulses"],
            "live": False,
            "config_available": self.config is not None,
            "elapsed_s": status.get("elapsed_s"),
            "resource_plan": status.get("resource_plan"),
            "metrics": status.get("metrics", {}),
        }

    def product(self, index):
        """以实际已提交索引检查访问，避免恢复运行中的缺失前缀被误当成结果。"""
        if not (self.path / f"cpi_{index:06d}" / "result.json").is_file():
            raise ValueError("该 CPI 没有完整保存的结果")
        return self.path / f"cpi_{index:06d}"


class RunCatalog:
    """自动发现输出目录，同时持久登记用户显式打开的外部运行目录。"""

    def __init__(self, root):
        """目录索引只保存位置，不复制大型数组。"""
        self.root = Path(root).resolve()
        self.registry = self.root / "catalog.json"

    def _identity(self, path):
        if path.parent == self.root and re.fullmatch(r"[\w-]+", path.name):
            return path.name
        return "imported-" + hashlib.sha256(str(path).encode()).hexdigest()[:20]

    def paths(self):
        """合并自动发现与显式导入；不会在用户磁盘上递归搜索实验。"""
        registered = json.loads(self.registry.read_text()) if self.registry.exists() else {}
        paths = {key: Path(value) for key, value in registered.items()}
        for file in self.root.glob("*/run.json"):
            path = file.parent.resolve()
            paths[self._identity(path)] = path
        return paths

    def get(self, identity):
        """仅允许已发现或已登记的实验标识，不将 URL 拼接成任意文件路径。"""
        paths = self.paths()
        if identity not in paths:
            raise KeyError("运行不存在；可通过打开实验目录登记已有结果")
        return SavedRun(paths[identity])

    def register(self, path):
        """验证运行清单后登记已有实验，不覆盖、不迁移原始目录。"""
        path = Path(path).expanduser().resolve()
        saved = SavedRun(path)
        saved.state()
        identity = self._identity(path)
        self.root.mkdir(parents=True, exist_ok=True)
        entries = json.loads(self.registry.read_text()) if self.registry.exists() else {}
        entries[identity] = str(path)
        _json_write(self.registry, entries)
        return identity

    def list(self):
        """损坏实验作为诊断项保留，单个坏清单不阻断整个历史列表。"""
        items = []
        for identity, path in self.paths().items():
            try:
                saved = SavedRun(path)
                state = saved.state()
                config = saved.config or {}
                source = config.get("source", {}).get(
                    "kind", saved.description.get("source", {}).get("source", "unknown")
                )
                stamp = (path / "run.json").stat().st_mtime
                items.append(
                    {
                        "id": identity,
                        **state,
                        "source_kind": source,
                        "mode": config.get("radar", {}).get("mode"),
                        "created_at": datetime.fromtimestamp(stamp, UTC).isoformat(),
                    }
                )
            except (ValueError, OSError, KeyError, TypeError) as exc:
                items.append(
                    {"id": identity, "output": str(path), "status": "unreadable", "error": str(exc)}
                )
        return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)
