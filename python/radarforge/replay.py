"""按记录和算法身份隔离的 CPI 状态缓存，不改变正常处理链。"""

import json
import tempfile
from pathlib import Path

from .frontend_stream import _hash_value


class ReplayCheckpointCache:
    """只选目标之前的完整状态；身份变化形成新命名空间，不复用旧状态。"""

    def __init__(self, directory, source, processor, cpi_pulses, tracker):
        """来源需显式提供不可变观测身份，不能仅凭同一路径认作同一采集。"""
        provider = getattr(source, "replay_identity", None)
        if not callable(provider):
            raise ValueError("自动定位缓存需要来源提供 replay_identity；可不设缓存从头预热")
        self.identity = {
            "format": "radarforge-replay-cache-v1",
            "source": provider(),
            "processor": processor.describe(),
            "cpi_pulses": cpi_pulses,
            "tracking": None if tracker is None else tracker.parameters(),
        }
        self.path = Path(directory) / _hash_value(self.identity)

    def nearest(self, start_cpi):
        """以常量额外内存查找不晚于目标 CPI 的缓存，缺失时返回 None。"""
        selected, highest = None, 0
        for path in self.path.glob("cpi_*.json"):
            name = path.stem.removeprefix("cpi_")
            if name.isdecimal() and highest < int(name) <= start_cpi:
                highest, selected = int(name), path
        return selected

    def save(self, state):
        """独立临时文件原子提交，支持并发运行写入相同确定性状态。"""
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / f"cpi_{state['completed_cpis']:012d}.json"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path, suffix=".partial", delete=False
            ) as stream:
                temporary = Path(stream.name)
                json.dump(state, stream, ensure_ascii=False, allow_nan=False)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return target
