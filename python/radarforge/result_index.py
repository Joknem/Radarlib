"""固定大小的运行结果索引，路径按 CPI 编号计算，不累计路径字符串列表。"""

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True, eq=False)
class ResultPaths(Sequence):
    """已提交的连续 CPI 路径；支持 len、索引、切片和逐项迭代。

    JSON 保存 root/start/count/step 四个字段。Python 调用者显式 list(index)
    可取得旧式列表，但其内存由调用者承担。恢复运行的 start 可以非零。
    """

    root: str | None
    start: int = 0
    count: int = 0
    step: int = 1

    def __len__(self):
        """返回本次运行实际保存的 CPI 数量。"""
        return self.count

    def __getitem__(self, item):
        """按需计算单一路径；切片仍为固定大小索引。"""
        sequence = range(self.start, self.start + self.count * self.step, self.step)
        if isinstance(item, slice):
            selected = sequence[item]
            return ResultPaths(self.root, selected.start, len(selected), selected.step)
        number = sequence[operator.index(item)]
        return str(Path(self.root) / f"cpi_{number:06d}")

    def __eq__(self, other):
        """可与旧路径序列比较；比较本身不构造全量列表。"""
        if isinstance(other, ResultPaths):
            return (self.root, self.start, self.count, self.step) == (
                other.root,
                other.start,
                other.count,
                other.step,
            )
        return (
            isinstance(other, Sequence)
            and len(self) == len(other)
            and all(a == b for a, b in zip(self, other, strict=True))
        )
