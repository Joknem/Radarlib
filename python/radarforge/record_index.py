"""标准距离像的可选脉冲索引；定长 NPY 表将脉冲映射到 JSONL 字节位置。"""

import json

import numpy as np


def write_pulse_index(path, block_count, pulse_count):
    """结束记录时顺序构建 (块数,3) int64 表，不把全部 JSON 行放入内存。

    三列依次为绝对脉冲起点、脉冲数量、blocks.jsonl 的字节偏移。
    老检查点续写的早期索引可能没有计数字段，此时只读取 NPY 头部。
    """
    target = path / "pulse_index.npy"
    table = np.lib.format.open_memmap(target, mode="w+", dtype="<i8", shape=(block_count, 3))
    pulse = 0
    with (path / "blocks.jsonl").open("rb") as stream:
        for index in range(block_count):
            offset = stream.tell()
            entry = json.loads(stream.readline())
            count = entry.get("pulse_count")
            if count is None:
                filename = path / entry["arrays"]["data"]["file"]
                if filename.resolve().parent != path.resolve():
                    raise ValueError("记录数组路径越界")
                data = np.load(filename, mmap_mode="r", allow_pickle=False)
                count = data.shape[1]
                del data
            if type(count) is not int or count < 1 or entry.get("pulse_start", pulse) != pulse:
                raise ValueError("记录索引的脉冲计数不连续")
            table[index] = pulse, count, offset
            pulse += count
        if stream.read(1) or pulse != pulse_count:
            raise ValueError("记录块数或总脉冲数与索引不一致")
    table.flush()
    del table
    return target


def read_pulse_index(source):
    """校验索引文件摘要、布局及连续性，再映射定长表；旧容器返回 None。"""
    manifest = source._manifest
    description = manifest.get("pulse_index") if manifest["schema_version"] == 2 else None
    if description is None:
        return None
    if description.get("format") != "pulse-offsets-v1":
        raise ValueError("不支持的脉冲索引格式")
    table = np.load(source._file(description), mmap_mode="r", allow_pickle=False)
    if table.dtype != np.dtype("<i8") or table.shape != (manifest["block_count"], 3):
        raise ValueError("脉冲索引必须为 (块数,3) 的 little-endian int64")
    pulse, previous_offset = 0, -1
    for start, count, offset in table:
        if start != pulse or count < 1 or offset <= previous_offset or (pulse == 0 and offset != 0):
            raise ValueError("脉冲索引的坐标或字节偏移不连续")
        pulse += int(count)
        previous_offset = int(offset)
    if pulse != manifest["layout"]["pulses"]:
        raise ValueError("脉冲索引总数与清单不一致")
    return table


def indexed_entries(source, start_pulse):
    """从包含目标脉冲的块开始读取；逐行检查偏移和脉冲数量。"""
    table = source._pulse_index
    total = source._manifest["layout"]["pulses"]
    if start_pulse == total:
        return
    first = max(0, int(np.searchsorted(table[:, 0], start_pulse, side="right")) - 1)
    with source._file(source._manifest["index"]).open("rb") as stream:
        stream.seek(int(table[first, 2]))
        for number in range(first, len(table)):
            start, count, offset = map(int, table[number])
            if stream.tell() != offset:
                raise ValueError("脉冲索引字节偏移与块索引不一致")
            entry = json.loads(stream.readline())
            if entry.get("pulse_start", start) != start or entry.get("pulse_count", count) != count:
                raise ValueError("脉冲索引与块描述不一致")
            yield entry, start, count
        if stream.read(1):
            raise ValueError("记录索引块数与清单不一致")
