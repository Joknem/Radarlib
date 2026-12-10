"""绘制任意固定 TDM 循环的时隙、虚拟通道和时间偏移。

该示例只展示调度协议，不把一张漂亮的图当作测角精度证明。运行后可观察：

    * 循环 ``[2, -1, 0, 1]`` 如何在连续脉冲中重复，``-1`` 是保护空时隙；
* 虚拟通道仍按 ``Tx → Rx`` 组织，而不是按时隙编号组织；
* Tx0/Tx1/Tx2 相对于循环起点的时间偏移不同，Doppler 补偿必须使用它们。

图和 JSON 写入被 Git 忽略的 ``artifacts/tdm-schedule/``。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_schedule():
    """构造一个三 Tx、四 Rx、非自然编号顺序的固定循环。"""
    cycle = np.array([2, -1, 0, 1], dtype=int)
    n_cycles, n_rx, n_tx = 4, 4, 3
    events = np.tile(cycle, n_cycles)
    slot_period_s = 20e-6
    slot_for_tx = np.empty(n_tx, dtype=int)
    slot_for_tx[cycle[cycle >= 0]] = np.flatnonzero(cycle >= 0)
    return {
        "cycle_tx_indices": cycle.tolist(),
        "event_tx_indices": events.tolist(),
        "slot_period_s": slot_period_s,
        "channel_time_offsets_s": np.repeat(slot_for_tx * slot_period_s, n_rx).tolist(),
        "virtual_channel_map": [[tx, rx] for tx in range(n_tx) for rx in range(n_rx)],
    }


def main():
    """生成调度示意图和可供测试复用的元数据摘要。"""
    import matplotlib.pyplot as plt

    # 优先选择常见中文字体；没有这些字体时 Matplotlib 会回退到默认字体，
    # 图形仍可生成，但中文标签可能显示为空方框。
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "STHeiti",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    schedule = build_schedule()
    output = Path("artifacts/tdm-schedule")
    output.mkdir(parents=True, exist_ok=True)
    events = np.asarray(schedule["event_tx_indices"])
    times_us = np.arange(len(events)) * schedule["slot_period_s"] * 1e6
    offsets_us = np.asarray(schedule["channel_time_offsets_s"]) * 1e6

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    colors = {-1: "#9ca3af", 0: "#2563eb", 1: "#16a34a", 2: "#dc2626"}
    axes[0].step(times_us, events, where="post", color="#111827", linewidth=1.5)
    axes[0].scatter(times_us, events, c=[colors[int(v)] for v in events], s=34, zorder=3)
    axes[0].set_yticks([-1, 0, 1, 2], ["空闲", "Tx0", "Tx1", "Tx2"])
    axes[0].set_ylabel("发射机")
    axes[0].set_title("固定循环 [2, -1, 0, 1] 的绝对时隙表")
    axes[0].grid(alpha=0.25)

    mapping = np.asarray(schedule["virtual_channel_map"])
    axes[1].imshow(mapping[:, :1], aspect="auto", cmap="viridis")
    axes[1].set_yticks(np.arange(len(mapping)), [f"Tx{tx}/Rx{rx}" for tx, rx in mapping])
    axes[1].set_xticks([0], ["虚拟通道"])
    axes[1].set_title("虚拟阵列顺序：按 Tx 编号，再按 Rx 编号")

    axes[2].bar(np.arange(len(offsets_us)), offsets_us, color="#7c3aed")
    axes[2].set_xticks(
        np.arange(len(offsets_us)),
        [f"Tx{tx}/Rx{rx}" for tx, rx in mapping],
        rotation=45,
        ha="right",
    )
    axes[2].set_ylabel("相对循环起点的时差 (μs)")
    axes[2].set_title("Doppler 补偿使用实际时隙，而非 Tx 编号")
    axes[2].grid(axis="y", alpha=0.25)

    fig.text(
        0.01,
        0.01,
        "观察：Tx2 在循环起点发射，-1 是保护空时隙，Tx0/Tx1 使用后续时隙；"
        "异常先检查事件表是否按同一循环重复。",
        fontsize=9,
    )
    fig.savefig(output / "tdm-schedule.png", dpi=160)
    plt.close(fig)
    (output / "schedule.json").write_text(
        json.dumps(schedule, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output.resolve()), "cycle": schedule["cycle_tx_indices"]}))


if __name__ == "__main__":
    main()
