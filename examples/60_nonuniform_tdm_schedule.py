"""非周期 TDM 事件时间表的表示和拒绝边界可视化。

运行：``uv run --extra viz python examples/60_nonuniform_tdm_schedule.py``。
输出写入 ``artifacts/nonuniform-tdm-schedule/``。该例只展示调度协议，不把
事件表伪造成已经完成的虚拟阵列测角；真实后端应保留物理通道并使用非均匀 Doppler。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main():
    """输出事件时间、Tx 归属和固定循环边界图。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "STHeiti",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    times_us = np.array([0.0, 60.0, 130.0, 190.0, 260.0, 320.0])
    events = np.array([0, 1, 0, 1, 0, 1])
    intervals_us = np.diff(times_us, prepend=np.nan)
    output = Path("artifacts/nonuniform-tdm-schedule")
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), constrained_layout=True)
    colors = np.where(events == 0, "#2563eb", "#dc2626")
    axes[0].stem(times_us, events, linefmt="#64748b", markerfmt=" ", basefmt=" ")
    axes[0].scatter(times_us, events, c=colors, s=65, zorder=3)
    for time, tx in zip(times_us, events, strict=True):
        axes[0].annotate(
            f"Tx{tx}", (time, tx), xytext=(0, 8), textcoords="offset points", ha="center"
        )
    axes[0].set_yticks([0, 1], ["Tx0", "Tx1"])
    axes[0].set_xlabel("事件绝对时间 (μs)")
    axes[0].set_title("非周期 TDM：事件时间和 Tx 归属")
    axes[0].grid(alpha=0.25)
    axes[1].bar(times_us, np.nan_to_num(intervals_us, nan=0.0), width=18, color="#7c3aed")
    axes[1].axhline(50.0, color="#111827", linestyle="--", label="名义 PRI = 50 μs")
    axes[1].set_xlabel("事件结束时间 (μs)")
    axes[1].set_ylabel("与前一事件的间隔 (μs)")
    axes[1].set_title("间隔不再是常数：不能直接形成规则虚拟慢时间")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.text(
        0.01,
        0.005,
        "观察：真实事件时间必须进入 RangeProfileBlock；固定循环解复用应拒绝，"
        "后端改用实际时间 Doppler。",
        fontsize=9,
    )
    fig.savefig(output / "nonuniform-tdm-schedule.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    summary = {
        "schedule_kind": "nonuniform",
        "event_times_s": (times_us * 1e-6).tolist(),
        "event_tx_indices": events.tolist(),
        "intervals_s": (np.diff(times_us) * 1e-6).tolist(),
        "nominal_pri_s": 50e-6,
        "next_step": "保留物理通道并配置 NonuniformDoppler",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output.resolve()), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
