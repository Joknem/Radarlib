"""在线因果运动先验：当前 CPI 启动跟踪，下一 CPI 才使用历史对齐。

与示例 48 的离线两遍流程不同，本例只建立一次 `RadarRun`：

* 当前 CPI 先用单元级空间快拍得到可跟踪方位；
* CPI 结束后，`PlanarTracker` 的确认结果更新在线先验；
* 后续 CPI 才按距离门选择运动先验并对齐历史。

这使“不能偷看未来”的时间顺序可在结果元数据和检查点恢复中复核。
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np

from radarforge import MemorySource, MotionAlignedHistorySelector, PlanarTracker, RadarRun
from radarforge.config import build_run


def run_experiment(output="artifacts/online-motion-prior"):
    """运行在线实验、恢复分支和可视化诊断。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    # 复用双目标 PD 仿真参数，但从本例自己的配置入口装配处理器。
    configuration = runpy.run_path(str(Path(__file__).with_name("48_motion_prior_bank.py")))[
        "configuration"
    ]()
    assembled = build_run(configuration)
    block = assembled.source.radar.acquire(
        assembled.source.scene, **assembled.source.options
    ).range_profiles
    roi = tuple(
        int(value)
        for value in np.flatnonzero((block.range_axis_m >= 450) & (block.range_axis_m <= 1100))
    )
    selector = MotionAlignedHistorySelector.from_online(
        {
            "min_samples": 4,
            "max_position_rmse_m": 30.0,
            "max_history": 12,
            "max_track_age_s": 1.0,
        },
        range_indices=roi,
        history_cpis=4,
        min_cpis=2,
        max_age_s=0.3,
        range_gate_m=45.0,
        interpolation_half_width=12,
    )
    processor = assembled.processor.with_step("snapshots", selector)
    tracker = PlanarTracker(
        measurement_std_m=8.0,
        acceleration_std_mps2=2.0,
        confirmation_hits=2,
        max_misses=3,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "online-checkpoint.json"

    # 完整在线运行。after_result 只在本 CPI 结束后更新 bank。
    results = list(
        RadarRun(
            MemorySource(block, block_pulses=17),
            processor,
            cpi_pulses=32,
            tracker=tracker,
        ).iter_results()
    )
    # 在 CPI 4 边界停止，恢复时要求在线先验和跟踪器状态同时一致。
    list(
        RadarRun(
            MemorySource(block, block_pulses=17),
            processor,
            cpi_pulses=32,
            tracker=tracker,
            checkpoint_path=checkpoint,
            stop_cpi=4,
        ).iter_results()
    )
    resumed = list(
        RadarRun(
            MemorySource(block, block_pulses=19),
            processor,
            cpi_pulses=32,
            tracker=tracker,
            resume_from=checkpoint,
        ).iter_results()
    )
    resumed_equal = all(
        np.array_equal(left.rdm.data, right.rdm.data) and left.detections == right.detections
        for left, right in zip(resumed, results[4:], strict=True)
    )

    times = np.asarray([float(np.mean(item.range_profiles.pulse_times_s)) for item in results])
    bootstrap_count, aligned_count, ambiguous_track_count, selected = [], [], [], {}
    # 这里只为画图按距离门拆成两条观测序列；算法本身没有读取仿真目标真值。
    near_angle_series, far_angle_series = [], []
    status_rows = []
    for _time_s, result in zip(times, results, strict=True):
        bootstrap = aligned = 0
        ambiguous_tracks = sum(track.association_status == "ambiguous" for track in result.tracks)
        near_angles, far_angles = [], []
        statuses = []
        for point, spectrum in zip(result.detections, result.angle_spectra, strict=True):
            if spectrum is None:
                statuses.append("none")
                continue
            selection = spectrum.spatial_metadata.get("snapshots", {}).get("selection", {})
            history = selection.get("history", {})
            if selection.get("online_bootstrap"):
                bootstrap += 1
                statuses.append("bootstrap")
            elif history.get("selected_prior"):
                aligned += 1
                track_id = int(history["selected_prior"]["track_id"])
                selected[track_id] = selected.get(track_id, 0) + 1
                statuses.append(f"prior-{track_id}")
            else:
                statuses.append(str(history.get("status", "unavailable")))
            if point.azimuth_deg is not None:
                if point.range_m < 750.0:
                    near_angles.append(float(point.azimuth_deg))
                else:
                    far_angles.append(float(point.azimuth_deg))
        bootstrap_count.append(bootstrap)
        aligned_count.append(aligned)
        ambiguous_track_count.append(int(ambiguous_tracks))
        status_rows.append(statuses)
        near_angle_series.append(None if not near_angles else float(np.mean(near_angles)))
        far_angle_series.append(None if not far_angles else float(np.mean(far_angles)))

    # 由本例的二维位置计算几何方位：atan2(y, x)，不是沿用其他示例的角度。
    config_target_angles = [0.0, float(np.degrees(np.arctan2(-120.0, 900.0)))]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    axes[0, 0].plot(times, near_angle_series, "o-", label="近距观测角")
    axes[0, 0].plot(times, far_angle_series, "s-", label="远距观测角")
    for angle in config_target_angles:
        axes[0, 0].axhline(angle, linestyle="--", alpha=0.6, label=f"评分参考 {angle:g}°")
    axes[0, 0].set(xlabel="CPI 中点时间 / s", ylabel="方位角 / °", title="在线因果测角时间线")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].bar(times, bootstrap_count, width=0.0006, label="当前 CPI 启动快拍")
    axes[0, 1].bar(
        times,
        aligned_count,
        width=0.0006,
        bottom=bootstrap_count,
        label="前序先验 + 历史对齐",
    )
    axes[0, 1].set(
        xlabel="CPI 中点时间 / s",
        ylabel="检测单元数",
        title="先验可用性与关联歧义",
    )
    axes[0, 1].legend(fontsize=8)
    ambiguity_axis = axes[0, 1].twinx()
    ambiguity_axis.plot(
        times,
        ambiguous_track_count,
        "k^--",
        label="关联歧义航迹数",
    )
    ambiguity_axis.set_ylabel("航迹数")
    ambiguity_axis.legend(loc="center right", fontsize=8)

    if selected:
        ids = list(sorted(selected))
        axes[1, 0].bar([str(item) for item in ids], [selected[item] for item in ids])
    axes[1, 0].set(xlabel="在线先验 track_id", ylabel="唯一选中次数", title="因果 bank 选择计数")
    axes[1, 0].text(
        0.02,
        0.95,
        f"恢复后产品一致：{resumed_equal}",
        transform=axes[1, 0].transAxes,
        va="top",
    )

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.96,
        "数据顺序\n"
        "1. 输入距离像：(8, 256, 671)\n"
        "2. 每 CPI： (8, 32, 671)\n"
        "3. 启动快拍：(8, 1) 当前 RDM 单元\n"
        "4. 对齐快拍：(8, 32) 前序历史列\n"
        f"5. 检查点恢复：{resumed_equal}\n\n"
        "bootstrap 只用于启动跟踪；\n"
        "prior-* 才表示使用前序拟合先验。",
        transform=axes[1, 1].transAxes,
        va="top",
    )
    fig.suptitle("RadarForge：在线因果运动先验与检查点恢复", fontsize=14)
    fig.savefig(output / "online-motion-prior.png", dpi=160)
    plt.close(fig)

    report = {
        "input_shape": list(block.data.shape),
        "cpi_shape": [block.data.shape[0], 32, block.data.shape[2]],
        "cpi_count": len(results),
        "bootstrap_count": bootstrap_count,
        "aligned_count": aligned_count,
        "ambiguous_track_count": ambiguous_track_count,
        "selected_counts": selected,
        "status_rows": status_rows,
        "resumed_cpis": len(resumed),
        "resumed_equal": resumed_equal,
        "causal_rule": "after_result 只更新下一 CPI；当前 CPI 不读取自己的先验更新",
        "reference_angles_deg": config_target_angles,
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/online-motion-prior")
    args = parser.parse_args()
    print(Path(args.output).resolve())
    run_experiment(args.output)
