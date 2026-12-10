"""在完整 PD/FMCW 前端的复数距离像上验收三类 CFAR。

每个场景先用无目标真实前端观测标定门限，再用独立无目标和有目标观测验证。
输出写入 ``artifacts/frontend-cfar-matrix/``；这里的样本量是可快速复现的先导
实验，正式虚警保证仍需按目标 Pfa 增加独立采集数。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import PointTarget
from radarforge.plotting import _setup_font
from radarforge.validation import ValidationCase, run_frontend_cfar_case


def build_cases():
    """构造 PD/FMCW 的白噪声和快时间 FIR 相关四个前端场景。"""
    cases = []
    for mode in ("pd", "fmcw"):
        for label, taps in (("white", (1.0,)), ("fir_correlated", (0.25, 0.5, 0.25))):
            common = dict(mode=mode, channels=1, pulses=32, snapshots=32, receiver_taps=taps)
            h0 = ValidationCase(f"{mode}-{label}-h0", family="false_alarm", **common)
            h1 = ValidationCase(
                f"{mode}-{label}-h1",
                family="detection",
                targets=(PointTarget(1200, 8),),
                snr_db=15,
                **common,
            )
            cases.append((f"{mode.upper()} / {label}", h0, h1))
    return cases


def render_heatmap(reports, metric, title, filename, output):
    """把完整前端的场景×算法统计渲染为一张中文热图。"""
    methods = ("CA", "OS", "Trimmed")
    labels = list(reports)
    value_key = "mean" if metric.endswith("fraction") else "rate"
    matrix = np.array(
        [
            [reports[label]["summary"][method][metric][value_key] for method in methods]
            for label in labels
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]:.3f}", ha="center", va="center", color="white")
    ax.set(
        xticks=np.arange(len(methods)),
        xticklabels=methods,
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        xlabel="CFAR 分支",
        ylabel="完整前端场景",
        title=title,
    )
    fig.colorbar(image, ax=ax, label="比例")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.text(
        0.5,
        0.02,
        "每一行使用独立 H0 标定；每个统计点的分母是完整 RangeProfileBlock 采集",
        ha="center",
        fontsize=9,
    )
    path = output / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    """执行四个完整前端场景并输出报告、图形和数据形状。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/frontend-cfar-matrix"))
    parser.add_argument("--calibration-trials", type=int, default=64)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261027)
    args = parser.parse_args()
    _setup_font()
    reports = {}
    for label, h0, h1 in build_cases():
        reports[label] = run_frontend_cfar_case(
            h0,
            h1,
            calibration_trials=args.calibration_trials,
            validation_trials=args.trials,
            seed=args.seed,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "calibration_trials": args.calibration_trials,
                "validation_trials": args.trials,
                "seed": args.seed,
                "cases": reports,
                "interpretation": (
                    "数据经过真实 PD/FMCW 前端，H0 固定 CUT 虚警、全图比例和 H1 目标检测"
                    "使用不同统计范围；"
                    "FIR 相关背景结果仍只适用于当前接收链。"
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    figure_paths = [
        render_heatmap(
            reports,
            "h0_cut_false_alarm",
            "完整 PD/FMCW 前端：固定 CUT 虚警率",
            "false-alarm-rates.png",
            args.output,
        ),
        render_heatmap(
            reports,
            "h0_map_false_alarm_fraction",
            "完整 PD/FMCW 前端：全图虚警比例",
            "map-false-alarm-rates.png",
            args.output,
        ),
        render_heatmap(
            reports,
            "h1_all_detected",
            "完整 PD/FMCW 前端：距离/Doppler 门内检测率",
            "detection-rates.png",
            args.output,
        ),
    ]
    shapes = {
        label: {
            "h0_range_profile_shape": report["first"]["h0_range_profile_shape"],
            "h1_range_profile_shape": report["first"]["h1_range_profile_shape"],
        }
        for label, report in reports.items()
    }
    (args.output / "shapes.json").write_text(
        json.dumps(shapes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(report_path),
                "figures": [str(path) for path in figure_paths],
                "shapes": shapes,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
