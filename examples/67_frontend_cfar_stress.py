"""完整前端 CFAR 压力场景：多通道、低 SNR、强弱目标和标准回放。

所有场景都复用 ``RangeProfileBlock → RadarProcessor``。每个场景先独立标定
门限，再保存第一份 H0/H1 观测并用 ``RecordedSource`` 重放；输出用于诊断，
不把先导样本量写成普适虚警率。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import PointTarget
from radarforge.plotting import _setup_font
from radarforge.validation import ValidationCase, run_frontend_cfar_case


def build_cases():
    """返回多通道、低 SNR 和强弱目标训练污染场景。"""
    cases = []
    for mode in ("pd", "fmcw"):
        cases.append(
            (
                f"{mode.upper()} / 4ch sum",
                ValidationCase(
                    f"{mode}-4ch-h0",
                    family="false_alarm",
                    mode=mode,
                    channels=4,
                    pulses=32,
                    snapshots=32,
                ),
                ValidationCase(
                    f"{mode}-4ch-h1",
                    family="detection",
                    mode=mode,
                    channels=4,
                    pulses=32,
                    snapshots=32,
                    snr_db=10,
                    targets=(PointTarget(1200, 8),),
                ),
                True,
            )
        )
        for condition, noise_correlation, gain_db, phase_deg in (
            ("4ch corr", 0.7, 0.0, 0.0),
            ("4ch corr+mis", 0.7, 3.0, 20.0),
        ):
            common = dict(
                mode=mode,
                channels=4,
                pulses=32,
                snapshots=32,
                noise_correlation=noise_correlation,
                residual_gain_db=gain_db,
                residual_phase_deg=phase_deg,
            )
            cases.append(
                (
                    f"{mode.upper()} / {condition}",
                    ValidationCase(
                        f"{mode}-{condition.replace('+', '-')}-h0",
                        family="false_alarm",
                        **common,
                    ),
                    ValidationCase(
                        f"{mode}-{condition.replace('+', '-')}-h1",
                        family="detection",
                        snr_db=10,
                        targets=(PointTarget(1200, 8),),
                        **common,
                    ),
                    True,
                )
            )
        cases.append(
            (
                f"{mode.upper()} / -15 dB",
                ValidationCase(
                    f"{mode}-low-h0",
                    family="false_alarm",
                    mode=mode,
                    channels=1,
                    pulses=32,
                    snapshots=32,
                ),
                ValidationCase(
                    f"{mode}-low-h1",
                    family="detection",
                    mode=mode,
                    channels=1,
                    pulses=32,
                    snapshots=32,
                    snr_db=-15,
                    targets=(PointTarget(1200, 8),),
                ),
                False,
            )
        )
        cases.append(
            (
                f"{mode.upper()} / strong+weak",
                ValidationCase(
                    f"{mode}-contaminated-h0",
                    family="false_alarm",
                    mode=mode,
                    channels=1,
                    pulses=32,
                    snapshots=32,
                ),
                ValidationCase(
                    f"{mode}-contaminated-h1",
                    family="detection",
                    mode=mode,
                    channels=1,
                    pulses=32,
                    snapshots=32,
                    snr_db=20,
                    # 强目标放在固定 CUT 左侧训练区附近；弱目标位于 1200 m CUT。
                    targets=(
                        PointTarget(1050, 0, complex_scattering=3),
                        PointTarget(1200, 8),
                    ),
                ),
                False,
            )
        )
    return cases


def render_heatmap(reports, metric, value_key, title, filename, output):
    """渲染场景×算法矩阵；连续均值和二元事件使用显式字段。"""
    methods = ("CA", "OS", "Trimmed")
    labels = list(reports)
    matrix = np.array(
        [
            [reports[label]["summary"][method][metric][value_key] for method in methods]
            for label in labels
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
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
        ylabel="压力场景",
        title=title,
    )
    fig.colorbar(image, ax=ax, label="比例")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.text(
        0.5,
        0.02,
        "每行独立 H0 标定；多通道分支使用所有有效接收通道的功率和",
        ha="center",
        fontsize=9,
    )
    path = output / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    """运行压力场景并保存报告、回放记录和诊断图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/frontend-cfar-stress"))
    parser.add_argument("--calibration-trials", type=int, default=64)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--target-pfa", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20261027)
    args = parser.parse_args()
    _setup_font()
    args.output.mkdir(parents=True, exist_ok=True)
    records_root = args.output / "records"
    shutil.rmtree(records_root, ignore_errors=True)
    reports = {}
    for label, h0, h1, sum_channels in build_cases():
        slug = label.lower().replace(" ", "-").replace("/", "")
        reports[label] = {
            "h0_case": h0.describe(),
            "h1_case": h1.describe(),
            "sum_channels": sum_channels,
            "result": run_frontend_cfar_case(
                h0,
                h1,
                calibration_trials=args.calibration_trials,
                validation_trials=args.trials,
                seed=args.seed,
                target_pfa=args.target_pfa,
                sum_channels=sum_channels,
                record_root=records_root / slug,
            ),
        }
    # 让图形只消费 result，报告仍保留完整场景配置。
    result_reports = {label: value["result"] for label, value in reports.items()}
    args.output.joinpath("report.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "calibration_trials": args.calibration_trials,
                "validation_trials": args.trials,
                "seed": args.seed,
                "cases": reports,
                "interpretation": (
                    "低 SNR 与强弱目标属于 H1 条件任务；H0 虚警只来自无目标完整前端。"
                    "多通道 OS/Trimmed 仅使用独立标定倍率，不能使用单 look 解析 Pfa。"
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    figures = [
        render_heatmap(
            result_reports,
            "h0_cut_false_alarm",
            "rate",
            "压力场景：固定 CUT 虚警率",
            "false-alarm-rates.png",
            args.output,
        ),
        render_heatmap(
            result_reports,
            "h1_all_detected",
            "rate",
            "压力场景：全部目标门内检测率",
            "all-target-detection-rates.png",
            args.output,
        ),
        render_heatmap(
            result_reports,
            "h1_last_target_detected",
            "rate",
            "压力场景：最后一个（弱）目标检测率",
            "weak-target-detection-rates.png",
            args.output,
        ),
    ]
    print(
        json.dumps(
            {
                "report": str(args.output / "report.json"),
                "figures": [str(path) for path in figures],
                "record_root": str(records_root),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
