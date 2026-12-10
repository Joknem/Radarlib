"""比较 CA、OS 与上尾裁剪均值 CFAR 在局部强污染下的背景估计。

这是一个小型可复现实验，不调用 Scene 或目标真值参与检测。合成图只把
弱目标和污染训练格的位置作为图形标记，方便解释为什么不同背景估计会产生
不同门限；长期输出写入被 Git 忽略的 artifacts 目录。
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import cfar_power_2d
from radarforge.evaluation import binomial_summary, calibrate_threshold
from radarforge.plotting import _setup_font


def run(output: Path) -> dict:
    """生成固定随机种子的二维功率图并返回可审计摘要。"""
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(6401)
    power = rng.exponential(1.0, size=(9, 121))
    cut = (4, 80)
    clutter = (4, 70)
    # CUT=80 的距离向训练范围是 70--77 与 83--90；70 的强值只污染训练区。
    power[cut] = 7.0
    power[clutter] = 50.0
    options = {
        "training_cells": (2, 8),
        "guard_cells": (1, 2),
        "training_axis": "range",
        "threshold_scale": 4.0,
    }
    results = {
        "CA": cfar_power_2d(power, method="ca", **options),
        "OS": cfar_power_2d(power, method="os", **options),
        "Trimmed": cfar_power_2d(power, method="trimmed", trim_fraction=0.25, **options),
    }

    # 独立 H0 标定和验证只评估固定 CUT；不把同一幅图中的相邻距离格
    # 当作独立样本。正式任务应按自己的接收链和背景模型重新生成这两组数据。
    calibration_options = {
        "training_cells": (2, 8),
        "guard_cells": (1, 2),
        "training_axis": "range",
        "method": "trimmed",
        "trim_fraction": 0.25,
    }
    calibration_rng = np.random.default_rng(6402)
    calibration_ratios = []
    calibration_trials = 2048
    validation_trials = 2048
    for _ in range(calibration_trials):
        h0 = calibration_rng.exponential(1.0, size=power.shape)
        calibrated = cfar_power_2d(h0, threshold_scale=1.0, **calibration_options)
        calibration_ratios.append(float(h0[cut] / calibrated.background_power[cut]))
    calibration = calibrate_threshold(calibration_ratios, pfa=0.02)
    validation_rng = np.random.default_rng(6403)
    false_alarms = 0
    for _ in range(validation_trials):
        h0 = validation_rng.exponential(1.0, size=power.shape)
        validated = cfar_power_2d(
            h0, threshold_scale=calibration["threshold_scale"], **calibration_options
        )
        false_alarms += int(validated.detections[cut])

    _setup_font()
    x = np.arange(power.shape[1])
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    db = 10 * np.log10(np.maximum(power[cut[0]], 1e-12))
    axes[0].plot(x, db, color="0.25", linewidth=1.2, label="实际功率")
    colors = {"CA": "tab:blue", "OS": "tab:orange", "Trimmed": "tab:green"}
    for name, result in results.items():
        threshold = result.threshold_power[cut[0]]
        axes[0].plot(
            x,
            10 * np.log10(np.maximum(threshold, 1e-12)),
            color=colors[name],
            label=f"{name} 门限",
        )
    axes[0].axvline(cut[1], color="black", linestyle="--", label="弱目标 CUT")
    axes[0].axvline(clutter[1], color="red", linestyle=":", label="训练区污染")
    axes[0].set(
        title="距离向功率与 CFAR 门限（第 4 个 Doppler 单元）",
        xlabel="距离单元",
        ylabel="功率 / dB（合成线性功率）",
        xlim=(50, 105),
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=9)

    # 用二维掩码显示门限变化；颜色只表示是否检测，不把它解释为概率图。
    for name, result in results.items():
        axes[1].plot(
            x,
            result.detections[cut[0]].astype(int),
            drawstyle="steps-mid",
            color=colors[name],
            label=f"{name} 检测掩码",
        )
    axes[1].axvline(cut[1], color="black", linestyle="--")
    axes[1].axvline(clutter[1], color="red", linestyle=":")
    axes[1].set(
        title="同一观测上的检测掩码（1=检测，0=未检测）",
        xlabel="距离单元",
        ylabel="检测",
        ylim=(-0.05, 1.05),
        xlim=(50, 105),
    )
    axes[1].grid(alpha=0.25)
    axes[1].legend(ncol=3, fontsize=9)
    figure.suptitle(
        "上尾裁剪均值 CFAR：强训练污染会抬高 CA 门限，裁剪分支必须独立标定",
        fontsize=13,
    )
    figure.savefig(output / "background-comparison.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, (name, result) in zip(axes, results.items(), strict=True):
        with np.errstate(divide="ignore", invalid="ignore"):
            margin = 10 * np.log10(
                np.divide(
                    power,
                    result.threshold_power,
                    out=np.full_like(power, np.nan),
                    where=np.isfinite(result.threshold_power) & (result.threshold_power > 0),
                )
            )
        image = axis.imshow(
            np.clip(margin, -10, 10),
            origin="lower",
            aspect="auto",
            cmap="coolwarm",
            vmin=-10,
            vmax=10,
        )
        axis.scatter([cut[1]], [cut[0]], marker="x", color="black", label="弱目标 CUT")
        axis.scatter([clutter[1]], [clutter[0]], marker="o", facecolors="none", color="black")
        axis.set(title=f"{name}：CUT/门限裕量", xlabel="距离单元", ylabel="Doppler 单元")
        axis.legend(fontsize=8, loc="upper right")
        figure.colorbar(image, ax=axis, label="裕量 / dB")
    figure.suptitle("门限裕量图：正值表示该单元超过门限", fontsize=13)
    figure.savefig(output / "threshold-comparison.png", dpi=150)
    plt.close(figure)

    summary = {
        "version": version("radarforge"),
        "seed": 6401,
        "shape": list(power.shape),
        "cut": list(cut),
        "contaminated_training_cell": list(clutter),
        "options": options | {"trim_fraction": 0.25},
        "branches": {
            name: {
                "background_model": result.background_model,
                "background_at_cut": float(result.background_power[cut]),
                "threshold_at_cut": float(result.threshold_power[cut]),
                "detected_at_cut": bool(result.detections[cut]),
                "detected_cells": int(result.detections.sum()),
            }
            for name, result in results.items()
        },
        "independent_calibration": {
            "pfa_requested": 0.02,
            "calibration_trials": len(calibration_ratios),
            "validation_trials": validation_trials,
            "threshold_scale": calibration["threshold_scale"],
            "order_statistic_rank": calibration["order_statistic_rank"],
            "validation_false_alarms": false_alarms,
            "validation_summary": binomial_summary(false_alarms, validation_trials),
            "seed_streams": {"calibration": 6402, "validation": 6403},
        },
        "interpretation": (
            "CUT 和污染位置只用于图形标记；检测器只接收合成功率图。"
            "trimmed 分支没有解析 Pfa，threshold_scale=4 仅用于演示，"
            "正式使用必须由独立完整观测标定。"
        ),
    }
    (output / "report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="比较局部污染下的三种 CFAR 背景估计")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/trimmed-cfar"),
        help="被 Git 忽略的输出目录",
    )
    args = parser.parse_args()
    summary = run(args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
