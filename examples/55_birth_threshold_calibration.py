"""用独立无目标背景样本标定 MHT 新生质量门并验证虚警率。

这里的背景是“CUT 功率 / 16 个独立训练功率均值”的指数功率替代模型，
用于演示统计接口和图形读法，不把它当成真实地杂波或设备噪声模型。重要的
数据形状是标定集 ``(N_calibration,)``、验证集 ``(N_validation,)``；每个
元素代表一次独立 CPI 在预先固定位置的 ``background_ratio_db``。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from radarforge import (
    MultiHypothesisPlanarTracker,
    apply_birth_ratio_calibration,
    calibrate_birth_ratio_threshold,
    indexed_seed,
    validate_birth_ratio_threshold,
)


def _background_ratio_samples(seed: int, count: int, *, training_cells: int) -> np.ndarray:
    """生成独立指数功率背景比，返回形状 ``(count,)``、单位 dB 的数组。"""
    if count < 1 or training_cells < 1:
        raise ValueError("count 和 training_cells 必须为正整数")
    rng = np.random.default_rng(seed)
    cut_power = rng.exponential(1.0, count)
    training_power = rng.gamma(training_cells, 1.0 / training_cells, count)
    return 10.0 * np.log10(cut_power / training_power)


def run_experiment(
    output="artifacts/birth-threshold-calibration",
    *,
    calibration_trials: int = 2048,
    validation_trials: int = 2048,
    training_cells: int = 16,
    target_false_birth_rate: float = 0.01,
    confidence: float = 0.95,
    seed: int = 20261027,
):
    """完成标定、独立验证、MHT 配置接入和四联图输出。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    if isinstance(calibration_trials, bool) or not isinstance(calibration_trials, int):
        raise ValueError("calibration_trials 必须为正整数")
    if isinstance(validation_trials, bool) or not isinstance(validation_trials, int):
        raise ValueError("validation_trials 必须为正整数")
    if calibration_trials < 1 or validation_trials < 1:
        raise ValueError("标定和验证试验数必须为正整数")
    if isinstance(training_cells, bool) or not isinstance(training_cells, int):
        raise ValueError("training_cells 必须为正整数")
    if not 0 < target_false_birth_rate < 1 or not 0 < confidence < 1:
        raise ValueError("目标虚警率和置信水平必须在 (0,1) 内")
    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    calibration_seed = indexed_seed(seed, "birth-threshold-calibration", 0, "calibration")
    validation_seed = indexed_seed(seed, "birth-threshold-calibration", 0, "validation")
    calibration_samples = _background_ratio_samples(
        calibration_seed, calibration_trials, training_cells=training_cells
    )
    validation_samples = _background_ratio_samples(
        validation_seed, validation_trials, training_cells=training_cells
    )
    calibration = calibrate_birth_ratio_threshold(
        calibration_samples,
        target_false_birth_rate=target_false_birth_rate,
        confidence=confidence,
        source="iid_exponential_power_surrogate_no_target",
    )
    validation = validate_birth_ratio_threshold(
        validation_samples,
        calibration["threshold_db"],
        confidence=confidence,
        target_false_birth_rate=target_false_birth_rate,
    )
    tracker = MultiHypothesisPlanarTracker(
        confirmation_hits=2,
        max_tracks=8,
        clutter_penalty=10.0,
    )
    calibrated_tracker = apply_birth_ratio_calibration(tracker, calibration)

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    bins = np.linspace(
        min(calibration_samples.min(), validation_samples.min()),
        max(calibration_samples.max(), validation_samples.max()),
        70,
    )
    axes[0, 0].hist(calibration_samples, bins=bins, density=True, alpha=0.48, label="标定集")
    axes[0, 0].hist(validation_samples, bins=bins, density=True, alpha=0.48, label="独立验证集")
    axes[0, 0].axvline(
        calibration["threshold_db"], color="black", linestyle="--", label="birth_ratio_db 门限"
    )
    axes[0, 0].set(
        title="无目标背景比的样本分布",
        xlabel="background_ratio_db (dB)",
        ylabel="概率密度",
    )
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    for values, label, color in (
        (calibration_samples, "标定集", "tab:blue"),
        (validation_samples, "独立验证集", "tab:orange"),
    ):
        ordered = np.sort(values)
        survival = np.arange(len(values), 0, -1) / len(values)
        axes[0, 1].step(ordered, survival, where="post", label=label, color=color)
    axes[0, 1].axvline(calibration["threshold_db"], color="black", linestyle="--")
    axes[0, 1].axhline(target_false_birth_rate, color="tab:red", linestyle=":", label="目标率")
    axes[0, 1].set(
        yscale="log",
        title="门限以上比例（经验生存函数）",
        xlabel="background_ratio_db (dB)",
        ylabel="P(ratio ≥ x)",
    )
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25, which="both")

    rate = validation["rate"]
    low, high = validation["interval"]
    axes[1, 0].errorbar(
        [0], [rate], yerr=[[rate - low], [high - rate]], fmt="o", capsize=6, color="tab:blue"
    )
    axes[1, 0].axhline(target_false_birth_rate, color="tab:red", linestyle="--", label="目标率")
    axes[1, 0].set(
        xticks=[0],
        xticklabels=["独立验证"],
        ylim=(0, max(high * 1.25, target_false_birth_rate * 2.0)),
        title="独立验证率与 95% Wilson 区间",
        ylabel="超门限比例",
    )
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.98,
        "数据与解释\n"
        f"标定形状：({calibration_trials},)\n"
        f"验证形状：({validation_trials},)\n"
        f"训练单元：{training_cells}\n"
        f"门限：{calibration['threshold_db']:.3f} dB\n"
        f"验证事件：{validation['events']}/{validation['trials']}\n"
        f"验证率：{rate:.4f}\n"
        f"Wilson 区间：[{low:.4f}, {high:.4f}]\n"
        f"单侧 CP 上界：{validation['upper_bound']:.4f}\n"
        f"MHT 配置 birth_ratio_db：{calibrated_tracker.birth_ratio_db:.3f}\n\n"
        "看图时先确认：\n"
        "1. 两组背景分布是否同源；\n"
        "2. 虚线右侧的验证比例是否接近目标；\n"
        "3. 区间是否支持你要声称的虚警水平。\n\n"
        "该替代模型不是实测杂波；换背景、训练窗或处理链必须重新标定。",
        va="top",
        fontsize=9,
        transform=axes[1, 1].transAxes,
    )
    figure.suptitle("RadarForge：MHT 新生质量门的有限样本标定与独立验证", fontsize=14)
    figure.savefig(output / "birth-threshold-calibration.png", dpi=160)
    plt.close(figure)

    report = {
        "schema_version": 1,
        "seed": seed,
        "calibration_seed": calibration_seed,
        "validation_seed": validation_seed,
        "calibration_trials": calibration_trials,
        "validation_trials": validation_trials,
        "training_cells": training_cells,
        "target_false_birth_rate": target_false_birth_rate,
        "confidence": confidence,
        "model": "iid_exponential_power_surrogate",
        "calibration": calibration,
        "validation": validation,
        "mht_config": calibrated_tracker.parameters(),
        "interpretation": (
            "background_ratio_db 在固定无目标位置上按独立 CPI 采样；"
            "标定与验证使用不同具名随机流；该替代模型不代表真实杂波。"
        ),
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/birth-threshold-calibration")
    parser.add_argument("--calibration-trials", type=int, default=2048)
    parser.add_argument("--validation-trials", type=int, default=2048)
    parser.add_argument("--training-cells", type=int, default=16)
    parser.add_argument("--target-false-birth-rate", type=float, default=0.01)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261027)
    arguments = parser.parse_args()
    print(Path(arguments.output).resolve())
    run_experiment(
        arguments.output,
        calibration_trials=arguments.calibration_trials,
        validation_trials=arguments.validation_trials,
        training_cells=arguments.training_cells,
        target_false_birth_rate=arguments.target_false_birth_rate,
        confidence=arguments.confidence,
        seed=arguments.seed,
    )
