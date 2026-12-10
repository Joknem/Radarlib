"""从完整 PD/FMCW 无目标仿真链标定 MHT 新生质量门。

每个样本都经过波形、传播、SNR 噪声、接收链和距离/Doppler 处理；只在
预先固定的零 Doppler、约 1200 m（紧凑配置）或 300 m（300 MHz 配置）CUT 读取
``power/background_power``，
因此不会把同一 CPI 的整幅图当作独立统计分母。PD 与 FMCW 分别生成报告，
报告可直接交给 ``tracking.birth_ratio_calibration``。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from radarforge import (
    CFARDetector,
    FMCWRadar,
    PulsedLFMRadar,
    RadarProcessor,
    Scene,
    SNRNoise,
    UniformLinearArray,
    calibrate_birth_ratio_threshold,
    finalize_birth_ratio_calibration,
    indexed_seed,
    validate_birth_ratio_threshold,
)
from radarforge.validation import ValidationCase, case_processors, false_alarm_cell, generate_trial


def _collect(mode: str, count: int, seed: int, stream: str, *, wideband: bool) -> np.ndarray:
    """从完整体制仿真收集固定 CUT 比值，返回形状 ``(count,)``。"""
    if not wideband:
        case = ValidationCase(
            case_id=f"{mode}-birth-calibration",
            family="false_alarm",
            mode=mode,
            pulses=32,
            snapshots=32,
            channels=1,
            receiver_taps=(1.0,),
        )
        processor = case_processors(case)["CA"].with_step(
            "detector", CFARDetector(pfa=None, threshold_scale=1.0)
        )
        values = []
        for index in range(count):
            block, _ = generate_trial(case, indexed_seed(seed, case.case_id, index, stream))
            result = processor.process(block)
            d, r = false_alarm_cell(result)
            background = result.cfar.background_power
            if background is None or not np.isfinite(background[d, r]) or background[d, r] <= 0:
                raise RuntimeError(f"{mode} 固定 CUT 的背景估计不可用")
            ratio = result.detection_power[d, r] / background[d, r]
            if not np.isfinite(ratio) or ratio <= 0:
                raise RuntimeError(f"{mode} 固定 CUT 的功率比不可用")
            values.append(float(10 * np.log10(ratio)))
        return np.asarray(values, dtype=float)

    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    if mode == "pd":
        radar = PulsedLFMRadar(
            10e9,
            300e6,
            0.5e-6,
            20e-6,
            64,
            600e6,
            4096,
            rx_array=array,
        )
    else:
        radar = FMCWRadar(10e9, 300e6, 8e-6, 20e-6, 64, 256e6, rx_array=array)
    processor = RadarProcessor.from_config(
        {
            "training_cells": (3, 6),
            "guard_cells": (2, 4),
            "max_detections": 256,
        }
    ).with_step("detector", CFARDetector(pfa=None, threshold_scale=1.0))
    values = []
    for index in range(count):
        result = processor.process(
            radar.acquire(
                Scene([]),
                noise=SNRNoise(
                    snr_db=0,
                    reference="fixed",
                    reference_power=1,
                    power_unit="normalized",
                ),
                noise_seed=indexed_seed(seed, f"{mode}-wideband-birth-calibration", index, stream),
            ).range_profiles
        )
        d = int(np.argmin(abs(result.rdm.doppler_axis_hz)))
        r = int(np.argmin(abs(result.rdm.range_axis_m - 300.0)))
        background = result.cfar.background_power
        if background is None or not np.isfinite(background[d, r]) or background[d, r] <= 0:
            raise RuntimeError(f"{mode} 300 MHz 固定 CUT 的背景估计不可用")
        ratio = result.detection_power[d, r] / background[d, r]
        if not np.isfinite(ratio) or ratio <= 0:
            raise RuntimeError(f"{mode} 300 MHz 固定 CUT 的功率比不可用")
        values.append(float(10 * np.log10(ratio)))
    return np.asarray(values, dtype=float)


def run_experiment(
    output="artifacts/pd-fmcw-birth-calibration",
    *,
    calibration_trials: int = 512,
    validation_trials: int = 512,
    target_false_birth_rate: float = 0.02,
    confidence: float = 0.95,
    seed: int = 20261027,
    wideband: bool = False,
):
    """运行两个体制的完整仿真标定并输出报告和诊断图。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    if (
        isinstance(calibration_trials, bool)
        or isinstance(validation_trials, bool)
        or not isinstance(calibration_trials, int)
        or not isinstance(validation_trials, int)
        or calibration_trials < 1
        or validation_trials < 1
    ):
        raise ValueError("标定和验证试验数必须为正整数")
    if not 0 < target_false_birth_rate < 1 or not 0 < confidence < 1:
        raise ValueError("目标虚警率和置信水平必须在 (0,1) 内")
    _setup_font()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    samples = {}
    for mode in ("pd", "fmcw"):
        calibration_samples = _collect(
            mode, calibration_trials, seed, "calibration", wideband=wideband
        )
        validation_samples = _collect(
            mode, validation_trials, seed, "validation", wideband=wideband
        )
        calibration = calibrate_birth_ratio_threshold(
            calibration_samples,
            target_false_birth_rate=target_false_birth_rate,
            confidence=confidence,
            source=f"full_{mode}_simulation_fixed_cut",
        )
        validation = validate_birth_ratio_threshold(
            validation_samples,
            calibration["threshold_db"],
            confidence=confidence,
            target_false_birth_rate=target_false_birth_rate,
        )
        reports[mode] = finalize_birth_ratio_calibration(calibration, validation)
        samples[mode] = {
            "calibration": calibration_samples,
            "validation": validation_samples,
        }

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for row, mode in enumerate(("pd", "fmcw")):
        calibration = reports[mode]
        validation = calibration["validation"]
        calibration_samples = samples[mode]["calibration"]
        validation_samples = samples[mode]["validation"]
        bins = np.linspace(
            min(calibration_samples.min(), validation_samples.min()),
            max(calibration_samples.max(), validation_samples.max()),
            48,
        )
        axes[row, 0].hist(calibration_samples, bins=bins, alpha=0.5, label="标定集")
        axes[row, 0].hist(validation_samples, bins=bins, alpha=0.5, label="独立验证集")
        axes[row, 0].axvline(
            calibration["threshold_db"], color="black", linestyle="--", label="birth_ratio_db"
        )
        axes[row, 0].set(
            title=f"{mode.upper()} 完整仿真固定 CUT 比值",
            xlabel="background_ratio_db (dB)",
            ylabel="样本数",
        )
        axes[row, 0].grid(alpha=0.25)
        axes[row, 0].legend(fontsize=8)

        rate = validation["rate"]
        low, high = validation["interval"]
        axes[row, 1].errorbar([0], [rate], yerr=[[rate - low], [high - rate]], fmt="o", capsize=6)
        axes[row, 1].axhline(
            target_false_birth_rate, color="tab:red", linestyle="--", label="目标率"
        )
        axes[row, 1].set(
            xticks=[0],
            xticklabels=["独立验证"],
            ylim=(0, max(high * 1.25, target_false_birth_rate * 2)),
            title=(
                f"{mode.upper()}：{validation['events']}/{validation['trials']}，"
                f"门限 {calibration['threshold_db']:.2f} dB"
            ),
            ylabel="超门限比例",
        )
        axes[row, 1].grid(alpha=0.25)
        axes[row, 1].legend(fontsize=8)
    figure.suptitle(
        "RadarForge：完整 PD/FMCW 仿真的 MHT 新生门限标定\n"
        "每个样本是一幅无目标 CPI 的固定 CUT；不是整幅 RDM 的单元计数",
        fontsize=14,
    )
    figure.savefig(output / "pd-fmcw-birth-calibration.png", dpi=160)
    plt.close(figure)

    report = {
        "schema_version": 1,
        "seed": seed,
        "calibration_trials": calibration_trials,
        "validation_trials": validation_trials,
        "target_false_birth_rate": target_false_birth_rate,
        "confidence": confidence,
        "modes": reports,
        "protocol": {
            "source": "full PD/FMCW simulation",
            "profile": "300 MHz wideband" if wideband else "compact statistical validation",
            "independent_unit": "one no-target acquisition/CPI",
            "cut": "zero Doppler, nearest 300 m" if wideband else "zero Doppler, nearest 1200 m",
            "ratio": "10*log10(detection_power/background_power)",
            "bandwidth_hz": 300e6 if wideband else 2e6,
            "array_shape": "(4,64,2347) PD / (4,64,1024) FMCW"
            if wideband
            else "(1,32,128) before RDM for the fixed validation case",
        },
        "interpretation": (
            "PD/FMCW 共享统计接口但分别标定；结果适用于当前波形、CFAR 训练区、"
            "接收链和噪声模型，不能外推到实测杂波。"
        ),
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for mode, value in reports.items():
        (output / f"{mode}-birth-calibration.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2)
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/pd-fmcw-birth-calibration")
    parser.add_argument("--calibration-trials", type=int, default=512)
    parser.add_argument("--validation-trials", type=int, default=512)
    parser.add_argument("--target-false-birth-rate", type=float, default=0.02)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--wideband", action="store_true", help="使用 300 MHz 代表性宽带配置")
    arguments = parser.parse_args()
    print(Path(arguments.output).resolve())
    run_experiment(
        arguments.output,
        calibration_trials=arguments.calibration_trials,
        validation_trials=arguments.validation_trials,
        target_false_birth_rate=arguments.target_false_birth_rate,
        confidence=arguments.confidence,
        seed=arguments.seed,
        wideband=arguments.wideband,
    )
