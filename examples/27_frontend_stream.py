"""前端流式记录诊断：同观测回放、脉压窗替换与连续 FIR 的跨块记忆。"""

import argparse
import copy
import json
import uuid
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

from radarforge import (
    ContinuousReceiverStage,
    FrontendPipeline,
    ReceiverChain,
    iter_frontend_records,
)
from radarforge.config import build_run
from radarforge.plotting import _setup_font


def configuration(mode, path):
    """四通道、匀速目标、全 PRI 接收；每块 7 脉冲与每 CPI 32 脉冲故意错开。"""
    return {
        "source": {
            "kind": "simulation",
            "streaming": True,
            "block_pulses": 7,
            "record_frontend": {"mixing": str(path.resolve())},
        },
        "radar": {
            "mode": mode,
            "fc_hz": 10e9,
            "bandwidth_hz": 1e6,
            "fs_adc_hz": 4e6,
            **(
                {"pulse_width_s": 4e-6, "pri_s": 32e-6, "n_pulses": 96, "n_fast_samples": 64}
                if mode == "pd"
                else {"chirp_duration_s": 16e-6, "chirp_period_s": 32e-6, "n_chirps": 96}
            ),
        },
        "array": {"n_elements": 4, "spacing_m": 299792458 / 10e9 / 2},
        "targets": [{"range_m": 300, "radial_velocity_mps": 20, "azimuth_deg": 20}],
        "frontend": {
            "waveform": {"kind": "waveform", "sample_full_period": True},
            "receiver": {"kind": "continuous_receiver", "taps": [0.25, 0.5, 0.25], "decimation": 2},
            "range": {
                "kind": "matched_filter" if mode == "pd" else "range_fft",
                "window": None,
                "normalization": "unit_response",
            },
        },
        "noise": {
            "model": "snr",
            "snr_db": 10,
            "reference": "fixed",
            "reference_power": 1,
            "power_unit": "normalized",
        },
        "simulation": {"noise_seed": 2026, "retain_components": False},
        "processor": {"max_detections": 8, "group_detections": True},
        "run": {"cpi_pulses": 32, "memory_budget_bytes": 64 * 1024**2},
    }


def execute(config, output):
    """逐 CPI 保存结果，示例只保留最后一帧用于画图。"""
    run = build_run(config, output=output)
    last = None
    for product in run.iter_results():
        last = product
    return run, last


def experiment(root, mode):
    """只生成一次随机观测；所有重处理和滤波基准读取这份记录。"""
    directory = root / mode
    directory.mkdir()
    cfg = configuration(mode, directory / "mixing")
    baseline, last = execute(cfg, directory / "baseline")
    replay_cfg = {
        "source": {
            "kind": "frontend_recorded",
            "path": cfg["source"]["record_frontend"]["mixing"],
            "block_pulses": 3,
        },
        "processor": cfg["processor"],
        "run": cfg["run"],
    }
    replay = build_run(replay_cfg, output=directory / "replay")
    errors = []
    for index, result in enumerate(replay.iter_results()):
        expected = np.load(Path(baseline.result_paths[index]) / "rdm.npy")
        errors.append(float(np.max(abs(result.rdm.data - expected))))
        np.testing.assert_array_equal(result.rdm.data, expected)
    hann_cfg = copy.deepcopy(replay_cfg)
    hann_cfg["frontend"] = {
        "range": {
            "kind": "matched_filter" if mode == "pd" else "range_fft",
            "window": "hann",
            "normalization": "unit_response",
        }
    }
    _, hann = execute(hann_cfg, directory / "hann")
    for name, config in (("simulation", cfg), ("replay", replay_cfg), ("hann", hann_cfg)):
        (directory / f"{name}.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))

    taps = (0.1, 0.2, 0.4, 0.2, 0.1)
    front = FrontendPipeline().with_step(
        "receiver", ContinuousReceiverStage(ReceiverChain(taps=taps, decimation=2))
    )
    records = iter_frontend_records(directory / "mixing")
    first, _ = next(records)
    inputs, outputs, wrong = [], [], []
    try:
        with front.resume_session(first) as session:
            capture = first
            while True:
                inputs.append(capture.block.data)
                continued = session.resume(capture=capture, retain_components=False)
                outputs.append(continued.frontend_checkpoints["receiver"].data)
                # 反例：每保存块都丢弃 FIR 状态，块首几个样本会失真。
                values = capture.block.data
                wrong.append(
                    lfilter(taps, [1], values.reshape(4, -1)).reshape(values.shape)[..., :64:2]
                )
                item = next(records, None)
                if item is None:
                    break
                capture, _ = item
    finally:
        records.close()
    raw = np.concatenate(inputs, axis=1)
    observed = np.concatenate(outputs, axis=1)
    oracle = lfilter(taps, [1], raw.reshape(4, -1)).reshape(raw.shape)[..., :64:2]
    np.testing.assert_allclose(observed, oracle, atol=1e-14, rtol=1e-14)
    reset_error = np.max(abs(np.concatenate(wrong, axis=1) - oracle), axis=(0, 2))
    filter_error = np.max(abs(observed - oracle), axis=(0, 2))
    report = {
        "mode": mode,
        "input_shape": list(raw.shape),
        "changed_receiver_shape": list(observed.shape),
        "cpi_shape": list(last.range_profiles.data.shape),
        "rdm_shape": list(last.rdm.data.shape),
        "rdm_max_errors": errors,
        "continuous_filter_max_error": float(np.max(abs(observed - oracle))),
        "reset_filter_max_error": float(np.max(reset_error)),
        "filter_error_by_pulse": filter_error.tolist(),
        "baseline_metrics": baseline.metrics,
        "replay_metrics": replay.metrics,
        "resource_plan": replay.resource_plan,
        "config": cfg,
    }
    return report, raw, reset_error, last, hann


def main():
    """生成可复现实验、完整运行目录、两张中文诊断图及参数报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/frontend-stream"))
    args = parser.parse_args()
    root = args.output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    _setup_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    profiles, profile_axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    reports = []
    for row, mode in enumerate(("pd", "fmcw")):
        report, raw, reset_error, last, hann = experiment(root, mode)
        reports.append(report)
        fast = int(np.argmax(np.mean(abs(raw[0]) ** 2, axis=0)))
        phase = np.unwrap(np.angle(raw[0, :, fast]))
        axes[row, 0].plot(np.arange(96) * 32e-3, phase)
        axes[row, 0].set(
            title=f"{mode.upper()} 含噪观测相位（快时间格 {fast}）",
            xlabel="绝对慢时间 / ms",
            ylabel="展开相位 / rad",
        )
        axes[row, 1].plot(np.arange(3), report["rdm_max_errors"], "o-")
        axes[row, 1].set(
            title="直连与回放：逐 CPI 最大复数差",
            xlabel="CPI 编号",
            ylabel="最大 |ΔIQ| / 归一化幅度",
            ylim=(-1e-14, 1e-14),
        )
        axes[row, 2].plot(reset_error, label="错误：每块重置 FIR", color="tab:red")
        axes[row, 2].plot(
            report["filter_error_by_pulse"],
            label="连续状态 vs 整段基准",
            color="tab:blue",
        )
        axes[row, 2].set(
            title="替换 5 抽头 FIR 的块边界误差",
            xlabel="绝对脉冲编号",
            ylabel="最大 |ΔIQ| / 归一化幅度",
        )
        axes[row, 2].legend(fontsize=9)
        axes[row, 2].set_ylim(-0.01, 0.42)
        if mode == "fmcw":
            axes[row, 2].text(
                0.04,
                0.55,
                "本例本振空闲区为零\n重置影响仅为舍入量级",
                transform=axes[row, 2].transAxes,
            )
        for data, label in ((last, "矩形窗"), (hann, "Hann 窗")):
            power = np.mean(abs(data.range_profiles.data[0]) ** 2, axis=0)
            valid = np.all(data.range_profiles.validity[0], axis=0)
            profile_axes[row].plot(
                data.rdm.range_axis_m[valid],
                10 * np.log10(np.maximum(power[valid], 1e-20)),
                label=label,
            )
        profile_axes[row].set(
            title=f"{mode.upper()} 同观测更换距离窗（末个 CPI）",
            xlabel="距离 / m",
            ylabel="通道 0 平均观测功率 / dB（归一化单位）",
        )
        profile_axes[row].legend()
    fig.suptitle(
        "流式记录 → 连续续算 | 10 GHz / 1 MHz / 4 MHz 采样 / 4 通道\n"
        f"保存 7 脉冲，回放交付 3 脉冲，CPI 32 脉冲；RadarForge {version('radarforge')}"
    )
    profiles.suptitle(
        "单位响应归一化；仅画有效区；纵轴为实际信号＋噪声功率\n"
        f"10 GHz / 1 MHz 带宽 / 4 MHz 采样 / 300 m、20 m/s 目标；RadarForge {version('radarforge')}"
    )
    fig.savefig(root / "continuity.png", dpi=160)
    profiles.savefig(root / "range-windows.png", dpi=160)
    plt.close("all")
    (root / "report.json").write_text(
        json.dumps(
            {"version": version("radarforge"), "cases": reports}, ensure_ascii=False, indent=2
        )
    )
    print(
        json.dumps(
            {
                "output": str(root.resolve()),
                "errors": [
                    {
                        "mode": r["mode"],
                        "replay": max(r["rdm_max_errors"]),
                        "filter": r["continuous_filter_max_error"],
                    }
                    for r in reports
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
