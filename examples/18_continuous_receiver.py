"""连续三维接收：完整 PRI、分块不变性、状态续算与固定 FMCW 距离网格。"""

import argparse
import copy
import json
import time
import uuid
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

from radarforge import FrontendPipeline, load_frontend_record, save_frontend_record
from radarforge.config import build_frontend, build_run
from radarforge.plotting import _setup_font


def configuration(mode, pulses):
    """明确给定运动平台与旋转刚体；四通道空间相关噪声使用绝对脉冲索引。"""
    radar = {
        "mode": mode,
        "fc_hz": 10e9,
        "bandwidth_hz": 1e6,
        "fs_adc_hz": 4e6,
        **(
            {"pulse_width_s": 4e-6, "pri_s": 32e-6, "n_pulses": pulses, "n_fast_samples": 64}
            if mode == "pd"
            else {"chirp_duration_s": 16e-6, "chirp_period_s": 32e-6, "n_chirps": pulses}
        ),
    }
    return {
        "source": {"kind": "simulation", "streaming": True, "block_pulses": 32},
        "radar": radar,
        "array": {"n_elements": 4, "spacing_m": 299792458 / 10e9 / 2},
        "geometry": {
            "model": "retarded",
            "platform": {"trajectory": {"position_m": [0, 0, 0], "velocity_mps": [3, 0, 0]}},
            "noise_correlation": [[0.2 ** abs(i - j) for j in range(4)] for i in range(4)],
        },
        "targets": [
            {
                "trajectory": {"position_m": [300, 20, 5], "velocity_mps": [10, 2, 0]},
                "body": {"angular_velocity_rad_s": [0, 0, 50]},
                "local_m": [x, 0, 0],
                "complex_scattering": {"real": 1 if x > 0 else 0, "imag": 0 if x > 0 else 0.7},
            }
            for x in (2, -2)
        ],
        "frontend": {
            "waveform": {"kind": "waveform", "sample_full_period": True},
            "receiver": {"kind": "continuous_receiver", "taps": [0.25, 0.5, 0.25], "decimation": 2},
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
        "run": {"cpi_pulses": 32},
    }


def verify_mode(config, root):
    """边处理边写出基准，后续分支每次只加载一个 CPI 比较。"""
    root.mkdir()
    baseline = copy.deepcopy(config)
    baseline["source"]["record_boundary"] = str((root / "observations").resolve())
    (root / "config.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2))
    started = time.perf_counter()
    run = build_run(baseline, output=root / "baseline")
    reference_summary = run.run()
    reports = [
        {"chunk_pulses": 32, "elapsed_s": time.perf_counter() - started, "max_complex_error": 0.0}
    ]
    paths = [Path(p) for p in reference_summary.result_paths]

    def compare(candidate, offset=0):
        maximum, count = 0.0, 0
        for index, result in enumerate(candidate.iter_results(), start=offset):
            expected = np.load(paths[index] / "rdm.npy", mmap_mode="r")
            maximum = max(maximum, float(np.max(abs(result.rdm.data - expected))))
            np.testing.assert_array_equal(result.rdm.data, expected)
            np.testing.assert_array_equal(
                result.rdm.range_axis_m, np.load(paths[index] / "range_axis_m.npy")
            )
            np.testing.assert_array_equal(
                result.rdm.doppler_axis_hz, np.load(paths[index] / "doppler_axis_hz.npy")
            )
            count += 1
        assert count == len(paths) - offset
        return maximum

    for size in (1, 7):
        branch = copy.deepcopy(config)
        branch["source"]["block_pulses"] = size
        started = time.perf_counter()
        error = compare(build_run(branch))
        reports.append(
            {
                "chunk_pulses": size,
                "elapsed_s": time.perf_counter() - started,
                "max_complex_error": error,
            }
        )
    checkpoint = root / "checkpoint.json"
    interrupted = copy.deepcopy(config)
    interrupted["source"]["block_pulses"] = 7
    interrupted["run"]["checkpoint_path"] = str(checkpoint.resolve())
    iterator = build_run(interrupted).iter_results()
    next(iterator)
    iterator.close()
    resumed = copy.deepcopy(config)
    resumed["source"]["block_pulses"] = 1
    resumed["run"]["resume_from"] = str(checkpoint.resolve())
    resumed_error = compare(build_run(resumed), offset=1)
    replay = copy.deepcopy(config)
    replay["source"] = {"kind": "recorded", "path": str((root / "observations").resolve())}
    replay_error = compare(build_run(replay))

    # 当前块开始前的 FIR 状态与观测一同保存；纯分量状态仅进入评估附件。
    source = build_run(config).source
    front = build_frontend(config["frontend"])
    options = {
        k: v for k, v in source.options.items() if k not in {"frontend", "retain_components"}
    }
    options["noise_stream"] = "receiver"
    with front.session(source.radar, source.scene, **options) as session:
        first = session.acquire(pulse_count=5, retain_frontend=True)
        middle = session.acquire(pulse_start=5, pulse_count=5, retain_frontend=True)
    path = save_frontend_record(
        root / "mixing", middle.frontend_captures["mixing"], include_evaluation=True
    )
    continued = FrontendPipeline().resume(load_frontend_record(path))
    np.testing.assert_array_equal(continued.range_profiles.data, middle.range_profiles.data)
    first_rdm = np.load(paths[0] / "rdm.npy")
    return (
        first,
        first_rdm,
        {
            "mode": config["radar"]["mode"],
            "cpi_count": len(paths),
            "chunks": reports,
            "run_resume_max_complex_error": resumed_error,
            "replay_max_complex_error": replay_error,
            "frontend_resume_max_complex_error": 0.0,
            "full_pri_shape_first_block": list(first.rx_baseband.shape),
            "receiver_shape_first_block": list(first.frontend_checkpoints["receiver"].data.shape),
            "range_shape_first_block": list(first.range_profiles.data.shape),
            "cpi_rdm_shape": list(first_rdm.shape),
            "range_calibration": dict(first.range_profiles.calibration),
        },
    )


def draw(root, outputs):
    """图形使用实际观测、统一参考和明确单位；零差值不画成对数负无穷。"""
    _setup_font()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for row, (first, _, report) in enumerate(outputs):
        raw = first.frontend_checkpoints["mixing"]
        n = raw.data.shape[-1]
        fs = raw.fs_hz
        physical = lfilter([0.25, 0.5, 0.25], [1], raw.data[0].reshape(-1)).reshape(-1, n)
        reset = lfilter([0.25, 0.5, 0.25], [1], raw.data[0, :, :64])
        t = np.arange(64) / fs * 1e6
        ax = axes[row, 0]
        ax.plot(t[:12], physical[1, :12].real, "o-", label="连续滤波：含前一 PRI 尾部")
        ax.plot(t[:12], reset[1, :12].real, "x--", label="逐窗口零状态")
        ax.set(
            xlabel="第二个接收窗内时间 / μs",
            ylabel="IQ 实部 / 归一化幅度",
            title=f"{report['mode'].upper()}：窗边界的实际观测",
        )
        ax.legend(fontsize=9)
        ax = axes[row, 1]
        receiver = first.frontend_checkpoints["receiver"]
        full_t = np.arange(2 * n) / fs * 1e6
        ax.plot(full_t, raw.data[0, :2].real.reshape(-1), lw=0.8, label="滤波输入（含空闲区）")
        for pulse in range(2):
            times = (receiver.pulse_times_s[pulse] + receiver.fast_times_s) * 1e6
            ax.plot(
                times,
                receiver.data[0, pulse].real,
                ".",
                color="#e68a13",
                label="滤波后保留样本" if pulse == 0 else None,
            )
            ax.axvspan(pulse * 32 + 16, (pulse + 1) * 32, color="gray", alpha=0.15)
        ax.set(
            xlabel="绝对时间 / μs",
            ylabel="IQ 实部 / 归一化幅度",
            title="灰区也推进状态："
            + ("PD 空闲区保留噪声" if report["mode"] == "pd" else "FMCW 本振关闭"),
        )
        ax.legend(fontsize=9)
    fig.suptitle(
        f"RadarForge {version('radarforge')} · 10 GHz / 1 MHz · fs=4 MHz · PRI=32 μs · seed=2026"
    )
    fig.savefig(root / "receiver-boundaries.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for row, (_first, rdm, report) in enumerate(outputs):
        phase = np.where(abs(rdm[0]) > 0, np.angle(rdm[0]), np.nan)
        palette = plt.get_cmap("twilight").copy()
        palette.set_bad("lightgray")
        mesh = axes[row, 0].imshow(
            phase,
            origin="lower",
            aspect="auto",
            cmap=palette,
            vmin=-np.pi,
            vmax=np.pi,
        )
        axes[row, 0].set(
            title=f"{report['mode'].upper()}：复数 RDM 相位 / rad（−π～π）",
            xlabel="距离单元",
            ylabel="Doppler 单元",
        )
        fig.colorbar(mesh, ax=axes[row, 0], label="相位 / rad；灰色为零值无相位信息")
        power = abs(rdm[0]) ** 2
        mesh = axes[row, 1].imshow(
            10 * np.log10(np.maximum(power / power.max(), 1e-8)),
            origin="lower",
            aspect="auto",
            vmin=-50,
            vmax=0,
        )
        axes[row, 1].set(title="同一 RDM 的观测功率", xlabel="距离单元", ylabel="Doppler 单元")
        fig.colorbar(mesh, ax=axes[row, 1], label="相对本图峰值 / dB")
        errors = [c["max_complex_error"] for c in report["chunks"]]
        errors += [
            report["run_resume_max_complex_error"],
            report["replay_max_complex_error"],
            report["frontend_resume_max_complex_error"],
        ]
        axes[row, 2].plot(np.arange(6), errors, "o", color="#178879")
        axes[row, 2].set(
            xticks=np.arange(6),
            xticklabels=["32", "1", "7", "恢复", "回放", "续算"],
            ylim=(-1e-12, 1e-12),
            ylabel="最大复数绝对误差",
            xlabel="传输块脉冲数 / 路径",
            title="分块、状态恢复与文件回放差值为零",
        )
    fig.suptitle(
        f"RadarForge {version('radarforge')} · 运动平台＋旋转双散射点 · 每 CPI 32 脉冲"
        " · 所有分支共用噪声索引"
    )
    fig.savefig(root / "chunk-equivalence.png", dpi=150)
    plt.close(fig)


def main():
    """生成独立实验目录、配置、标准观测、两张科学图及完整性报告。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pulses", type=int, default=128)
    args = parser.parse_args()
    if args.pulses < 64 or args.pulses % 32:
        parser.error("pulses 必须至少 64 且为 32 的整数倍")
    root = Path("artifacts/continuous-receiver") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    outputs = [
        verify_mode(configuration(mode, args.pulses), root / mode) for mode in ("pd", "fmcw")
    ]
    draw(root, outputs)
    report = {
        "complete": True,
        "version": version("radarforge"),
        "pulses": args.pulses,
        "modes": [o[2] for o in outputs],
        "scope": "连续三维采样、分块、保存与恢复；耗时含处理，不代表全链内存上限",
    }
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"output": str(root.resolve()), "complete": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
