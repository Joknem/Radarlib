"""核对 PD/FMCW 工作台四次运行，并用同一观测快拍比较测角算法。

先在工作台执行一种体制的完整仿真、原样回放、MVDR 回放和 MUSIC 回放，再把四个
输出目录作为参数传入。程序只读取保存文件，不重新生成噪声或修改运行结果；PD 与
FMCW 都使用相同的比较代码，只从配置读取各自的慢时间周期。
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import UniformLinearArray, music_spectrum, mvdr_spectrum
from radarforge.doa import bartlett_spectrum
from radarforge.plotting import _setup_font
from radarforge.runtime import load_result_input


def compare_runs(paths):
    """逐 CPI 核对实际输入、坐标、复数 RDM、检测统计量和门限。"""
    products = sorted(paths[0].glob("cpi_*"))
    if not products:
        raise ValueError("仿真目录没有已保存的 CPI")
    checks = []
    for index, path in enumerate(paths[1:]):
        if [p.name for p in sorted(path.glob("cpi_*"))] != [p.name for p in products]:
            raise ValueError("四次运行的 CPI 索引不一致")
        for original in products:
            other = path / original.name
            arrays = sorted(original.glob("*.npy"))
            equal = all(
                np.array_equal(np.load(item), np.load(other / item.name)) for item in arrays
            )
            left = load_result_input(original)
            right = load_result_input(other)
            input_equal = all(
                np.array_equal(getattr(left, name), getattr(right, name))
                for name in ("data", "range_axis_m", "pulse_times_s", "validity")
            )
            error = float(np.max(abs(np.load(original / "rdm.npy") - np.load(other / "rdm.npy"))))
            record = {
                "run": str(path.resolve()),
                "cpi": original.name,
                "input_equal": input_equal,
                "upstream_arrays_equal": equal,
                "rdm_max_abs_difference": error,
            }
            # 原样回放还必须保持角度谱和点迹的完整 JSON 一致。
            if index == 0:
                record["result_json_equal"] = json.loads(
                    (original / "result.json").read_text()
                ) == json.loads((other / "result.json").read_text())
            if not all(v for k, v in record.items() if k.endswith("equal")):
                raise ValueError(f"上游结果不一致：{record}")
            checks.append(record)
    return checks


def main():
    """生成参数记录、同输入对比图及可复现配置，输出位于被忽略目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("simulation", "replay", "mvdr", "music"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pd-walkthrough"))
    args = parser.parse_args()
    paths = [args.simulation, args.replay, args.mvdr, args.music]
    checks = compare_runs(paths)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.simulation / "config_snapshot.json").read_text())
    path = args.simulation / "cpi_000000"
    block = load_result_input(path, processed=True)
    metadata = json.loads((path / "result.json").read_text())
    rdm = np.load(path / "rdm.npy")
    power = np.load(path / "detection_power.npy")
    threshold = np.load(path / "threshold_power.npy")
    velocity = np.load(path / "velocity_axis_mps.npy")
    channel = config["processor"].get("detector_channel", 0)
    valid = np.all(block.validity[channel], axis=0)
    ranges = block.range_axis_m
    array = UniformLinearArray(**config["array"])
    fc = config["radar"]["fc_hz"]
    scan = np.asarray(config["processor"].get("scan_angles_deg", np.linspace(-75, 75, 301)))
    # 选点时强制保持距离分离；否则脉压旁瓣可能让两个最高点都来自同一目标，
    # 图上就无法同时解释两个目标的通道相位与测角结果。
    points = []
    for candidate in sorted(metadata["detections"], key=lambda p: p["power"], reverse=True):
        if all(abs(candidate["range_bin"] - point["range_bin"]) >= 4 for point in points):
            points.append(candidate)
        if len(points) == 2:
            break
    if len(points) != 2:
        raise ValueError("本例需要两个可检测的、距离分离的目标")
    _setup_font()
    fig, axes = plt.subplots(3, 2, figsize=(14, 13), constrained_layout=True)
    order = np.argsort(velocity)
    image = axes[0, 0].pcolormesh(
        ranges[valid],
        velocity[order],
        10 * np.log10(np.maximum(power[order][:, valid], 1e-20)),
        shading="nearest",
        cmap="viridis",
    )
    fig.colorbar(image, ax=axes[0, 0], label="观测功率 / dB（归一化功率单位）")
    for point in metadata["detections"]:
        axes[0, 0].plot(point["range_m"], point["velocity_mps"], "ro", mfc="none")
    axes[0, 0].set(
        title="CPI 0：通道 0 的 RDM；红圈为过门限点迹", xlabel="距离 / m", ylabel="远离速度 / (m/s)"
    )
    profile = np.mean(abs(block.data[channel]) ** 2, axis=0)
    axes[0, 1].plot(ranges[valid], 10 * np.log10(profile[valid]))
    axes[0, 1].set(
        title="距离剖面：沿 32 脉冲平均 |IQ|²", xlabel="距离 / m", ylabel="观测功率 / dB"
    )
    report = {"checks": checks, "cpi_shape": list(block.data.shape), "angle_comparison": []}
    for point, axis in zip(points, axes[2], strict=True):
        d, r = point["doppler_bin"], point["range_bin"]
        phase = np.unwrap(np.angle(rdm[:, d, r]))
        phase -= phase[0]
        axes[1, 0].plot(np.arange(len(phase)), phase, "o-", label=f"{point['range_m']:.2f} m")
        snapshots = block.data[:, :, r]
        # 仅改变测角算法：三者都用相同 (通道, 脉冲) 数据，比较各自归一化谱形。
        spectra = [
            bartlett_spectrum(snapshots, array, fc, scan, phase_convention=block.phase_convention),
            mvdr_spectrum(snapshots, array, fc, scan, phase_convention=block.phase_convention),
            music_spectrum(
                snapshots, array, fc, scan, n_sources=1, phase_convention=block.phase_convention
            ),
        ]
        measured = {
            "range_bin": r,
            "range_m": point["range_m"],
            "snapshot_shape": list(snapshots.shape),
            "algorithms": {},
        }
        for spectrum in spectra:
            relative = 10 * np.log10(np.maximum(spectrum.power / spectrum.power.max(), 1e-10))
            axis.plot(scan, relative, label=spectrum.method)
            measured["algorithms"][spectrum.method] = float(scan[np.argmax(spectrum.power)])
        axis.set(
            title=f"{point['range_m']:.2f} m：相同 {snapshots.shape} 快拍",
            xlabel="方位角 / °",
            ylabel="各谱相对自身峰值 / dB",
            ylim=(-45, 2),
        )
        axis.legend()
        report["angle_comparison"].append(measured)
    axes[1, 0].set(
        title="RDM 空间快拍：方位改变相位斜率",
        xlabel="接收通道",
        ylabel="相对通道 0 展开相位 / rad",
    )
    axes[1, 0].legend()
    d = points[1]["doppler_bin"]
    axes[1, 1].plot(
        ranges[valid], 10 * np.log10(np.maximum(power[d, valid], 1e-20)), label="观测功率"
    )
    finite = valid & np.isfinite(threshold[d])
    axes[1, 1].plot(ranges[finite], 10 * np.log10(threshold[d, finite]), label="CA-CFAR 门限")
    axes[1, 1].set(
        title="第二目标的 Doppler 切片：弱旁瓣也可能过门限", xlabel="距离 / m", ylabel="功率 / dB"
    )
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    radar = config["radar"]
    mode = str(radar["mode"]).upper()
    slow_count = radar.get("n_pulses", radar.get("n_chirps"))
    slow_period_s = radar.get("pri_s", radar.get("chirp_period_s"))
    if slow_count is None or slow_period_s is None:
        raise ValueError("配置必须提供 n_pulses/n_chirps 及 pri_s/chirp_period_s")
    fig.suptitle(
        f"{mode} 工作台实跑：{fc / 1e9:g} GHz / B={radar['bandwidth_hz'] / 1e6:g} MHz / "
        f"fs={radar['fs_adc_hz'] / 1e6:g} MHz / 慢时间周期={slow_period_s * 1e6:g} μs / "
        f"{array.n_elements} 通道\n{slow_count} 个慢时间样本；每 CPI {block.data.shape[1]} 个；"
        f"参考 SNR={config['noise']['snr_db']:g} dB，"
        f"seed={config['simulation']['noise_seed']}；RadarForge {version('radarforge')}",
        fontsize=14,
    )
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for name, path in zip(("simulation", "replay", "mvdr", "music"), paths, strict=True):
        saved = json.loads((path / "config_snapshot.json").read_text())
        # 仿真再次执行时由新运行决定保存目录，避免复用已完成的 capture 路径。
        saved["source"].pop("record_boundary", None)
        (output / f"{name}.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["angle_comparison"], ensure_ascii=False, indent=2))
    print(f"对比检查 {len(checks)} 个 CPI，输出：{output.resolve()}")


if __name__ == "__main__":
    main()
