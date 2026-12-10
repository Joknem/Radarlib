"""PD/FMCW 任意 CPI 定位：状态连续性、错误冷启动对照和实际恢复成本。"""

import argparse
import hashlib
import json
import platform
import uuid
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from radarforge import (
    MTI,
    AngleDopplerAssociator,
    FMCWRadar,
    HistorySnapshotSelector,
    MemorySource,
    PlanarTracker,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    RecordedSource,
    Scene,
    SNRNoise,
    SpatialAngleEstimator,
    StreamingSimulationSource,
    UniformLinearArray,
)

CPI = 32
START, STOP = 5, 7


def spatial_history(result):
    """读取实际测角快拍中使用的历史帧数，不从配置推测生效状态。"""
    values = []
    for spectrum in result.angle_spectra:
        if spectrum is not None:
            snapshots = spectrum.spatial_metadata.get("snapshots", {})
            history = snapshots.get("selection", {}).get("history", {})
            values.append(history.get("used_cpis", 0))
    return max(values, default=0)


def experiment(path, mode):
    """只生成一份含噪观测，四条处理路径均使用其原始复数样本。"""
    path.mkdir(parents=True)
    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 4e6, 4e-6, 32e-6, 256, 8e6, 128, rx_array=array)
        if mode == "pd"
        else FMCWRadar(10e9, 4e6, 16e-6, 32e-6, 256, 8e6, rx_array=array)
    )
    source = StreamingSimulationSource(
        radar,
        Scene([PointTarget(300, radial_velocity_mps=20, azimuth_deg=20)]),
        block_pulses=7,
        noise_seed=2026,
        noise=SNRNoise(snr_db=20, reference="fixed", reference_power=1, power_unit="normalized"),
        record_boundary=path / "record",
    )
    # 前端完整走到文件结束，提交标准记录；此后各分支不再生成噪声。
    source.open()
    from radarforge import EndOfStream

    try:
        first = source.read()
        while not isinstance(source.read(), EndOfStream):
            pass
    finally:
        source.close()
    proc = (
        RadarProcessor.from_config({"max_detections": 4, "group_detections": True})
        .with_step("clutter", MTI(1))
        .with_step(
            "snapshots",
            HistorySnapshotSelector(
                mode="rdm_cell",
                range_indices=tuple(range(first.data.shape[-1])),
                history_cpis=3,
                max_age_s=0.1,
            ),
        )
        .with_step("angle", SpatialAngleEstimator("bartlett"))
        .with_step("association", AngleDopplerAssociator())
    )
    tracker = PlanarTracker(confirmation_hits=2)
    full = RadarRun(RecordedSource(path / "record"), proc, cpi_pulses=CPI, tracker=tracker)
    baseline = list(full.iter_results())
    runs, outputs = {}, {"full": baseline[START:STOP]}
    for name, block in (("warm", 3), ("cached", 11)):
        run = RadarRun(
            RecordedSource(path / "record", block_pulses=block),
            proc,
            cpi_pulses=CPI,
            tracker=tracker,
            start_cpi=START,
            stop_cpi=STOP,
            checkpoint_directory=path / "cache",
            checkpoint_interval_cpis=2,
            output=path / name,
        )
        outputs[name] = list(run.iter_results())
        runs[name] = {**run.metrics, "elapsed_s": run.elapsed_s}
        for expected, actual in zip(outputs["full"], outputs[name], strict=True):
            np.testing.assert_array_equal(expected.rdm.data, actual.rdm.data)
            np.testing.assert_array_equal(expected.rdm.doppler_axis_hz, actual.rdm.doppler_axis_hz)
            np.testing.assert_array_equal(
                expected.cfar.threshold_power, actual.cfar.threshold_power
            )
            assert expected.detections == actual.detections and expected.tracks == actual.tracks
            assert spatial_history(expected) == spatial_history(actual)
        runs[name]["max_rdm_error"] = max(
            float(np.max(np.abs(a.rdm.data - b.rdm.data)))
            for a, b in zip(outputs["full"], outputs[name], strict=True)
        )
    # 故意错误的对照：取出原始观测子区间，用全新状态处理，不能作为定位实现。
    cold = RadarRun(
        MemorySource([r.input_block for r in baseline[START:STOP]]),
        proc,
        cpi_pulses=CPI,
        tracker=tracker,
    )
    outputs["cold"] = list(cold.iter_results())
    assert any(
        t.status == "confirmed" and abs(np.linalg.norm(t.position_m) - 300) < 50
        for t in outputs["full"][0].tracks
    )
    assert not outputs["cold"][0].tracks
    runs["cold"] = {**cold.metrics, "elapsed_s": cold.elapsed_s}
    report = {
        "mode": mode,
        "radar": asdict(radar),
        "processor": proc.describe(),
        "tracking": tracker.parameters(),
        "shape": list(first.data.shape),
        "recorded_pulses": 256,
        "cpi_pulses": CPI,
        "requested": [START, STOP],
        "noise": {"seed": 2026, "snr_db": 20, "reference": "fixed", "power": 1},
        "target": {"range_m": 300, "radial_velocity_mps": 20, "azimuth_deg": 20},
        "runs": runs,
        "first_result": {
            name: {
                "input_shape": list(values[0].input_block.data.shape),
                "processed_shape": list(values[0].range_profiles.data.shape),
                "rdm_shape": list(values[0].rdm.data.shape),
                "history_cpis": spatial_history(values[0]),
                "track_count": len(values[0].tracks),
                "confirmed_tracks": sum(t.status == "confirmed" for t in values[0].tracks),
            }
            for name, values in outputs.items()
        },
    }
    return report, outputs


def draw(path, reports, products, identity):
    """科学图保留各路径的真实坐标；坐标不同的冷启动结果不直接逐元素相减。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    names = {"full": "顺序基准", "warm": "从头重演", "cached": "缓存定位", "cold": "错误冷启动"}
    colors = {"full": "#333333", "warm": "#1b9e77", "cached": "#7570b3", "cold": "#d95f02"}
    for row, (mode, report) in enumerate(reports.items()):
        values = products[mode]
        r = int(np.argmin(abs(values["full"][0].rdm.range_axis_m - 300)))
        for name, results in values.items():
            result = results[0]
            block = result.range_profiles
            p = (block.pulse_times_s / 32e-6).round().astype(int)
            shown = p < START * CPI + 6
            axes[row, 0].plot(
                p[shown],
                block.data[0, shown, r].real,
                marker="o" if name == "cold" else ".",
                linestyle="--" if name == "cold" else "-",
                label=names[name],
                color=colors[name],
                alpha=0.8,
            )
            power = abs(result.rdm.data[0, :, r]) ** 2
            axes[row, 1].plot(
                result.rdm.doppler_axis_hz / 1000,
                10 * np.log10(np.maximum(power, 1e-30)),
                color=colors[name],
                label=f"{names[name]}：{block.data.shape[1]} 脉冲",
                linestyle="--" if name == "cold" else "-",
            )
        axes[row, 0].set(
            title=f"{mode.upper()} · CPI {START} 的 MTI 输出",
            xlabel="绝对脉冲索引",
            ylabel="I / normalized",
        )
        axes[row, 1].set(
            title="同距离格的 Doppler 谱", xlabel="Doppler / kHz", ylabel="该级功率 / dB"
        )
        first = report["first_result"]
        x = np.arange(4)
        axes[row, 2].bar(
            x - 0.18, [first[n]["history_cpis"] for n in names], 0.36, label="测角历史 CPI"
        )
        axes[row, 2].bar(
            x + 0.18, [first[n]["confirmed_tracks"] for n in names], 0.36, label="确认航迹"
        )
        axes[row, 2].set(
            xticks=x, xticklabels=list(names.values()), ylabel="数量", title="历史及航迹状态"
        )
        for ax in axes[row]:
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle(
        f"定位不能重新初始化处理状态 · RadarForge {identity}\n"
        "fc=10 GHz，B=4 MHz，fs=8 MHz，PRI=32 μs，4 阵元，32 脉冲/CPI，"
        "SNR 参考=20 dB（输入固定功率 1）",
        fontsize=12,
    )
    fig.savefig(path / "state-continuity.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for row, (mode, report) in enumerate(reports.items()):
        for y, name in enumerate(("warm", "cached")):
            m = report["runs"][name]
            left = 0
            for key, color, label in (
                ("restored_cpis", "#7570b3", "恢复"),
                ("warmup_cpis", "#e6ab02", "重演"),
                ("emitted_cpis", "#1b9e77", "输出"),
            ):
                count = m[key]
                axes[row, 0].barh(y, count, left=left, color=color, label=label if y == 0 else None)
                if count:
                    axes[row, 0].text(left + count / 2, y, str(count), ha="center", va="center")
                left += count
        axes[row, 0].set(
            yticks=[0, 1],
            yticklabels=["从头重演", "缓存定位"],
            xlabel="原记录 CPI 边界",
            title=f"{mode.upper()} · 请求 [5,7)，复数 RDM 差值均为 0",
        )
        axes[row, 0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
        for i, name in enumerate(("warm", "cached")):
            m = report["runs"][name]
            groups = [
                ("恢复及前缀校验", m["restore_direct_s"] + m["restore_prefix_s"]),
                ("处理", m["processing_s"]),
                ("产品/状态保存", m["save_s"] + m["checkpoint_s"]),
            ]
            used = sum(v for _, v in groups)
            groups.append(("其他", max(0, m["elapsed_s"] - used)))
            bottom = 0
            for j, (label, value) in enumerate(groups):
                axes[row, 1].bar(
                    i,
                    value * 1000,
                    bottom=bottom,
                    color=plt.get_cmap("Set2")(j),
                    label=label if i == 0 else None,
                )
                bottom += value * 1000
        axes[row, 1].set(
            xticks=[0, 1],
            xticklabels=["从头重演", "缓存定位"],
            ylabel="墙钟时间 / ms",
            title="同一输出范围的实际成本",
        )
        axes[row, 1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.suptitle(
        f"CPI 状态恢复与成本 · RadarForge {identity}\n"
        "缓存间隔 2 CPI；仍读取并校验已消费文件字节，单次本机计时不代表恒定成本或实时吞吐",
        fontsize=12,
    )
    fig.savefig(path / "seek-cost.png", dpi=160)
    plt.close(fig)


def main():
    """长期实验写入独立输出目录，保留源版本、参数、数值和图形。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/replay-seek"))
    args = parser.parse_args()
    path = args.output_root / uuid.uuid4().hex[:12]
    reports, products = {}, {}
    for mode in ("pd", "fmcw"):
        reports[mode], products[mode] = experiment(path / mode, mode)
    identity = version("radarforge")
    report = {
        "version": identity,
        "platform": platform.platform(),
        "scenarios": reports,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (path / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    )
    draw(path, reports, products, identity)
    print(path.resolve())


if __name__ == "__main__":
    main()
