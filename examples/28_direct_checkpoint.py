"""直接采集检查点：运动相位、未消费脉冲、文件续写和恢复成本的诊断实验。"""

import argparse
import json
import time
import uuid
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    ContinuousReceiverStage,
    FMCWRadar,
    FrontendPipeline,
    FrontendRecordedSource,
    PointTarget,
    PulsedLFMRadar,
    RadarRun,
    ReceiverChain,
    Scene,
    SNRNoise,
    StreamingSimulationSource,
    UniformLinearArray,
    WaveformStage,
)
from radarforge.checkpoint import decode_state
from radarforge.frontend_stages import PropagationStage
from radarforge.plotting import _setup_font


class CountedPropagation(PropagationStage):
    """只记录传播调用的绝对区间，不改变输入、回波或随机过程。"""

    def __init__(self):
        self.calls = []

    def process(self, plan, state, context):
        """记录实际调用，区分直接恢复与偷偷重演前缀。"""
        self.calls.append((context["pulse_start"], context["pulse_count"]))
        return super().process(plan, state, context)


def source(mode, pulses, chunk, *, probe=None, records=None):
    """四通道移动点目标、完整 PRI、连续 FIR 和固定观测噪声。"""
    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 1e6, 4e-6, 32e-6, pulses, 4e6, 64, rx_array=array)
        if mode == "pd"
        else FMCWRadar(10e9, 1e6, 16e-6, 32e-6, pulses, 4e6, rx_array=array)
    )
    front = (
        FrontendPipeline()
        .with_step("waveform", WaveformStage(sample_full_period=True))
        .with_step(
            "receiver", ContinuousReceiverStage(ReceiverChain((0.25, 0.5, 0.25), decimation=2))
        )
    )
    if probe is not None:
        front = front.with_step("propagation", probe)
    return StreamingSimulationSource(
        radar,
        Scene([PointTarget(300, radial_velocity_mps=20, azimuth_deg=20)]),
        frontend=front,
        block_pulses=chunk,
        noise_seed=2026,
        noise=SNRNoise(snr_db=20, reference="fixed", reference_power=1, power_unit="normalized"),
        **(
            {
                "record_frontend": {"mixing": records / "mixing"},
                "record_boundary": records / "profiles",
            }
            if records
            else {}
        ),
    )


def pause(run, cpis):
    """在 CPI 边界停止并可靠关闭；记录保留明确未完成状态。"""
    values = []
    iterator = run.iter_results()
    try:
        for _ in range(cpis):
            values.append(next(iterator))
    finally:
        iterator.close()
    return values


def experiment(root, mode, axes):
    """完整参考与停止/恢复独立生成同噪声观测，再回放已经续写的文件。"""
    directory = root / mode
    directory.mkdir()
    expected = list(RadarRun(source(mode, 96, 96), cpi_pulses=32).iter_results())
    checkpoint = directory / "state.json"
    probe = CountedPropagation()
    first = RadarRun(
        source(mode, 96, 7, probe=probe, records=directory),
        cpi_pulses=32,
        checkpoint_path=checkpoint,
        output=directory / "first",
    )
    actual = pause(first, 2)
    saved = decode_state(json.loads(checkpoint.read_text())["acquisition"])
    location = saved["source"]["next_pulse"]
    probe.calls.clear()
    resumed = RadarRun(
        source(mode, 96, 3, probe=probe, records=directory),
        cpi_pulses=32,
        resume_from=checkpoint,
        checkpoint_path=directory / "continued.json",
        output=directory / "continued",
    )
    actual.extend(resumed.iter_results())
    generated = [p for start, length in probe.calls for p in range(start, start + length)]
    assert generated == list(range(location, 96))
    errors = [
        float(np.max(abs(a.rdm.data - b.rdm.data))) for a, b in zip(expected, actual, strict=True)
    ]
    assert errors == [0, 0, 0]
    replay_errors = []
    replay = RadarRun(FrontendRecordedSource(directory / "mixing", block_pulses=5), cpi_pulses=32)
    for a, b in zip(expected, replay.iter_results(), strict=True):
        replay_errors.append(float(np.max(abs(a.rdm.data - b.rdm.data))))
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
    iq = np.concatenate([r.input_block.data for r in expected], axis=1)
    restored_iq = np.concatenate([r.input_block.data for r in actual], axis=1)
    index = int(np.argmin(abs(expected[0].rdm.range_axis_m - 300)))
    time_ms = np.arange(96) * 0.032
    phase = np.unwrap(np.angle(iq[0, :, index]))
    phase_after = np.unwrap(np.angle(restored_iq[0, :, index]))
    axes[0].plot(time_ms, phase, color="0.5", label="完整参考")
    axes[0].plot(time_ms[64::2], phase_after[64::2], ".", color="tab:blue", label="停止后恢复")
    axes[0].axvspan(
        time_ms[64], time_ms[location], color="tab:orange", alpha=0.2, label="检查点缓存余量"
    )
    axes[0].set(
        title=f"{mode.upper()}：距离格 {index} 的观测相位",
        xlabel="绝对慢时间 / ms",
        ylabel="展开相位 / rad",
    )
    axes[0].legend(fontsize=8)
    axes[1].plot(np.arange(3), errors, "o-", label="恢复 vs 完整参考")
    axes[1].plot(np.arange(3), replay_errors, "x--", label="续写后回放 vs 参考")
    axes[1].set(
        title="逐 CPI 复数 RDM 差值",
        xlabel="CPI 编号",
        ylabel="最大 |ΔIQ| / 归一化幅度",
        ylim=(-1e-14, 1e-14),
    )
    axes[1].legend(fontsize=8)
    axes[2].barh(
        ["已处理", "缓存未消费", "恢复后新生成"],
        [64, location - 64, 96 - location],
        left=[0, 64, location],
        color=["0.6", "tab:orange", "tab:blue"],
    )
    axes[2].set(
        title="处理位置与采集位置分开保存", xlabel="绝对脉冲索引（从 0 开始）", xlim=(0, 96)
    )
    return {
        "mode": mode,
        "cpi_shape": list(expected[0].input_block.data.shape),
        "processed_pulses": 64,
        "acquired_pulses": location,
        "pending_pulses": location - 64,
        "generated_after_restore": generated,
        "rdm_error": errors,
        "replay_error": replay_errors,
        "restore_metrics": resumed.metrics,
        "phase_max_error_rad": float(np.max(abs(phase_after - phase))),
    }


def cost(root, mode, prefix):
    """实测不同前缀长度的首帧恢复；旧数据不重复保存，统计只含当前试验。"""
    checkpoint = root / f"cost-{mode}-{prefix}.json"
    probe = CountedPropagation()
    first = RadarRun(
        source(mode, prefix + 64, 7, probe=probe), cpi_pulses=32, checkpoint_path=checkpoint
    )
    iterator = first.iter_results()
    try:
        for _ in range(prefix // 32):
            next(iterator)
    finally:
        iterator.close()
    saved = decode_state(json.loads(checkpoint.read_text())["acquisition"])
    location = saved["source"]["next_pulse"]
    probe.calls.clear()
    run = RadarRun(source(mode, prefix + 64, 3, probe=probe), cpi_pulses=32, resume_from=checkpoint)
    started = time.perf_counter()
    pause(run, 1)
    elapsed = time.perf_counter() - started
    assert all(start >= location for start, _ in probe.calls)
    return {
        "mode": mode,
        "prefix_pulses": prefix,
        "acquired_pulses": location,
        "first_result_s": elapsed,
        "restore_direct_s": run.metrics["restore_direct_s"],
        "checkpoint_bytes": checkpoint.stat().st_size,
        "replayed_prefix_pulses": 0,
        "generated_intervals": probe.calls,
    }


def main():
    """输出两张科学图、参数和观测文件；重复运行使用新的实验目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/direct-checkpoint"))
    args = parser.parse_args()
    root = args.output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    _setup_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    reports = [experiment(root, mode, axes[row]) for row, mode in enumerate(("pd", "fmcw"))]
    fig.suptitle(
        "采集直接恢复：10 GHz / 1 MHz / 4 MHz ADC / PRI 32 μs / 20 m/s / 四通道\n"
        "固定输入参考 SNR 20 dB；恢复前 7 脉冲/块，恢复后 3 脉冲/块；CPI 32"
    )
    fig.savefig(root / "continuity.png", dpi=160)
    plt.close(fig)
    costs = [cost(root, mode, prefix) for mode in ("pd", "fmcw") for prefix in (128, 512, 2048)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for mode in ("pd", "fmcw"):
        values = [v for v in costs if v["mode"] == mode]
        x = [v["prefix_pulses"] for v in values]
        axes[0].plot(x, [v["first_result_s"] * 1000 for v in values], "o-", label=mode.upper())
        axes[1].plot(x, [v["checkpoint_bytes"] / 1024 for v in values], "o-", label=mode.upper())
    axes[0].set(
        title="恢复至第一个结果的实测时间",
        xlabel="已处理前缀 / 脉冲",
        ylabel="墙钟时间 / ms",
        xscale="log",
    )
    axes[1].set(
        title="检查点只含节点状态与当前余量",
        xlabel="已处理前缀 / 脉冲",
        ylabel="检查点大小 / KiB",
        xscale="log",
    )
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle(
        "本机单次观测；各点重演前缀为 0 脉冲；余量随 7 脉冲块边界变化\n"
        "此计时不含记录索引扫描，不能推断持续实时吞吐"
    )
    fig.savefig(root / "cost.png", dpi=160)
    plt.close(fig)
    (root / "report.json").write_text(
        json.dumps(
            {
                "experiment_version": 1,
                "numpy": version("numpy"),
                "radarforge": version("radarforge"),
                "runs": reports,
                "costs": costs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(root.resolve())


if __name__ == "__main__":
    main()
