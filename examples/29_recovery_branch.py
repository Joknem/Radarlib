"""崩溃记录恢复实验：保留原文件，在新分支恢复连续相位、噪声和 RDM。"""

import argparse
import copy
import hashlib
import json
import platform
import uuid
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import FrontendRecordedSource, RadarRun, recover_checkpoint
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.plotting import _setup_font


def hashes(directory):
    """按实际字节记录文件指纹，连同无效后缀一起核对。"""
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


def configuration(mode, directory):
    """运动点目标和连续接收，显式保存四处边界以制造不同提交位置。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["array"]["n_elements"] = 4
    if mode == "pd":
        cfg["radar"]["n_pulses"] = 96
    else:
        cfg["radar"] = {
            "mode": "fmcw",
            "fc_hz": 10e9,
            "bandwidth_hz": 1e6,
            "chirp_duration_s": 30e-6,
            "chirp_period_s": 50e-6,
            "n_chirps": 96,
            "fs_adc_hz": 2e6,
        }
    cfg["targets"] = [{"range_m": 300, "radial_velocity_mps": 20, "azimuth_deg": 20}]
    cfg["noise"]["snr_db"] = 15
    cfg["frontend"] = {
        "waveform": {"kind": "waveform", "sample_full_period": True},
        "receiver": {"kind": "continuous_receiver", "taps": [0.25, 0.5, 0.25], "decimation": 2},
    }
    cfg["source"] = {
        "kind": "simulation",
        "streaming": True,
        "block_pulses": 7,
        "record_boundary": str(directory / "range"),
        "record_frontend": {
            name: str(directory / name) for name in ("noise", "mixing", "receiver")
        },
    }
    cfg["run"]["checkpoint_path"] = str(directory / "state.json")
    return cfg


def experiment(root, mode, axes):
    """检查点后多写一块，再留下断裂索引/半写 NPY；原始副本保留用于复查。"""
    directory = root / mode
    original = directory / "original"
    original.mkdir(parents=True)
    cfg = configuration(mode, original)
    (original / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    reference_cfg = copy.deepcopy(cfg)
    reference_cfg["source"] = {"kind": "simulation", "streaming": True, "block_pulses": 5}
    reference_cfg["run"].pop("checkpoint_path")
    expected = list(build_run(reference_cfg).iter_results())
    first = build_run(cfg, output=directory / "before")
    iterator = first.iter_results()
    try:
        actual = [next(iterator), next(iterator)]
        first.source.read()  # 采集已写出索引 70～76，后端尚未提交下一 CPI。
    finally:
        iterator.close()
    for name in ("range", "noise", "mixing", "receiver"):
        index = original / name / ("blocks.jsonl" if name == "range" else "chunks.jsonl")
        with index.open("ab") as stream:
            stream.write(b'{"unfinished":')
    incomplete = original / "receiver/chunk_00000011"
    incomplete.mkdir()
    (incomplete / "INCOMPLETE").write_text("演示：接收块只写入部分字节")
    (incomplete / "array_00000000.npy").write_bytes(b"\x93NUMPY\x00partial")
    protected = hashes(original)
    report = recover_checkpoint(original / "state.json", directory / "recovered", configuration=cfg)
    resume_cfg = json.loads(Path(report["configuration"]).read_text())
    resume_cfg["source"]["block_pulses"] = 3
    (directory / "resume.json").write_text(json.dumps(resume_cfg, ensure_ascii=False, indent=2))
    continued = build_run(resume_cfg)
    actual.extend(continued.iter_results())
    differences = []
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a.input_block.data, b.input_block.data)
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
        differences.append(float(np.max(abs(a.rdm.data - b.rdm.data))))
    replay_errors = []
    replay = RadarRun(
        FrontendRecordedSource(directory / "recovered/mixing", block_pulses=11), cpi_pulses=32
    )
    for a, b in zip(expected, replay.iter_results(), strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
        replay_errors.append(float(np.max(abs(a.rdm.data - b.rdm.data))))
    assert hashes(original) == protected
    data = np.concatenate([r.input_block.data for r in expected], axis=1)
    restored = np.concatenate([r.input_block.data for r in actual], axis=1)
    times = np.concatenate([r.input_block.pulse_times_s for r in expected])
    r = int(np.argmin(abs(expected[0].input_block.range_axis_m - 300)))
    axes[0].plot(times * 1000, np.unwrap(np.angle(data[0, :, r])), color="0.5", label="完整参考")
    axes[0].plot(
        times[64::2] * 1000,
        np.unwrap(np.angle(restored[0, :, r]))[64::2],
        ".",
        label="崩溃后新分支",
    )
    axes[0].axvspan(
        times[64] * 1000, times[70] * 1000, color="tab:orange", alpha=0.2, label="缓存余量"
    )
    axes[0].set(
        title=f"{mode.upper()}：距离格 {r} 的连续相位",
        xlabel="绝对慢时间 / ms",
        ylabel="展开相位 / rad",
    )
    axes[1].plot(range(3), differences, "o-", label="恢复分支 vs 参考")
    axes[1].plot(range(3), replay_errors, "x--", label="分支文件回放 vs 参考")
    axes[1].set(
        title="逐 CPI 复数 RDM 最大差值",
        xlabel="CPI 编号",
        ylabel="最大 |ΔIQ| / 归一化幅度",
        ylim=(-1e-14, 1e-14),
    )
    axes[2].bar(
        [Path(v["original"]).name for v in report["records"]],
        [v["uncommitted_index_bytes"] for v in report["records"]],
        color="tab:orange",
    )
    axes[2].set(
        title=f"原文件全部保留：{len(protected)} 个，修改 0 个",
        xlabel="保存边界",
        ylabel="保留的未确认索引后缀 / bytes",
    )
    for ax in axes[:2]:
        ax.legend(fontsize=8)
    return {
        "mode": mode,
        "configuration": cfg,
        "cpi_shape": list(data[:, :32].shape),
        "rdm_errors": differences,
        "replay_errors": replay_errors,
        "original_file_hashes": protected,
        "original_modified_files": 0,
        "recovery_report": report,
        "restore_metrics": continued.metrics,
    }


def main():
    """保存科学图、真实输入和恢复配置，每次使用独立目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/recovery"))
    args = parser.parse_args()
    root = (args.output / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    _setup_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    rows = [experiment(root, mode, axes[i]) for i, mode in enumerate(("pd", "fmcw"))]
    fig.suptitle(
        "恢复分支：10 GHz / 四通道 / 20 m/s / 固定输入参考 SNR 15 dB\n"
        "已处理 64、检查点已采集 70、原记录多写至 77 脉冲；完整后缀、断裂索引和半写块留在原目录"
    )
    fig.savefig(root / "recovery.png", dpi=160)
    plt.close(fig)
    (root / "report.json").write_text(
        json.dumps(
            {
                "experiment_version": 1,
                "python": platform.python_version(),
                "numpy": version("numpy"),
                "radarforge": version("radarforge"),
                "runs": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(root)


if __name__ == "__main__":
    main()
