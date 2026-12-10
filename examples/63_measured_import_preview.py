"""脉压后复数 IQ 的导入预览：轴、幅度、通道相位和能力边界。

本例用一个带噪声的四通道复数距离像模拟“设备适配器已经完成脉压”的输出，
再通过 ``save_numpy_range_profile`` 和 ``NumpyRangeProfileSource.inspect`` 走
与未来实测文件相同的入口。它不执行脉压，也不把目标真值写入后端处理。

图形第一栏看输入样本的形状和幅度，第二栏看相邻接收通道的相位差与相干度，
底部文字显示 Doppler、速度和阵列测角是否具备所需元数据。异常时先检查
设备适配器是否保留复数相位、真实脉冲时间、通道坐标和 IQ 单位。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    ChannelDescriptor,
    NumpyRangeProfileSource,
    RangeProfileBlock,
    save_numpy_range_profile,
)
from radarforge.plotting import _setup_font


def build_measured_block():
    """构造一个保留阵列空间相位的脉压后 IQ 块。"""
    channels, pulses, bins = 4, 32, 256
    fc_hz = 10e9
    angle_deg = 18.0
    ranges = 50.0 + np.arange(bins, dtype=float) * 0.25
    times = np.arange(pulses, dtype=float) * 80e-6
    target_bin = 104
    envelope = np.exp(-0.5 * ((np.arange(bins) - target_bin) / 1.7) ** 2)
    slow = np.exp(2j * np.pi * 1200.0 * times)
    spatial = np.exp(1j * np.pi * np.arange(channels) * np.sin(np.deg2rad(angle_deg)))
    rng = np.random.default_rng(63)
    data = spatial[:, None, None] * slow[None, :, None] * envelope[None, None, :]
    data = data + 0.04 * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    return RangeProfileBlock(
        data.astype(np.complex128),
        ranges,
        times,
        tuple(
            ChannelDescriptor(f"rx{index}", "rx", (0.0, 0.015 * index, 0.0), True)
            for index in range(channels)
        ),
        "receive",
        True,
        True,
        {"fc_hz": fc_hz, "range_method": "external", "bandwidth_hz": 300e6},
        {"iq_unit": "normalized", "source_stage": "pulse_compressed"},
        provenance={"adapter": "synthetic-vendor-export", "pulse_compressed": True},
    )


def main():
    """写入标准 NPY 目录、生成预览图和 JSON 诊断。"""
    _setup_font()
    output = Path("artifacts/measured-import-preview")
    output.mkdir(parents=True, exist_ok=True)
    block = build_measured_block()
    path = save_numpy_range_profile(
        output / "array",
        block,
        metadata={"device": "synthetic-vendor-export", "bandwidth_hz": 300e6},
    )
    inspection = NumpyRangeProfileSource(path).inspect()
    preview = inspection["preview"]
    values = block.data[0]
    values_db = 20 * np.log10(np.maximum(abs(values), 1e-12) / np.max(abs(values)))
    phase_pairs = preview["channel_phase"]["pairs"]

    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    axes[0, 0].imshow(
        values_db,
        extent=[block.range_axis_m[0], block.range_axis_m[-1], 0, block.pulse_times_s[-1] * 1e6],
        origin="lower",
        aspect="auto",
        vmin=-45,
        vmax=0,
        cmap="viridis",
    )
    axes[0, 0].set_title(f"通道 rx0 幅度\nshape={block.data.shape}, dtype={block.data.dtype}")
    axes[0, 0].set_xlabel("距离 / m")
    axes[0, 0].set_ylabel("脉冲时间 / μs")

    labels = [f"{item['channel_i']}→{item['channel_j']}" for item in phase_pairs]
    phase_values = [item["mean_phase_rad"] for item in phase_pairs]
    coherence = [item["coherence"] for item in phase_pairs]
    positions = np.arange(len(labels))
    axes[0, 1].bar(positions, phase_values, color="tab:blue", label="平均相位差 / rad")
    axes[0, 1].set_xticks(positions, labels)
    axes[0, 1].set_ylabel("相位差 / rad")
    axes[0, 1].set_title("相邻通道复相干性")
    second = axes[0, 1].twinx()
    second.plot(positions, coherence, "o-", color="tab:red", label="相干度")
    second.set_ylim(0, 1.05)
    second.set_ylabel("相干度")

    axes[1, 0].hist(abs(block.data).ravel(), bins=50, color="tab:green", alpha=0.8)
    axes[1, 0].set_title("全部有效 IQ 样本幅度分布")
    axes[1, 0].set_xlabel("|IQ|（归一化单位）")
    axes[1, 0].set_ylabel("样本数")
    axes[1, 0].grid(alpha=0.25)

    capabilities = preview["capabilities"]
    lines = [
        f"导入状态：{preview['status']}",
        f"距离轴均匀：{preview['axes']['range_m']['uniform']}",
        f"脉冲时间均匀：{preview['axes']['pulse_time_s']['uniform']}",
        f"有效比例：{preview['iq']['valid_fraction']:.3f}",
        f"Doppler Hz：{capabilities['doppler_hz']['available']}",
        f"速度 m/s：{capabilities['speed_mps']['available']}",
        f"阵列测角：{capabilities['array_angle']['available']}",
    ]
    if preview["missing_fields"]:
        lines.append("缺失字段：" + ", ".join(preview["missing_fields"]))
    if preview["warnings"]:
        lines.append("警告：" + "；".join(preview["warnings"]))
    axes[1, 1].text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=12)
    axes[1, 1].set_title("正式处理前的能力预览")
    axes[1, 1].set_axis_off()
    figure.suptitle("脉压后复数 IQ 导入预览：只校验和诊断，不重新脉压", fontsize=15)
    figure.savefig(output / "measured-import-preview.png", dpi=160)
    plt.close(figure)
    (output / "inspection.json").write_text(
        json.dumps(inspection, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(inspection, ensure_ascii=False, indent=2))
    print(output.resolve())


if __name__ == "__main__":
    main()
