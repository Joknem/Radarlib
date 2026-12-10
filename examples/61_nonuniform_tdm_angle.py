"""非周期 TDM 的虚拟阵列测角演示。

运行：``uv run --extra viz python examples/61_nonuniform_tdm_angle.py``。
输出写入 ``artifacts/nonuniform-tdm-angle/``。输入是物理 Rx 距离像
``(Rx, pulse, range)``；非均匀 Doppler 保持同一物理通道轴，空间选择节点在
目标 Doppler 格按 Tx 分组投影，输出 ``(Tx×Rx, 1)`` 虚拟空间快拍。
图中同时标出真实事件时间、投影后的虚拟阵列相位和 Bartlett 方位谱。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from radarforge import (
    CFARResult,
    ChannelDescriptor,
    NonuniformDoppler,
    NonuniformTDMSnapshotSelector,
    RadarProcessor,
    RangeProfileBlock,
    SampleCovariance,
    SpatialAngleEstimator,
)


def build_block():
    """生成一个非周期 Tx 事件、单目标和两物理 Rx 的复数距离像。"""
    fc_hz, doppler_hz, angle_deg = 10e9, 1375.0, 20.0
    wavelength_m = 299792458.0 / fc_hz
    pulse_times_s = np.array([0, 60, 130, 190, 260, 320, 390, 450]) * 1e-6
    event_tx_indices = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    tx_positions_m = np.array([[0.0, 0.0, 0.0], [0.0, wavelength_m, 0.0]])
    rx_positions_m = np.array([[0.0, 0.0, 0.0], [0.0, wavelength_m / 2, 0.0]])
    virtual_positions_m = (tx_positions_m[:, None, :] + rx_positions_m[None, :, :]).reshape(-1, 3)
    steering = np.exp(
        2j * np.pi / wavelength_m * virtual_positions_m[:, 1] * np.sin(np.deg2rad(angle_deg))
    )
    data = np.zeros((2, pulse_times_s.size, 4), dtype=np.complex128)
    for pulse, (time_s, tx_index) in enumerate(zip(pulse_times_s, event_tx_indices, strict=True)):
        data[:, pulse, 2] = steering[2 * tx_index : 2 * tx_index + 2] * np.exp(
            2j * np.pi * doppler_hz * time_s
        )
    channels = tuple(
        ChannelDescriptor(str(i), "rx", tuple(position), True)
        for i, position in enumerate(rx_positions_m)
    )
    block = RangeProfileBlock(
        data,
        np.arange(4.0),
        pulse_times_s,
        channels,
        "receive",
        True,
        True,
        {
            "range_method": "external",
            "fc_hz": fc_hz,
            "tdm_schedule": {
                "schedule_kind": "nonuniform",
                "event_times_s": pulse_times_s.tolist(),
                "event_tx_indices": event_tx_indices.tolist(),
                "tx_positions_m": tx_positions_m.tolist(),
                "slot_period_s": 50e-6,
            },
        },
        {"iq_unit": "normalized"},
    )
    return block, doppler_hz, angle_deg, tx_positions_m, rx_positions_m


def main():
    """运行统一处理链并生成可解释的非周期 TDM 测角图。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "STHeiti",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    block, target_fd, target_angle, tx_positions, rx_positions = build_block()
    frequency_axis = np.linspace(-3000.0, 3000.0, 241)

    def detector(observed, context):
        """演示用单元检测器，只选取已知合成目标所在距离格。"""
        doppler_bin = int(np.argmin(abs(context["rdm"].doppler_axis_hz - target_fd)))
        mask = np.zeros(observed.shape, dtype=bool)
        mask[doppler_bin, 2] = True
        power = abs(observed) ** 2
        return CFARResult(
            mask,
            np.full(observed.shape, 1e-12),
            power,
            np.full(observed.shape, 1e-12),
            "single_synthetic_cell",
        )

    processor = (
        RadarProcessor.from_config({"scan_angles_deg": tuple(np.linspace(-60, 60, 241))})
        .with_step("doppler", NonuniformDoppler(tuple(frequency_axis), slow_window=None))
        .with_step("detector", detector)
        .with_step("snapshots", NonuniformTDMSnapshotSelector(slow_window=None))
        .with_step("covariance", SampleCovariance())
        .with_step("angle", SpatialAngleEstimator("bartlett"))
    )
    result = processor.process(block)
    snapshots = result.angle_spectra[0].spatial_metadata["snapshots"]
    angle_spectrum = result.angle_spectra[0]
    virtual_channels = snapshots["channels"]
    virtual_y = np.array(
        [
            tx_positions[int(name.split("/")[0][2:]), 1] + rx_positions[int(name.split("/")[1]), 1]
            for name in virtual_channels
        ]
    )
    # 快拍本身位于处理链的局部对象中；重新调用选择节点只用于画出代表性幅相，
    # 不改变 result 中已经保存的测角结果。
    rdm = NonuniformDoppler(tuple(frequency_axis), slow_window=None).process(block, None, {})
    spatial = NonuniformTDMSnapshotSelector(slow_window=None).process(
        block,
        None,
        {
            "rdm": rdm,
            "range_bin": 2,
            "doppler_bin": int(np.argmin(abs(frequency_axis - target_fd))),
        },
    )
    projected = spatial.data[:, 0]
    phase = np.unwrap(np.angle(projected))

    output = Path("artifacts/nonuniform-tdm-angle")
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), constrained_layout=True)
    event_times_us = block.pulse_times_s * 1e6
    for tx_index in range(2):
        selected = block.acquisition["tdm_schedule"]["event_tx_indices"]
        selected = np.asarray(selected) == tx_index
        axes[0].plot(
            event_times_us[selected],
            np.full(np.count_nonzero(selected), tx_index),
            "o-",
            label=f"Tx{tx_index}",
        )
    axes[0].set_yticks([0, 1], ["Tx0", "Tx1"])
    axes[0].set_xlabel("实际事件时间 (μs)")
    axes[0].set_title("非周期 TDM：Tx 事件不等间隔，Doppler 使用真实时间")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        virtual_y / wavelength_m if (wavelength_m := 299792458 / 10e9) else virtual_y, phase, "o-"
    )
    axes[1].set_xlabel("虚拟阵元位置 / 波长")
    axes[1].set_ylabel("投影后空间相位 (rad，展开)")
    axes[1].set_title("按 Tx 分组的实际时间投影：剩余相位对应 Tx+Rx 虚拟孔径")
    axes[1].grid(alpha=0.25)

    spectrum_power = np.maximum(angle_spectrum.power, np.finfo(float).tiny)
    axes[2].plot(
        angle_spectrum.scan_angles_deg,
        10 * np.log10(spectrum_power / np.max(spectrum_power)),
    )
    axes[2].axvline(target_angle, color="C1", linestyle="--", label="理论角度")
    axes[2].axvline(
        result.detections[0].azimuth_deg,
        color="C2",
        linestyle=":",
        label=f"估计 {result.detections[0].azimuth_deg:.1f}°",
    )
    axes[2].set_xlabel("方位角 (deg)")
    axes[2].set_ylabel("归一化 Bartlett 功率 (dB)")
    axes[2].set_title("非周期 TDM 虚拟阵列角度谱")
    axes[2].set_ylim(-35, 1)
    axes[2].grid(alpha=0.25)
    axes[2].legend()
    fig.text(
        0.01,
        0.005,
        "观察：第一图的间隔不规则；第二图应呈近似直线；第三图峰值应落在理论角度。"
        "异常时先查事件时间、Doppler 频率和 Tx/Rx 坐标。",
        fontsize=9,
    )
    fig.savefig(output / "nonuniform-tdm-angle.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    summary = {
        "input_shape": list(block.data.shape),
        "virtual_snapshot_shape": list(spatial.data.shape),
        "rdm_shape": list(result.rdm.data.shape),
        "target_doppler_hz": target_fd,
        "estimated_doppler_hz": result.detections[0].doppler_hz,
        "target_angle_deg": target_angle,
        "estimated_angle_deg": result.detections[0].azimuth_deg,
        "virtual_channels": virtual_channels,
        "event_intervals_us": np.diff(event_times_us).tolist(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output.resolve()), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
