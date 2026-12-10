"""二维相干双源的空间平滑对照实验。

运行：``uv run python examples/58_planar_coherent_sources.py``。
图像写入被 Git 忽略的 ``artifacts/planar-coherent-sources/``，展示原始
4×4 协方差与 3×3 平移子阵空间平滑后的 MUSIC 角度谱、特征值和数据形状。
两个目标共享同一慢时间复包络，因此原始协方差理论上秩为一；空间平滑
利用不同平移子阵的统计平均恢复可辨识的两个源子空间。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from radarforge import (
    ChannelDescriptor,
    DirectionalArray,
    DirectionAngleEstimator,
    RangeProfileBlock,
    SampleCovariance,
    SnapshotSelector,
)


def build_block():
    """生成没有调用测角函数的独立解析平面波观测。"""
    fc_hz = 10e9
    wavelength = 299792458.0 / fc_hz
    positions = np.array(
        [[0.0, y * wavelength / 2, z * wavelength / 2] for y in range(4) for z in range(4)]
    )
    channels = tuple(
        ChannelDescriptor(str(index), "rx", tuple(position), True)
        for index, position in enumerate(positions)
    )
    angles = [(-22.0, -10.0), (25.0, 20.0)]
    directions = []
    for azimuth, elevation in np.deg2rad(angles):
        directions.append(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )
    steering = np.exp(
        2j * np.pi / wavelength * (positions - positions[0]) @ np.asarray(directions).T
    )
    tone = np.exp(2j * np.pi * np.arange(64) / 64)
    data = (steering @ np.array([1.0, 0.7]))[:, None] * tone[None, :]
    rng = np.random.default_rng(20261027)
    data += 0.02 * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    return (
        RangeProfileBlock(
            data[:, :, None],
            np.array([100.0]),
            np.arange(64) * 1e-6,
            channels,
            "receive",
            True,
            True,
            {"fc_hz": fc_hz, "range_method": "external"},
            {"iq_unit": "normalized"},
        ),
        positions,
        fc_hz,
    )


def main():
    """生成对照图、JSON 摘要并打印输出位置。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "STHeiti",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    block, positions, fc_hz = build_block()
    context = {"range_bin": 0, "doppler_bin": 0}
    raw = SnapshotSelector("range_pulses").process(block, None, context)
    smoothed = SnapshotSelector("range_pulses", planar_smoothing_shape=(3, 3)).process(
        block, None, context
    )
    raw_cov = SampleCovariance().process(raw, None, {})
    smoothed_cov = SampleCovariance().process(smoothed, None, {})
    azimuth = tuple(np.arange(-60, 61, 2.0))
    elevation = tuple(np.arange(-40, 41, 2.0))
    estimator = DirectionAngleEstimator("music", azimuth, elevation, 2, 1)
    raw_result = estimator.process(
        raw_cov,
        None,
        {
            "array": DirectionalArray(positions),
            "fc_hz": fc_hz,
            "phase_convention": "receive",
        },
    )
    smoothed_positions = np.array([channel.position_m for channel in smoothed.channels])
    smoothed_result = estimator.process(
        smoothed_cov,
        None,
        {
            "array": DirectionalArray(smoothed_positions),
            "fc_hz": fc_hz,
            "phase_convention": "receive",
        },
    )

    output = Path("artifacts/planar-coherent-sources")
    output.mkdir(parents=True, exist_ok=True)
    spectra = np.stack((raw_result.power, smoothed_result.power))
    spectra_db = 10 * np.log10(np.maximum(spectra, np.finfo(float).tiny))
    extent = [azimuth[0], azimuth[-1], elevation[0], elevation[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, image, title, estimate in zip(
        axes,
        spectra_db,
        ("原始 4×4 协方差：相干源秩亏", "3×3 子阵空间平滑：恢复双源"),
        (raw_result.estimated_directions_deg, smoothed_result.estimated_directions_deg),
        strict=True,
    ):
        display = np.clip(image - np.nanmax(image), -45, 0)
        axis.imshow(display, origin="lower", extent=extent, aspect="auto", cmap="magma")
        if len(estimate):
            axis.scatter(estimate[:, 0], estimate[:, 1], marker="x", color="#22d3ee", s=65)
        axis.set_xlabel("方位角 (deg)")
        axis.set_ylabel("俯仰角 (deg)")
        axis.set_title(title)
    fig.colorbar(axes[0].images[0], ax=axes, label="相对 MUSIC 谱 (dB)", shrink=0.85)
    fig.text(
        0.01,
        -0.02,
        "观察：原始相干数据只有一个显著空间特征值；平滑后谱峰应接近 (-22°, -10°) 与 (25°, 20°)。"
        "异常先检查相干源假设、子阵网格和相位约定。",
        fontsize=9,
    )
    fig.savefig(output / "coherent-music-comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    summary = {
        "raw_shape": list(raw.data.shape),
        "smoothed_shape": list(smoothed.data.shape),
        "subarray_count": smoothed.selection["planar_spatial_smoothing"]["subarray_count"],
        "raw_eigenvalues": np.linalg.eigvalsh(raw_cov.matrix).tolist(),
        "smoothed_eigenvalues": np.linalg.eigvalsh(smoothed_cov.matrix).tolist(),
        "raw_estimates_deg": raw_result.estimated_directions_deg.tolist(),
        "smoothed_estimates_deg": smoothed_result.estimated_directions_deg.tolist(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output.resolve()), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
