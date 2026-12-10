"""相同波相位下比较 1 m 与 2 m 谱有效波高，并从波致散射点采集复距离像。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import (
    ArrayGeometry,
    GeometricRadar,
    GeometricScene,
    JonswapSea,
    PulsedLFMRadar,
    RigidScatterer,
    VesselRAO,
    WaveDrivenMotion,
)
from radarforge.plotting import _setup_font


def example_rao():
    """合成教学表，展示单位、幅相和接口；用于 3.5 m/s、相对传播方向 135°。"""
    freq = np.array([0.02, 0.08, 0.15, 0.30, 0.60])
    # 前三列为 m/m，后三列以下用 deg/m 列出，再换成接口要求的 rad/m。
    gains = np.array(
        [
            [0.55, 0.35, 1.00, 0.10, 0.10, 0.02],
            [0.45, 0.32, 0.92, 1.10, 0.90, 0.12],
            [0.22, 0.20, 0.72, 2.00, 1.40, 0.30],
            [0.08, 0.06, 0.20, 0.55, 0.40, 0.08],
            [0.01, 0.01, 0.04, 0.05, 0.04, 0.01],
        ]
    )
    gains[:, 3:] = np.deg2rad(gains[:, 3:])
    lag = np.deg2rad([70, 50, 20, 80, 55, 70])
    return VesselRAO(freq, gains * np.exp(-1j * lag), speed_mps=3.5, relative_wave_deg=135)


def main():
    _setup_font()
    times = np.arange(0, 60, 0.1)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6), layout="constrained")
    for hs, color in [(1.0, "#087787"), (2.0, "#b45c24")]:
        sea = JonswapSea(hs, peak_period_s=8, propagation_deg=135, seed=37)
        motion = WaveDrivenMotion(sea, example_rao(), (300, 0, 0), heading_deg=0)
        eta = sea.elevation(times, x_m=300 + 3.5 * times)
        states = motion.states(times)
        curves = (eta, states[:, 2], np.rad2deg(states[:, 3]))
        for ax, curve in zip(axes, curves, strict=True):
            ax.plot(times, curve, color=color, label=f"Hs = {hs:.0f} m", lw=1.4)
        scene = GeometricScene(tuple(RigidScatterer(motion, (x, 0, 2)) for x in (-8, 8)))
        base = PulsedLFMRadar(9.4e9, 5e6, 4e-6, 1e-3, 16, 12e6, 128)
        block = GeometricRadar(base, ArrayGeometry(np.zeros((1, 3)))).acquire(scene).range_profiles
        print(f"Hs={hs:g} m，波高级别 {sea.sea_state_code}，距离像形状 {block.data.shape}")
    for ax, label in zip(axes, ("船位处波面 (m)", "垂荡 (m)", "横摇 (°)"), strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("时间 (s)")
    fig.suptitle("同一波浪实现与示例船体响应  ·  谱峰周期 8 s")
    path = Path(__file__).resolve().parents[1] / "artifacts/sea_state/height_response.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
