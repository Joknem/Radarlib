"""对比公开船型在两档有效波高下的六自由度，并给出 S-175 航行工况。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import JonswapSea, VesselRAO, WaveDrivenMotion
from radarforge.plotting import _setup_font

CASES = [
    ("supply_capytaine", "海工补给船", 0.0),
    ("s175_capytaine", "S-175 集装箱船", 0.0),
    ("s175_shipx", "S-175 集装箱船", 3.5),
]
DOFS = ("纵荡 (m)", "横荡 (m)", "垂荡 (m)", "横摇 (°)", "纵摇 (°)", "艏摇 (°)")


def main():
    out = Path(__file__).resolve().parents[1] / "artifacts/sea_state"
    out.mkdir(parents=True, exist_ok=True)
    _setup_font()
    fig, axes = plt.subplots(6, 2, sharex=True, sharey="row", figsize=(11, 9), layout="constrained")
    times = np.arange(0, 60.05, 0.1)
    rows = []
    for col, hs in enumerate([1.0, 2.0]):
        sea = JonswapSea(hs, peak_period_s=8, propagation_deg=135, seed=37)
        axes[0, col].set_title(f"有效波高 {hs:g} m  ·  {sea.sea_state_code} 级")
        for key, label, speed in CASES:
            rao = VesselRAO.from_preset(key, speed_mps=speed, relative_wave_deg=135)
            motion = WaveDrivenMotion(sea, rao, (4800, 0, 0), heading_deg=0)
            # 独立均匀随机波相位的理论标准差，可直接比较不同航速与船型。
            amplitudes = sea.amplitude_m[:, None] * rao.sample(sea.frequency_hz)
            sigma = np.sqrt(0.5 * np.sum(abs(amplitudes) ** 2, axis=0))
            sigma[3:] = np.rad2deg(sigma[3:])
            rows.append([key, speed, hs, sea.peak_period_s, sea.propagation_deg, *sigma])
            if speed == 0:
                state = motion.states(times)
                state[:, 3:] = np.rad2deg(state[:, 3:])
                color = "#047773" if key == "supply_capytaine" else "#ba5626"
                for ax, values in zip(axes[:, col], state.T, strict=True):
                    ax.plot(times, values, color=color, label=label, lw=1.25)
        axes[-1, col].set_xlabel("时间 (s)")
    for row, label in enumerate(DOFS):
        axes[row, 0].set_ylabel(label)
        for ax in axes[row]:
            ax.set_xlim(times[0], times[-1])
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("同一斜向波场中的船体运动  ·  零航速，谱峰周期 8 s", fontsize=15)
    fig.savefig(out / "vessel_motion_comparison.png", dpi=160)
    plt.close(fig)
    with (out / "vessel_motion_std.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "preset",
                "speed_mps",
                "hs_m",
                "tp_s",
                "relative_wave_deg",
                "surge_std_m",
                "sway_std_m",
                "heave_std_m",
                "roll_std_deg",
                "pitch_std_deg",
                "yaw_std_deg",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
