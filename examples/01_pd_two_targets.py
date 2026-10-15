"""MVP 示例：两个目标的 PD 距离-多普勒图。

运行：`uv run --extra viz python examples/01_pd_two_targets.py`
"""

from radarforge import PointTarget, Radar, Scene
from radarforge.plotting import plot_rdm


def main() -> None:
    """用同一个 Scene 生成两个目标的 PD RDM。"""
    scene = Scene(
        [
            PointTarget(300.0, radial_velocity_mps=3.0, complex_scattering=1.0 + 0.0j),
            PointTarget(600.0, radial_velocity_mps=-2.0, complex_scattering=0.8 + 0.0j),
        ]
    )
    radar = Radar.pulsed_lfm(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        pulse_width_s=10e-6,
        pri_s=100e-6,
        n_pulses=128,
        fs_adc_hz=50e6,
        n_fast_samples=1024,
    )
    result = radar.simulate(scene)
    output = "artifacts/01_pd_two_targets.png"
    plot_rdm(result.rdm, "RadarForge MVP：PD 两目标 RDM", output=output)
    print(f"已生成：{output}")


if __name__ == "__main__":
    main()
