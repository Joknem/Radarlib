"""MVP 示例：两个目标的 FMCW 距离-多普勒图。

运行：`uv run --extra viz python examples/02_fmcw_two_targets.py`
"""

from radarforge import PointTarget, Radar, Scene
from radarforge.plotting import plot_rdm


def main() -> None:
    """用同一个 Scene 生成两个目标的 FMCW RDM。"""
    scene = Scene(
        [
            PointTarget(300.0, radial_velocity_mps=3.0, complex_scattering=1.0 + 0.0j),
            PointTarget(600.0, radial_velocity_mps=-2.0, complex_scattering=0.8 + 0.0j),
        ]
    )
    radar = Radar.fmcw(
        fc_hz=10e9,
        bandwidth_hz=20e6,
        chirp_duration_s=20e-6,
        chirp_period_s=25e-6,
        n_chirps=256,
        fs_adc_hz=50e6,
    )
    result = radar.simulate(scene)
    output = "artifacts/02_fmcw_two_targets.png"
    plot_rdm(result.rdm, "RadarForge MVP：FMCW 两目标 RDM", output=output)
    print(f"已生成：{output}")


if __name__ == "__main__":
    main()
