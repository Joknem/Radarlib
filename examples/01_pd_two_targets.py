"""两个目标的 PD 距离-多普勒图：显式热噪声与无噪声对照。

运行：`uv run --extra viz python examples/01_pd_two_targets.py`
"""

from pathlib import Path

from radarforge import PointTarget, Radar, RadarEquation, Scene, ThermalNoise
from radarforge.plotting import plot_rdm, plot_rdm_components
from radarforge.results import RDMResult


def main() -> None:
    """生成标定后的 PD RDM，报告输入端 SNR 并保存含噪/无噪对照。"""
    scene = Scene(
        [
            PointTarget(300.0, radial_velocity_mps=3.0, rcs_m2=1.0),
            PointTarget(600.0, radial_velocity_mps=-2.0, rcs_m2=0.64),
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
    # RCS 决定散射幅度；接收热噪声在脉压前加入，随全部 DSP 一起传播。
    budget = RadarEquation(tx_power_w=1.0, tx_gain_db=20.0, rx_gain_db=20.0)
    noise = ThermalNoise(source_temperature_k=290.0, noise_figure_db=3.0)
    result = radar.simulate(scene, link_budget=budget, noise=noise, noise_seed=42)
    for index, target in enumerate(result.metadata["target_link_budgets_at_t0"], start=1):
        print(f"目标 {index}：t=0 开启期理论输入 SNR = {target['input_snr_db_at_t0']:.2f} dB")
    # 完整窗口含关断区和两目标相干叠加，不能直接与某个目标的开启期预算比较。
    measured = result.snr_reports["rx_baseband"].measured_snr_db
    print(f"全场景、完整接收窗口实测输入 SNR = {measured:.2f} dB（含占空比）")
    output = Path(__file__).resolve().parents[1] / "artifacts/01_pd_two_targets.png"
    shared_peak = float((abs(result.components["rdm"].signal) ** 2).max())
    plot_rdm(
        result.rdm,
        f"PD 含热噪声：全窗口输入 SNR={measured:.2f} dB",
        output=output,
        reference_power=shared_peak,
    )
    clean_rdm = RDMResult(
        result.components["rdm"].signal, result.rdm.range_axis_m, result.rdm.velocity_axis_mps
    )
    plot_rdm(
        clean_rdm,
        "PD 无噪声对照：同一功率预算",
        output=output.with_stem(output.stem + "_clean"),
        reference_power=shared_peak,
    )
    plot_rdm_components(
        result,
        output.with_stem(output.stem + "_components"),
        targets=[(t.range_m, t.radial_velocity_mps) for t in scene.targets],
    )
    print(f"已生成接收图、无噪对照与统一色标分量图：{output}")


if __name__ == "__main__":
    main()
