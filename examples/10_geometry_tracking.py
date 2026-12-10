"""刚体运动、微多普勒、航迹和接收机诊断；生成科学图与离线交互动画。"""

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

from radarforge import (
    ArrayGeometry,
    GeometricScene,
    LinearTrajectory,
    PlanarTracker,
    RigidMotion,
    RigidScatterer,
)
from radarforge.geometry import geometric_echo
from radarforge.plotting import _setup_font
from radarforge.receiver import ReceiverChain, colored_noise
from radarforge.waveforms import LFMConfig, LFMWaveform


def main():
    """相位通过真实运动路径生成，跟踪算例明确采用独立解析量测。"""
    _setup_font()
    output = Path("artifacts/geometry")
    output.mkdir(parents=True, exist_ok=True)
    motion = RigidMotion(LinearTrajectory((300, 0, 0)), angular_velocity_rad_s=(2, 3, 8))
    points = [
        RigidScatterer(motion, (0.2, 0, 0)),
        RigidScatterer(motion, (-0.2, 0, 0), complex_scattering=0.7j),
    ]
    times = np.arange(4096) / 2048 + 0.01
    wave = LFMWaveform(LFMConfig(0, 3, 2048))
    echo = geometric_echo(
        wave, GeometricScene(tuple(points)), times, 10e9, ArrayGeometry(np.zeros((1, 3)))
    )[0]
    frequencies, frames, spectrum = stft(
        echo, fs=2048, nperseg=256, noverlap=224, return_onesided=False, boundary=None, padded=False
    )
    frequencies = np.fft.fftshift(frequencies)
    power = abs(np.fft.fftshift(spectrum, axes=0)) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    mesh = axes[0].pcolormesh(
        frames + times[0],
        frequencies,
        10 * np.log10(np.maximum(power / power.max(), 1e-8)),
        vmin=-50,
        vmax=0,
        shading="auto",
    )
    axes[0].set(
        title="旋转刚体：路径相位产生微多普勒",
        xlabel="绝对时间 / s",
        ylabel="Doppler / Hz",
        ylim=(-180, 180),
    )
    fig.colorbar(mesh, ax=axes[0], label="相对全图峰值 / dB")
    tracker = PlanarTracker(measurement_std_m=0.7, acceleration_std_mps2=0.1)
    rng = np.random.default_rng(7)
    histories = {}
    for index in range(20):
        truth = np.array([[100 + 2 * index, -12 + 2 * index], [140 - 2 * index, 15 - 2 * index]])
        observed = truth + rng.normal(scale=0.7, size=(2, 2))
        detections = []
        for j, (x, y) in enumerate(observed):
            if index in (9, 10) and j == 0:
                continue
            axes[1].plot(x, y, ".", color="gray", alpha=0.4)
            detections.append(
                SimpleNamespace(
                    range_m=float(np.hypot(x, y)), azimuth_deg=float(np.rad2deg(np.arctan2(y, x)))
                )
            )
        for track in tracker.update(detections, float(index)):
            histories.setdefault(track.track_id, []).append(track.position_m)
    for identity, positions in histories.items():
        positions = np.array(positions)
        axes[1].plot(positions[:, 0], positions[:, 1], label=f"航迹 {identity}")
    axes[1].set(title="独立平面量测：交叉与短暂漏检", xlabel="x / m", ylabel="y / m")
    axes[1].legend()
    raw = colored_noise((1, 8192), (1,), 1, seed=9)
    chain = ReceiverChain(taps=(0.25, 0.25, 0.25, 0.25), decimation=2)
    filtered = chain.apply(np.zeros_like(raw), raw, 2048)
    axes[2].psd(raw[0], NFFT=512, Fs=2048, sides="twosided", label="输入白噪声")
    axes[2].psd(
        filtered.received[0, 10:], NFFT=512, Fs=1024, sides="twosided", label="FIR 与抽取后"
    )
    axes[2].set(title="接收滤波改变噪声带宽与相关性", xlabel="频率 / Hz", ylabel="PSD / dB/Hz")
    axes[2].legend()
    fig.savefig(output / "physics_and_tracking.png", dpi=150)
    plt.close(fig)
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("安装 ui 可选依赖后可生成刚体动画")
        return
    animation_times = np.linspace(0, 2, 101)
    coordinates = np.stack([point.position(animation_times) for point in points], axis=1)

    def trace(position):
        return go.Scatter3d(
            x=position[:, 0],
            y=position[:, 1],
            z=position[:, 2],
            mode="markers+lines",
            marker={"size": 7, "color": ["#16a085", "#d35400"]},
        )

    figure = go.Figure(
        data=[trace(coordinates[0])],
        frames=[
            go.Frame(data=[trace(position)], name=str(i)) for i, position in enumerate(coordinates)
        ],
    )
    figure.update_layout(
        title="刚体散射点运动 · 世界坐标中的目标邻域",
        scene={
            "xaxis": {"title": "x / m", "range": [299.7, 300.3]},
            "yaxis": {"title": "y / m", "range": [-0.3, 0.3]},
            "zaxis": {"title": "z / m", "range": [-0.3, 0.3]},
            "aspectmode": "cube",
        },
        updatemenus=[
            {
                "type": "buttons",
                "buttons": [
                    {
                        "label": "播放",
                        "method": "animate",
                        "args": [
                            None,
                            {"frame": {"duration": 30, "redraw": True}, "fromcurrent": True},
                        ],
                    },
                    {
                        "label": "暂停",
                        "method": "animate",
                        "args": [[None], {"mode": "immediate", "frame": {"duration": 0}}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "steps": [
                    {
                        "label": f"{time:.2f}s",
                        "method": "animate",
                        "args": [
                            [str(i)],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": True}},
                        ],
                    }
                    for i, time in enumerate(animation_times)
                ]
            }
        ],
    )
    figure.write_html(
        output / "rigid_motion.html",
        include_plotlyjs=True,
        auto_play=False,
        config={"modeBarButtonsToRemove": ["sendChartToCloud"]},
    )
    print(output.resolve())


if __name__ == "__main__":
    main()
