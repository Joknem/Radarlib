"""本机 CPU/GPU 数值与端到端测量；报告实际设备和计算/下载合计。"""

import json
import platform
import tempfile
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import PointTarget, PulsedLFMRadar, RadarProcessor, Scene, SNRNoise
from radarforge.backends import EchoBackend
from radarforge.io import save_recording
from radarforge.plotting import _setup_font


def main():
    """复现 100 km / 1 mm、线程确定性及初始化/前端/DSP/保存耗时。"""
    _setup_font()
    output = Path("artifacts/backends")
    output.mkdir(parents=True, exist_ok=True)
    engines, unavailable = {}, {}
    for name, backend, precision, parallel in [
        ("NumPy", "reference", "accurate", True),
        ("Rust 串行", "cpu", "accurate", False),
        ("Rayon", "cpu", "accurate", True),
        ("CUDA/CuPy", "cuda", "balanced", True),
        ("wgpu", "wgpu", "balanced", True),
    ]:
        try:
            engines[name] = EchoBackend(backend, precision=precision, parallel=parallel)
        except RuntimeError as exc:
            unavailable[name] = str(exc)
    distances = 100000 + np.arange(1001) * 1e-6
    phases = -4 * np.pi * 10e9 * distances / 299792458
    envelope = np.ones((1, len(phases)), complex)
    values = {name: engine.accumulate(envelope, phases[None]) for name, engine in engines.items()}
    reference = values["NumPy"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    report = {
        "platform": platform.platform(),
        "parameters": {
            "range_m": 100000,
            "displacement_m": 0.001,
            "fc_hz": 10e9,
            "timing_repeats": 3,
            "version": "backend-benchmark-v1",
        },
        "unavailable": unavailable,
    }
    for name, value in values.items():
        if name == "NumPy":
            continue
        axes[0, 0].plot((distances - 100000) * 1e3, np.angle(value * reference.conj()), label=name)
        axes[0, 1].plot((distances - 100000) * 1e3, (value - reference).real, label=f"{name} 实部")
        axes[0, 1].plot(
            (distances - 100000) * 1e3, (value - reference).imag, alpha=0.6, label=f"{name} 虚部"
        )
        delta = np.angle(value[1:] * value[:-1].conj())
        expected_delta = -4 * np.pi * 10e9 * np.diff(distances) / 299792458
        axes[0, 2].plot((distances[1:] - 100000) * 1e3, delta - expected_delta, label=name)
    report["errors"] = {
        name: {
            "max_abs": float(np.max(abs(value - reference))),
            "endpoint_phase_error_rad": float(
                np.angle(
                    value[-1] * value[0].conj() * np.exp(4j * np.pi * 10e9 * 0.001 / 299792458)
                )
            ),
        }
        for name, value in values.items()
    }
    sizes = [1024, 8192, 65536]
    rng = np.random.default_rng(81)
    timings = {}
    for name, engine in engines.items():
        durations = []
        for size in sizes:
            e = rng.normal(size=(8, size)) + 1j * rng.normal(size=(8, size))
            p = rng.uniform(-1e7, 1e7, size=(8, size))
            engine.accumulate(e, p)
            trials = []
            for _ in range(3):
                start = time.perf_counter()
                engine.accumulate(e, p)
                trials.append(time.perf_counter() - start)
            durations.append(float(np.median(trials)))
        timings[name] = durations
        axes[1, 0].loglog(sizes, durations, "o-", label=name)
    report["accumulation_wall_s"] = timings
    radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 128, 8e6, 160)
    scene = Scene([PointTarget(300, 6), PointTarget(650, -10)])
    totals = {}
    for name in ("NumPy", "Rayon", "CUDA/CuPy", "wgpu"):
        if name not in engines:
            continue
        backend = engines[name]
        tracemalloc.start()
        start = time.perf_counter()
        result = radar.acquire(
            scene,
            backend=backend.requested,
            precision=backend.precision,
            noise=SNRNoise(snr_db=5, reference="fixed", reference_power=1, power_unit="normalized"),
            noise_seed=81,
        )
        frontend = time.perf_counter() - start
        start = time.perf_counter()
        processed = RadarProcessor().process(result.range_profiles)
        dsp = time.perf_counter() - start
        with tempfile.TemporaryDirectory(prefix="radarforge-benchmark-") as temporary:
            start = time.perf_counter()
            save_recording(Path(temporary) / "capture", [result.range_profiles])
            saved = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        totals[name] = {
            "frontend_s": frontend,
            "dsp_s": dsp,
            "save_s": saved,
            "total_s": frontend + dsp + saved,
            "python_traced_peak_bytes": peak,
            "echo": result.metadata["echo_backend"],
            "detections": len(processed.detections),
        }
    report["end_to_end"] = totals
    report["engine_timings"] = {name: engine.report() for name, engine in engines.items()}
    try:
        import resource

        report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if platform.system() == "Darwin" else 1024
        )
    except ImportError:
        report["process_peak_rss_bytes"] = None
    # RSS 是整个基准进程累计峰值；不能归因于某一个后端。
    bottoms = np.zeros(len(totals))
    for field, label in [("frontend_s", "准备+前端"), ("dsp_s", "DSP"), ("save_s", "标准保存")]:
        heights = [item[field] for item in totals.values()]
        axes[1, 1].bar(list(totals), heights, bottom=bottoms, label=label)
        bottoms += heights
    axes[1, 2].bar(
        list(totals), [item["python_traced_peak_bytes"] / 1024**2 for item in totals.values()]
    )
    for ax, title, xlabel, ylabel in zip(
        axes.flat,
        [
            "100 km / 1 mm：绝对相位对照",
            "同一输入：复数差值",
            "相邻微位移：差分相位误差",
            "8 路径叠加：含调用与传输的墙钟时间",
            "完整前端→处理→标准保存",
            "端到端 Python 跟踪内存峰值",
        ],
        ["位移 / mm"] * 3 + ["输出样本数", "后端", "后端"],
        ["相位误差 / rad", "复幅度差", "相位误差 / rad", "时间 / s", "时间 / s", "内存 / MiB"],
        strict=True,
    ):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    for ax in axes.flat:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.savefig(output / "backend_diagnostics.png", dpi=140)
    plt.close(fig)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report["errors"], ensure_ascii=False))
    print(output.resolve())


if __name__ == "__main__":
    main()
