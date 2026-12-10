"""CuPy/CUDA 矩阵后端的精度对照与性能基准。

默认 ``auto`` 在没有 NVIDIA 设备时使用 NumPy 参考路径，因此本脚本可以在
开发机上验证协议；部署服务器可用 ``uv run --extra cuda --extra viz`` 并加上
``--require-cuda``，确保报告确实来自 CUDA。输出只写入被 Git 忽略的
``artifacts/cuda-backend`` 目录。
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import CudaComputeBackend, CudaUnavailable, compare_backend_arrays
from radarforge.plotting import _setup_font


def _measure(function, repeats: int):
    """返回中位墙钟时间及最后一次结果；CUDA 后端在函数内部同步下载。"""
    values = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        values.append(time.perf_counter() - start)
    return float(np.median(values)), result


def run(args):
    """生成相同输入，分别测量参考后端与 auto 实际后端。"""
    _setup_font()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    snapshots = rng.normal(size=(args.batches, args.elements, args.samples)) + 1j * rng.normal(
        size=(args.batches, args.elements, args.samples)
    )
    steering = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(args.scan, args.elements))).astype(
        np.complex128
    )
    fft_input = snapshots[0]

    reference = CudaComputeBackend("reference", precision="accurate")
    try:
        accelerated = CudaComputeBackend(
            "cuda" if args.require_cuda else "auto", precision=args.precision
        )
    except CudaUnavailable as exc:
        raise SystemExit(f"显式 CUDA 后端不可用：{exc}") from exc
    if args.require_cuda and not accelerated.accelerated:
        raise SystemExit("--require-cuda 要求实际路径为 cuda-cupy")

    timings = {}
    reference_cov_time, reference_cov = _measure(
        lambda: reference.batched_covariance(snapshots), args.repeats
    )
    accelerated_cov_time, accelerated_cov = _measure(
        lambda: accelerated.batched_covariance(snapshots), args.repeats
    )
    reference_spectrum_time, reference_spectrum = _measure(
        lambda: reference.batched_bartlett(reference_cov, steering), args.repeats
    )
    accelerated_spectrum_time, accelerated_spectrum = _measure(
        lambda: accelerated.batched_bartlett(accelerated_cov, steering), args.repeats
    )
    reference_fft_time, reference_fft = _measure(lambda: reference.fft(fft_input), args.repeats)
    accelerated_fft_time, accelerated_fft = _measure(
        lambda: accelerated.fft(fft_input), args.repeats
    )
    timings.update(
        {
            "covariance": {
                "reference_s": reference_cov_time,
                "accelerated_s": accelerated_cov_time,
            },
            "bartlett": {
                "reference_s": reference_spectrum_time,
                "accelerated_s": accelerated_spectrum_time,
            },
            "fft": {"reference_s": reference_fft_time, "accelerated_s": accelerated_fft_time},
        }
    )
    errors = {
        "covariance": compare_backend_arrays(reference_cov, accelerated_cov),
        "bartlett": compare_backend_arrays(reference_spectrum, accelerated_spectrum),
        "fft": compare_backend_arrays(reference_fft, accelerated_fft),
    }
    report = {
        "version": "cuda-matrix-benchmark-v1",
        "platform": platform.platform(),
        "parameters": {
            "seed": args.seed,
            "batches": args.batches,
            "elements": args.elements,
            "snapshots": args.samples,
            "scan_angles": args.scan,
            "repeats": args.repeats,
            "precision": args.precision,
            "shapes": {
                "snapshots": list(snapshots.shape),
                "covariance": list(reference_cov.shape),
                "steering": list(steering.shape),
                "bartlett": list(reference_spectrum.shape),
                "fft": list(reference_fft.shape),
            },
        },
        "backend": accelerated.report(),
        "timings": timings,
        "errors": errors,
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    labels = ["协方差", "Bartlett", "FFT"]
    x = np.arange(len(labels))
    reference_times = [
        timings[name]["reference_s"] * 1e3 for name in ("covariance", "bartlett", "fft")
    ]
    accelerated_times = [
        timings[name]["accelerated_s"] * 1e3 for name in ("covariance", "bartlett", "fft")
    ]
    axes[0, 0].bar(x - 0.18, reference_times, 0.36, label="NumPy 参考")
    axes[0, 0].bar(x + 0.18, accelerated_times, 0.36, label=accelerated.actual)
    axes[0, 0].set_xticks(x, labels)
    axes[0, 0].set_ylabel("中位时间 / ms")
    axes[0, 0].set_title("矩阵与 FFT 墙钟时间")
    axes[0, 0].legend()

    error_names = ["协方差", "Bartlett", "FFT"]
    phase_errors = [
        errors[name]["max_phase_error_rad"] for name in ("covariance", "bartlett", "fft")
    ]
    relative_errors = [
        errors[name]["max_relative_error"] for name in ("covariance", "bartlett", "fft")
    ]
    axes[0, 1].semilogy(error_names, np.maximum(phase_errors, 1e-18), "o-", label="最大相位误差")
    axes[0, 1].semilogy(
        error_names, np.maximum(relative_errors, 1e-18), "s-", label="最大相对幅度误差"
    )
    axes[0, 1].set_ylabel("误差（对数坐标）")
    axes[0, 1].set_title("相对 NumPy 参考的精度")
    axes[0, 1].legend()

    backend_timings = accelerated.report().get("timings", {})
    timing_names = ["上传", "计算", "下载"]
    timing_values = [
        backend_timings.get("upload_s", 0) * 1e3,
        backend_timings.get("compute_s", 0) * 1e3,
        backend_timings.get("download_s", 0) * 1e3,
    ]
    axes[1, 0].bar(timing_names, timing_values, color=("#4472c4", "#ed7d31", "#70ad47"))
    axes[1, 0].set_ylabel("累计时间 / ms")
    axes[1, 0].set_title("实际后端分阶段计时")

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.98,
        "数据形状\n"
        f"快拍 X: {tuple(snapshots.shape)} = (B,M,K)\n"
        f"协方差: {tuple(reference_cov.shape)} = (B,M,M)\n"
        f"导向矢量: {tuple(steering.shape)} = (Q,M)\n"
        f"Bartlett: {tuple(reference_spectrum.shape)} = (B,Q)\n"
        f"FFT: {tuple(reference_fft.shape)}\n\n"
        f"实际路径: {accelerated.actual}\n"
        f"精度策略: {args.precision}\n"
        "图中时间包含上传/下载；不要只看 GPU 内核。",
        va="top",
        fontsize=11,
    )
    fig.suptitle("RadarForge CUDA/CuPy 矩阵后端：精度与性能对照")
    figure_path = output / "cuda_matrix_benchmark.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"actual": accelerated.actual, "errors": errors}, ensure_ascii=False))
    print(report_path.resolve())


def main():
    """解析基准参数；所有输出进入 artifacts。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/cuda-backend"))
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--elements", type=int, default=16)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--scan", type=int, default=361)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--precision", choices=("accurate", "balanced"), default="balanced")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if any(
        getattr(args, name) <= 0 for name in ("batches", "elements", "samples", "scan", "repeats")
    ):
        parser.error("批量、阵元、快拍、扫描点和重复次数必须为正整数")
    run(args)


if __name__ == "__main__":
    main()
