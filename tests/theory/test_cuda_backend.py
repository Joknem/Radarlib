"""CuPy/CUDA 矩阵后端的协议、精度和自动回退验收。"""

import os

import numpy as np
import pytest

from radarforge import (
    CudaComputeBackend,
    CudaUnavailable,
    UniformLinearArray,
    angle_from_covariance,
    compare_backend_arrays,
    estimate_covariance,
)
from radarforge.pipeline import ProcessorConfig


def _snapshots(seed=7, *, batches=3, elements=4, samples=32):
    """构造确定性的复数空间快拍，避免测试依赖仿真目标数量。"""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(batches, elements, samples)) + 1j * rng.normal(
        size=(batches, elements, samples)
    )


def test_reference_backend_matrix_shapes_and_values():
    """CPU 参考后端验证协方差、Bartlett 和 FFT 的 shape 与公式。"""
    snapshots = _snapshots()
    backend = CudaComputeBackend("reference", precision="accurate")
    covariance, loading = backend.covariance(snapshots[0], diagonal_loading=0.02)
    expected = snapshots[0] @ snapshots[0].conj().T / snapshots.shape[-1]
    expected_loading = 0.02 * np.trace(expected).real / snapshots.shape[1]
    np.testing.assert_allclose(covariance, expected + expected_loading * np.eye(4))
    assert loading == pytest.approx(expected_loading)

    batched = backend.batched_covariance(snapshots)
    np.testing.assert_allclose(
        batched,
        np.einsum("bmk,bnk->bmn", snapshots, snapshots.conj()) / snapshots.shape[-1],
    )
    steering = np.exp(1j * np.linspace(-0.8, 0.8, 11)[:, None] * np.arange(4)[None, :])
    spectrum = backend.batched_bartlett(batched, steering)
    expected_spectrum = np.einsum("qm,bmn,qn->bq", steering.conj(), batched, steering).real
    np.testing.assert_allclose(spectrum, expected_spectrum)
    np.testing.assert_allclose(backend.fft(snapshots[0]), np.fft.fft(snapshots[0], axis=-1))

    report = backend.report()
    assert report["actual"] == "numpy-reference"
    assert "timings" in report
    assert compare_backend_arrays(spectrum, expected_spectrum)["max_abs_error"] < 1e-12


def test_auto_backend_reports_actual_path_without_requiring_gpu():
    """auto 在无 CUDA 主机上也必须给出可序列化的实际路径和原因。"""
    backend = CudaComputeBackend("auto", precision="balanced")
    report = backend.report()
    assert report["actual"] in {"cuda-cupy", "numpy-reference"}
    assert isinstance(report["fallbacks"], list)
    assert report["precision"] == "balanced"
    assert "timings" in report


def test_explicit_cuda_is_strict_or_real_device_is_exercised():
    """显式 CUDA 不静默回退；真实设备专项由环境变量开启。"""
    if os.environ.get("RADARFORGE_TEST_CUDA") != "1":
        try:
            CudaComputeBackend("cuda")
        except CudaUnavailable:
            return
        pytest.skip("检测到 CUDA 设备；设置 RADARFORGE_TEST_CUDA=1 执行专项精度验收")
    backend = CudaComputeBackend("cuda", precision="balanced")
    assert backend.actual == "cuda-cupy"
    reference = CudaComputeBackend("reference", precision="accurate")
    snapshots = _snapshots(batches=1, elements=6, samples=64)
    got = backend.batched_covariance(snapshots)[0]
    expected = reference.batched_covariance(snapshots)[0]
    errors = compare_backend_arrays(expected, got)
    assert errors["max_relative_error"] < 5e-4
    assert errors["max_phase_error_rad"] < 5e-4


def test_matrix_backend_is_used_by_spatial_angle_and_keeps_protocol():
    """处理器外部可注入矩阵后端，角度结果仍使用 NumPy 结果协议。"""
    array = UniformLinearArray(4, 299792458 / (2 * 10e9))
    angles = np.linspace(-60, 60, 121)
    steering = array.steering_vector(18.0, 10e9)
    samples = steering[:, None] * np.exp(1j * np.linspace(0, 1.2, 32))[None, :]
    covariance = estimate_covariance(
        samples, diagonal_loading=1e-3, backend=CudaComputeBackend("reference")
    )
    result = angle_from_covariance(
        covariance,
        array,
        10e9,
        angles,
        algorithm="bartlett",
        backend=CudaComputeBackend("reference"),
    )
    assert result.power.shape == angles.shape
    assert result.spatial_metadata["compute_backend"]["actual"] == "numpy-reference"
    assert result.estimated_angles_deg is None


@pytest.mark.parametrize("backend", ["reference", "cpu", "cuda"])
def test_processor_config_accepts_matrix_backend(backend):
    """配置对象只校验名称，不在构造阶段偷偷初始化设备。"""
    config = ProcessorConfig(matrix_backend=backend)
    assert config.matrix_backend == backend
