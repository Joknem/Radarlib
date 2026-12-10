"""相同输入下的幅相、线程顺序和远距离微位移验收。"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from radarforge import FMCWRadar, PointTarget, PulsedLFMRadar, Scene, SNRNoise, UniformLinearArray
from radarforge.backends import EchoBackend
from radarforge.noise import indexed_complex_noise


def test_indexed_named_noise_is_partition_invariant():
    """分块后同一绝对样本具有相同噪声，具名流之间独立。"""
    full = indexed_complex_noise((2, 32, 60), 2, 39)
    split = np.concatenate(
        [
            indexed_complex_noise((2, n, 60), 2, 39, pulse_start=start)
            for start, n in [(0, 3), (3, 17), (20, 12)]
        ],
        axis=1,
    )
    np.testing.assert_array_equal(full, split)
    assert not np.array_equal(full, indexed_complex_noise(full.shape, 2, 39, stream="another"))
    assert abs(np.mean(abs(full) ** 2) / 2 - 1) < 0.06


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_native_frontend_matches_reference(mode):
    """PD/FMCW、多通道和同一噪声输入下，实际观测及 RDM 对照。"""
    pytest.importorskip("radarforge_native")
    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160, rx_array=array)
        if mode == "pd"
        else FMCWRadar(10e9, 30e6, 30e-6, 50e-6, 32, 2e6, array)
    )
    scene = Scene([PointTarget(300, 6, azimuth_deg=20), PointTarget(650, -10, azimuth_deg=-35)])
    kwargs = {
        "noise": SNRNoise(snr_db=3, reference="fixed", reference_power=1, power_unit="normalized"),
        "noise_seed": 39,
    }
    a, b = radar.simulate(scene, **kwargs), radar.simulate(scene, backend="cpu", **kwargs)
    assert b.backend == "rust-rayon"
    np.testing.assert_array_equal(
        a.components["rx_baseband"].noise, b.components["rx_baseband"].noise
    )
    np.testing.assert_allclose(a.rx_baseband, b.rx_baseband, atol=1e-12)
    np.testing.assert_allclose(a.rdm.data, b.rdm.data, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("backend,tolerance", [("cpu", 1e-6), ("wgpu", 1e-3)])
def test_100km_1mm_differential_phase(backend, tolerance):
    """10 GHz / 100 km / 1 mm，相位差与解析双程路径之差满足门槛。"""
    if backend == "cpu":
        pytest.importorskip("radarforge_native")
    elif os.environ.get("RADARFORGE_TEST_GPU") != "1":
        pytest.skip("设置 RADARFORGE_TEST_GPU=1 执行真实设备专项验收")
    ranges = np.array([100000.0, 100000.001])
    phase = -4 * np.pi * 10e9 * ranges / 299792458
    b = EchoBackend(backend, precision="balanced" if backend == "wgpu" else "accurate")
    output = b.accumulate(np.ones((1, 2), complex), phase[None])
    expected = -4 * np.pi * 10e9 * 0.001 / 299792458
    error = np.angle(output[1] * output[0].conjugate() * np.exp(-1j * expected))
    assert abs(error) < tolerance
    if backend == "cpu":
        serial = EchoBackend("cpu", parallel=False).accumulate(
            np.ones((1, 2), complex), phase[None]
        )
        np.testing.assert_array_equal(output, serial)


def test_auto_balanced_runtime_gpu_failure_prefers_rust(monkeypatch):
    """GPU 已选中但运行时失败时，auto 应继续尝试 Rust 并报告真实路径。"""
    import radarforge.backends as backend_module

    monkeypatch.setattr(EchoBackend, "_initialize_gpu", lambda self: None)
    fake_native = SimpleNamespace(
        accumulate=lambda envelopes, phases, parallel: np.sum(
            envelopes * np.exp(1j * phases), axis=0
        )
    )
    monkeypatch.setattr(
        backend_module.importlib,
        "import_module",
        lambda name: fake_native if name == "radarforge_native" else None,
    )
    backend = EchoBackend("auto", precision="balanced", parallel=True)
    assert backend.actual == "wgpu-hybrid"
    monkeypatch.setattr(
        backend, "_gpu_accumulate", lambda *_: (_ for _ in ()).throw(RuntimeError("device lost"))
    )

    envelopes = np.array([[1 + 2j, 2 - 1j], [0.5 - 1j, -1 + 0.25j]])
    phases = np.array([[0.1, -0.3], [0.4, 0.2]])
    actual = backend.accumulate(envelopes, phases)
    expected = np.sum(envelopes * np.exp(1j * phases), axis=0)
    np.testing.assert_allclose(actual, expected)
    assert backend.actual == "rust-rayon"
    assert any("wgpu runtime" in item for item in backend.fallbacks)


def test_auto_balanced_runtime_gpu_failure_falls_back_to_numpy(monkeypatch):
    """没有 Rust 扩展时，GPU 运行时故障才降到 NumPy 参考路径。"""
    import radarforge.backends as backend_module

    monkeypatch.setattr(EchoBackend, "_initialize_gpu", lambda self: None)

    def missing(name):
        if name == "radarforge_native":
            raise ImportError("native extension missing")
        raise ImportError(name)

    monkeypatch.setattr(backend_module.importlib, "import_module", missing)
    backend = EchoBackend("auto", precision="balanced")
    monkeypatch.setattr(
        backend, "_gpu_accumulate", lambda *_: (_ for _ in ()).throw(RuntimeError("device lost"))
    )

    envelopes = np.array([[1 + 0j, 2 + 0j]])
    phases = np.array([[0.0, np.pi / 2]])
    actual = backend.accumulate(envelopes, phases)
    np.testing.assert_allclose(actual, np.sum(envelopes * np.exp(1j * phases), axis=0))
    assert backend.actual == "numpy-reference"
    assert any("rust fallback" in item for item in backend.fallbacks)
