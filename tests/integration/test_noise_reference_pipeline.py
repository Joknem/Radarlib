"""观测训练区贯穿处理器、源数、测角、标准回放和工作台诊断。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from tests.integration.test_source_count_pipeline import configured
from tests.integration.test_spatial_pipeline import observations

from radarforge import (
    MemorySource,
    NoiseReferenceUnavailable,
    RadarRun,
    RangeNoiseReference,
    RecordedSource,
    SampleCovariance,
    SnapshotSelector,
    SpatialAngleEstimator,
    TrainingScreen,
    save_recording,
    with_noise_covariance,
)
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.webapp import snapshot_view

TRAINING = (0, 3, 6, 9, 12, 15, 18, 21)


def observed(convention="receive"):
    block = observations(convention)
    rng = np.random.default_rng(78)
    background = 0.02 * np.eye(8) + 0.98 * np.ones((8, 8))
    innovations = rng.normal(size=block.data.shape) + 1j * rng.normal(size=block.data.shape)
    noise = 0.3 * np.einsum("ab,bpr->apr", np.linalg.cholesky(background), innovations)
    return replace(block, data=block.data + noise)


@pytest.mark.parametrize("method", ["music", "root_music", "esprit"])
@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_source_angle_replay_observation_invariants(method, convention, tmp_path):
    block = observed(convention)
    proc = configured(method).with_step("noise_reference", RangeNoiseReference(TRAINING))
    result = proc.process(block)
    plain = configured(method).process(block)
    np.testing.assert_array_equal(result.rdm.data, plain.rdm.data)
    np.testing.assert_array_equal(result.cfar.threshold_power, plain.cfar.threshold_power)
    for point, spectrum in zip(result.detections, result.angle_spectra, strict=True):
        assert spectrum.spatial_metadata["source_count"]["n_sources"] == 2
        assert point.azimuth_deg == pytest.approx(-20 if point.doppler_bin == 11 else 30, abs=0.5)
        reference = spectrum.spatial_metadata["covariance"]["noise_reference"]
        assert reference["metadata"]["guard_excluded_indices"] == [12]
        assert reference["metadata"]["sample_columns"] == 7 * 32
    save_recording(tmp_path / "input", [block], block_pulses=7)
    replay = next(
        RadarRun(
            RecordedSource(tmp_path / "input", block_pulses=11),
            proc,
            cpi_pulses=32,
            output=tmp_path / "run",
        ).iter_results()
    )
    assert result.detections == replay.detections
    info = snapshot_view(tmp_path / "run/cpi_000000", 11, 12, {})["spatial_metadata"]
    assert info["source_count"]["eigenvalue_unit"] == "noise_reference_ratio"
    assert info["covariance"]["noise_reference"]["metadata"]["origin"] == "observed_range_training"


def test_training_selection_mask_smoothing_and_rdm_scope():
    block = observed()
    validity = block.validity.copy()
    validity[0, 0, 3] = False
    block = replace(block, validity=validity)
    proc = (
        configured()
        .with_step("noise_reference", RangeNoiseReference(TRAINING, shrinkage=0.1))
        .with_step("covariance", SampleCovariance(smoothing_elements=6, forward_backward=True))
    )
    result = proc.process(block)
    reference = result.angle_spectra[0].spatial_metadata["covariance"]["noise_reference"]
    meta = reference["metadata"]
    assert meta["invalid_indices"] == [3] and meta["sample_columns"] == 6 * 32
    x = block.data[:, :, meta["range_indices"]].reshape(8, -1)
    full = x @ x.conj().T / x.shape[1]
    smooth = sum(full[i : i + 6, i : i + 6] for i in range(3)) / 3
    smooth = (smooth + smooth[::-1, ::-1].conj()) / 2
    expected = 0.9 * smooth + 0.1 * np.trace(smooth).real / 6 * np.eye(6)
    actual = np.array(reference["matrix_real"]) + 1j * np.array(reference["matrix_imag"])
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    # 相同 Doppler 格上的邻距训练必须取 RDM，而不是原始脉冲样本。
    cell = (
        configured()
        .with_step("snapshots", SnapshotSelector("rdm_cell"))
        .with_step("noise_reference", RangeNoiseReference(tuple(range(24)), shrinkage=0.01))
    )
    data = cell.process(observed())
    meta = data.angle_spectra[0].spatial_metadata["covariance"]["noise_reference"]["metadata"]
    assert meta["scope"] == "rdm_cell" and meta["sample_columns"] == 19


def test_training_errors_and_external_node_contract(tmp_path):
    with pytest.raises(ValueError):
        RangeNoiseReference(None)
    failed = (
        configured().with_step("noise_reference", RangeNoiseReference((12,))).process(observed())
    )
    assert len(failed.detections) == 2 and all(d.azimuth_deg is None for d in failed.detections)
    assert (
        failed.angle_spectra[0].spatial_metadata["covariance"]["noise_reference"]["status"]
        == "no_training_cells"
    )
    with pytest.raises(ValueError):
        configured().with_step("noise_reference", RangeNoiseReference((99,))).process(observed())
    calls = []

    def partly_available(cov, ctx):
        if ctx["doppler_bin"] == 11:
            raise NoiseReferenceUnavailable("no_training_cells", "本单元训练区不可用")
        return RangeNoiseReference(TRAINING).process(cov, None, ctx)

    partial = configured().with_step("noise_reference", partly_available).process(observed())
    by_bin = {p.doppler_bin: p for p in partial.detections}
    assert by_bin[11].azimuth_deg is None and by_bin[22].azimuth_deg == pytest.approx(30, abs=0.5)

    def external(cov, ctx):
        assert not {"scene", "targets", "signal", "noise"} & set(ctx)
        calls.append(ctx["range_bin"])
        return RangeNoiseReference(TRAINING).process(cov, None, ctx)

    proc = configured().with_step("noise_reference", external)
    block = observed()
    save_recording(tmp_path / "input", [block])
    a = next(RadarRun(MemorySource(block), proc, cpi_pulses=32).iter_results())
    b = next(RadarRun(RecordedSource(tmp_path / "input"), proc, cpi_pulses=32).iter_results())
    assert a.detections == b.detections and len(calls) == 4
    with pytest.raises(ValueError, match="保留原观测"):
        proc.with_step(
            "noise_reference",
            lambda c, ctx: with_noise_covariance(replace(c, matrix=2 * c.matrix), np.eye(8)),
        ).process(block)
    with pytest.raises(ValueError, match="节点契约"):
        proc.with_step("noise_reference", SpatialAngleEstimator()).session()


def test_config_and_resource_budget():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["plugins"] = {
        "noise_reference": {"kind": "range_noise_reference", "range_indices": [70, 80, 90, 100]}
    }
    run = build_run(cfg)
    assert "noise_reference" in run.processor.preflight()["spatial_steps"]
    proc = run.processor
    # 使用适合本测试数组的训练区；默认 Bartlett 的功率保持物理输入单位。
    proc = proc.with_step("noise_reference", RangeNoiseReference(tuple(range(24))))
    budget = RadarRun(
        MemorySource(observed()), proc, cpi_pulses=32, memory_budget_bytes=64 * 1024**2
    )
    assert budget.run().cpi_count == 1
    json.dumps(proc.describe())


@pytest.mark.parametrize("policy", ["reject", "trim"])
@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_screening_contamination_retains_detection_and_replay(policy, convention, tmp_path):
    block = observed(convention)
    values = block.data.copy()
    values[:, :, 6] += 100 * np.exp(0.6j * np.arange(8))[:, None]
    block = replace(block, data=values)
    reference = RangeNoiseReference(TRAINING, screening=TrainingScreen(policy))
    proc = configured().with_step("noise_reference", reference)
    result = proc.process(block)
    plain = configured().process(block)
    np.testing.assert_array_equal(result.rdm.data, plain.rdm.data)
    np.testing.assert_array_equal(result.cfar.threshold_power, plain.cfar.threshold_power)
    assert len(result.detections) == len(plain.detections) == 2
    metadata = result.angle_spectra[0].spatial_metadata["covariance"]["noise_reference"]
    screening = metadata["metadata"]["screening"]
    assert screening["rejected_indices"] == [6]
    if policy == "reject":
        assert metadata["status"] == "inconsistent_training"
        assert all(p.azimuth_deg is None for p in result.detections)
    else:
        assert screening["status"] == "trimmed"
        assert metadata["metadata"]["sample_columns"] == 6 * 32
        # 独立从实际保留区域求矩阵，检查被剔除区域没有残留到参考均值。
        x = values[:, :, metadata["metadata"]["range_indices"]].reshape(8, -1)
        expected = x @ x.conj().T / x.shape[1]
        actual = np.array(metadata["matrix_real"]) + 1j * np.array(metadata["matrix_imag"])
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        for d in result.detections:
            assert d.azimuth_deg == pytest.approx(-20 if d.doppler_bin == 11 else 30, abs=0.5)
    save_recording(tmp_path / "input", [block], block_pulses=7)
    replay = next(
        RadarRun(
            RecordedSource(tmp_path / "input", block_pulses=11),
            proc,
            cpi_pulses=32,
            output=tmp_path / "run",
        ).iter_results()
    )
    assert replay.detections == result.detections
    info = snapshot_view(tmp_path / "run/cpi_000000", 11, 12, {})["spatial_metadata"]
    assert info["covariance"]["noise_reference"]["metadata"]["screening"] == screening
    json.dumps(info, allow_nan=False)


def test_screening_toml_equivalent_config_and_resource_cost():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["plugins"] = {
        "noise_reference": {
            "kind": "range_noise_reference",
            "range_indices": list(TRAINING),
            "screening": {"policy": "trim"},
        }
    }
    reference = build_run(cfg).processor.steps["noise_reference"]
    assert isinstance(reference.screening, TrainingScreen)
    proc = build_run(cfg).processor
    screened = RadarRun(
        MemorySource(observed()), proc, cpi_pulses=32, memory_budget_bytes=64 * 1024**2
    ).resource_preflight()
    plain = RadarRun(
        MemorySource(observed()),
        proc.with_step("noise_reference", RangeNoiseReference(TRAINING)),
        cpi_pulses=32,
        memory_budget_bytes=64 * 1024**2,
    ).resource_preflight()
    assert screened["estimated_peak_working_bytes"] > plain["estimated_peak_working_bytes"]
