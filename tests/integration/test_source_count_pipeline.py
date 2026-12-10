"""自动源数贯穿测角、关联、文件回放和用户插件，保持真实观测不变。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from tests.integration.test_spatial_pipeline import observations, processor

from radarforge import (
    AngleDopplerAssociator,
    MemorySource,
    RadarProcessor,
    RadarRun,
    RecordedSource,
    SnapshotSelector,
    SourceCountEstimator,
    SpatialAngleEstimator,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.webapp import snapshot_view


def configured(algorithm="music"):
    return (
        processor()
        .with_step("snapshots", SnapshotSelector("range_pulses"))
        .with_step("source_count", SourceCountEstimator())
        .with_step("angle", SpatialAngleEstimator(algorithm, "auto"))
        .with_step("association", AngleDopplerAssociator())
    )


def observed(convention="receive"):
    block = observations(convention)
    rng = np.random.default_rng(26)
    noise = 0.03 * (rng.normal(size=block.data.shape) + 1j * rng.normal(size=block.data.shape))
    return replace(block, data=block.data + noise)


@pytest.mark.parametrize("algorithm", ["music", "root_music", "esprit", "mvdr"])
@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_unknown_source_count_estimates_angles_and_associations(algorithm, convention):
    block = observed(convention)
    result = configured(algorithm).process(block)
    for d, a in zip(result.detections, result.angle_spectra, strict=True):
        assert d.azimuth_deg == pytest.approx(-20 if d.doppler_bin == 11 else 30, abs=0.5)
        assert a.spatial_metadata["source_count"]["n_sources"] == 2
        assert a.spatial_metadata["source_count"]["n_samples"] == 32
    explicit = configured(algorithm).steps.copy()
    del explicit["source_count"]
    explicit["angle"] = SpatialAngleEstimator(algorithm, 2)
    fixed = RadarProcessor(configured().config, explicit).process(block)
    np.testing.assert_array_equal(fixed.rdm.data, result.rdm.data)
    np.testing.assert_array_equal(fixed.cfar.threshold_power, result.cfar.threshold_power)


def test_zero_and_unavailable_keep_detections_without_fabricated_angles():
    block = observations()
    data = np.zeros_like(block.data)
    data[:, :, 12] = np.exp(2j * np.pi * np.arange(8)[:, None] * np.arange(32) / 32)
    for candidate, count, status in [
        (replace(block, data=data), 0, "estimated"),
        (block, None, "singular_covariance"),
    ]:
        result = configured().process(candidate)
        assert len(result.detections) == 2
        for d, a in zip(result.detections, result.angle_spectra, strict=True):
            assert d.azimuth_deg is None and d.azimuth_candidates_deg == ()
            assert d.association_status == "no_candidates"
            assert a.spatial_metadata["source_count"]["n_sources"] == count
            assert a.spatial_metadata["source_count"]["status"] == status
    cell = configured().with_step("snapshots", SnapshotSelector("rdm_cell")).process(observed())
    assert (
        cell.angle_spectra[0].spatial_metadata["source_count"]["status"] == "insufficient_snapshots"
    )


def test_external_source_count_same_replay_and_inspection(tmp_path):
    calls = []

    def estimate(cov, context):
        assert not {"targets", "scene", "noise", "signal"} & set(context)
        calls.append(context["range_bin"])
        return SourceCountEstimator().process(cov, None, context)

    proc = configured().with_step("source_count", estimate)
    block = observed()
    save_recording(tmp_path / "input", [block])
    direct = next(RadarRun(MemorySource(block, block_pulses=7), proc, cpi_pulses=32).iter_results())
    replay = next(
        RadarRun(
            RecordedSource(tmp_path / "input", block_pulses=11),
            proc,
            cpi_pulses=32,
            output=tmp_path / "run",
        ).iter_results()
    )
    assert direct.detections == replay.detections and len(calls) == 4
    root = tmp_path / "run/cpi_000000"
    info = snapshot_view(root, 11, 12, {})["spatial_metadata"]["source_count"]
    assert info["n_sources"] == 2 and len(info["scores"]) == 8
    saved = json.loads((root / "result.json").read_text())
    assert saved["angle_spectra"][0]["spatial_metadata"]["source_count"]["n_sources"] == 2
    with pytest.raises(ValueError, match="样本数或孔径"):
        configured().with_step(
            "source_count", lambda c, ctx: replace(estimate(c, ctx), n_samples=64)
        ).process(block)


def test_auto_config_contract_and_budget():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["plugins"] = {
        "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
        "source_count": {"kind": "source_count"},
        "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": "auto"},
    }
    run = build_run(cfg)
    assert "source_count" in run.processor.preflight()["spatial_steps"]
    for proc in [
        processor().with_step("source_count", SourceCountEstimator()),
        processor().with_step("angle", SpatialAngleEstimator("music", "auto")),
    ]:
        with pytest.raises(ValueError, match="必须同时配置"):
            proc.session()
    wrong = configured().with_step("source_count", SnapshotSelector())
    with pytest.raises(ValueError, match="节点契约"):
        wrong.session()
    for node, message in [
        (SourceCountEstimator(max_sources=8), "有效阵元数"),
        (SourceCountEstimator(sample_count=33), "原始快拍数"),
    ]:
        with pytest.raises(ValueError, match=message):
            configured().with_step("source_count", node).preflight(observed())
    proc = run.processor
    budget = RadarRun(
        MemorySource(observed()), proc, cpi_pulses=32, memory_budget_bytes=64 * 1024**2
    )
    assert budget.run().cpi_count == 1
    assert "source_count" not in RadarProcessor().describe()["spatial_steps"]
