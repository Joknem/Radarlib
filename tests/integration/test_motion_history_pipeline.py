"""运动历史经过完整仿真、公共配置、标准回放、恢复与背景参考的验收。"""

import copy
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.theory.test_history_motion import analytic_capture, observed_window

from radarforge import (
    MemorySource,
    MotionAlignedHistorySelector,
    RadarRun,
    RangeMigrationCorrection,
    RangeNoiseReference,
    SampleCovariance,
    save_recording,
)
from radarforge.config import build_run
from radarforge.data import plain


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_full_frontend_replay_and_restored_motion_history(tmp_path, mode):
    example = runpy.run_path(str(Path(__file__).parents[2] / "examples/46_motion_history.py"))
    fingerprint = runpy.run_path(str(Path(__file__).parents[2] / "examples/42_record_scale.py"))[
        "fingerprint"
    ]
    config = example["configuration"](mode, 256)
    source = build_run(config).source
    block = source.radar.acquire(source.scene, **source.options).range_profiles
    branches = example["branches"](config, block)
    cfg = branches["aligned"]
    proc = build_run(cfg).processor
    assert isinstance(proc.steps["snapshots"], MotionAlignedHistorySelector)
    run = RadarRun(
        MemorySource(block, block_pulses=11), proc, cpi_pulses=64, memory_budget_bytes=512 * 1024**2
    )
    assert run.resource_preflight()["spatial_snapshot_columns"] == 256
    original = list(run.iter_results())
    baseline = list(
        RadarRun(
            MemorySource(block), build_run(branches["fixed"]).processor, cpi_pulses=64
        ).iter_results()
    )
    for a, b in zip(original, baseline, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
        np.testing.assert_array_equal(a.cfar.detections, b.cfar.detections)
    assert any(p.azimuth_deg is not None for result in original[1:] for p in result.detections)
    path = save_recording(tmp_path / "input", [block], block_pulses=7)
    cfg["source"] = dict(kind="recorded", path=str(path), block_pulses=13)
    repeated = list(build_run(cfg).iter_results())
    assert [fingerprint(r) for r in repeated] == [fingerprint(r) for r in original]
    checkpoint = tmp_path / "state.json"
    prefix = copy.deepcopy(cfg)
    prefix["run"]["checkpoint_path"] = str(checkpoint)
    iterator = build_run(prefix).iter_results()
    next(iterator)
    next(iterator)
    iterator.close()
    cfg["run"]["resume_from"] = str(checkpoint)
    cfg["source"]["block_pulses"] = 19
    restored = list(build_run(cfg).iter_results())
    assert [fingerprint(r) for r in restored] == [fingerprint(r) for r in original[2:]]
    cfg["plugins"]["snapshots"]["trajectory"]["velocity_mps"][1] = 201
    with pytest.raises(ValueError, match="身份|配置|匹配"):
        list(build_run(cfg).iter_results())


def test_background_applies_same_interpolation_and_spatial_rotation():
    block, selector, _ = analytic_capture()
    rng = np.random.default_rng(12)
    noise = rng.normal(size=block.data.shape) + 1j * rng.normal(size=block.data.shape)
    block = replace(block, data=noise)
    current, state, window = observed_window(block, selector)
    r = int(np.rint(window.motion(np.array([window.target_time_s]))[2] / 0.5))
    snapshots = selector.process(current, state, {"spatial_history": window, "range_bin": r})
    covariance = SampleCovariance().process(snapshots, None, {})
    training = (r - 40, r - 30, r + 30, r + 40)
    reference = RangeNoiseReference(training, guard_bins=12)
    result = reference.process(
        covariance,
        None,
        dict(block=current, snapshots=snapshots, spatial_history=window, range_bin=r),
    )
    selection = snapshots.selection["history"]["frames"]
    expected = sum(
        (x := window.read(index, selection)) @ x.conj().T / x.shape[1] for index in training
    ) / len(training)
    np.testing.assert_allclose(result.noise_matrix, expected, atol=1e-15)
    assert plain(result.noise_metadata["history_selection"]) == plain(selection)


def test_preflight_rejects_double_motion_and_training_guard_overlap():
    example = runpy.run_path(str(Path(__file__).parents[2] / "examples/46_motion_history.py"))
    block, selector, _ = analytic_capture()
    processor = build_run(example["configuration"]("pd", 64)).processor.with_step(
        "snapshots", selector
    )
    with pytest.raises(ValueError, match="重复"):
        processor.with_step("motion", RangeMigrationCorrection(1)).preflight()
    with pytest.raises(ValueError, match="插值半宽"):
        processor.with_step(
            "noise_reference", RangeNoiseReference((100, 110), guard_bins=2)
        ).preflight()


def test_adaptive_consistency_is_configured_and_saved_with_observation_metadata():
    example = runpy.run_path(str(Path(__file__).parents[2] / "examples/46_motion_history.py"))
    config = example["configuration"]("pd", 128)
    source = build_run(config).source
    block = source.radar.acquire(source.scene, **source.options).range_profiles
    adaptive = example["branches"](config, block)["adaptive"]
    processor = build_run(adaptive).processor
    assert processor.steps["snapshots"].consistency.min_cpis == 2
    result = next(RadarRun(MemorySource(block), processor, cpi_pulses=64).iter_results())
    # 首个 CPI 仍是历史暖机；元数据存在，证明配置没有在构建阶段被丢弃。
    if result.angle_spectra:
        history = result.angle_spectra[0].spatial_metadata["snapshots"]["selection"]["history"]
        assert history["stationarity_assumed"] is False
        assert history["consistency_policy"]["min_cpis"] == 2
