"""跨 CPI 空间历史的观测、时间、恢复、无检测帧和来源等价验收。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from tests.integration.test_spatial_pipeline import observations, processor, selected_cells

from radarforge import (
    AngleDopplerAssociator,
    HistorySnapshotSelector,
    MemorySource,
    RadarRun,
    RangeNoiseReference,
    RecordedSource,
    SourceCountEstimator,
    SpatialAngleEstimator,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.data import plain
from radarforge.results import CFARResult
from radarforge.webapp import snapshot_view


def capture(convention="receive", frames=5):
    """整周期慢时间音调相位连续；每个采集样本有独立可复现噪声。"""
    block = observations(convention)
    data = np.tile(block.data, (1, frames, 1))
    rng = np.random.default_rng(101)
    data += 0.03 * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    return replace(
        block,
        data=data,
        pulse_times_s=np.arange(32 * frames) * 1e-3,
        validity=np.ones(data.shape, bool),
    )


def configured(mode="range_pulses", **kwargs):
    """保留两个检测单元，独立检查空间历史，不改变检测理论。"""
    return (
        processor()
        .with_step(
            "snapshots",
            HistorySnapshotSelector(
                mode=mode,
                range_indices=tuple(range(24)),
                history_cpis=3,
                max_age_s=1,
                doppler_radius=1 if mode == "rdm_neighborhood" else 0,
                **kwargs,
            ),
        )
        .with_step("angle", SpatialAngleEstimator("music", 2 if mode == "range_pulses" else 1))
        .with_step("association", AngleDopplerAssociator())
    )


@pytest.mark.parametrize("mode", ["range_pulses", "rdm_cell", "rdm_neighborhood"])
@pytest.mark.parametrize("convention", ["receive", "conjugated"])
def test_history_columns_once_per_cpi_and_observed_covariance(mode, convention):
    block = capture(convention)
    proc = configured(mode)
    results = list(
        RadarRun(MemorySource(block, block_pulses=7), proc, cpi_pulses=32).iter_results()
    )
    plain_results = list(RadarRun(MemorySource(block), processor(), cpi_pulses=32).iter_results())
    assert all(p.azimuth_deg is None for p in results[0].detections)
    for i, result in enumerate(results):
        np.testing.assert_array_equal(result.rdm.data, plain_results[i].rdm.data)
        if i == 0:
            assert (
                result.angle_spectra[0].spatial_metadata["snapshots"]["status"] == "history_warmup"
            )
            continue
        for point, spectrum in zip(result.detections, result.angle_spectra, strict=True):
            selection = spectrum.spatial_metadata["snapshots"]
            history = selection["selection"]["history"]
            assert history["used_cpis"] == min(i + 1, 3)
            assert [f["frame_id"] for f in history["frames"]] == list(range(max(0, i - 2), i + 1))
            assert selection["doppler_associated"] is False
            n = 32 if mode == "range_pulses" else 3 if mode == "rdm_neighborhood" else 1
            assert selection["shape"] == [8, min(i + 1, 3) * n]
            x = []
            for frame in history["frames"]:
                j = frame["frame_id"]
                cols = list(frame["column_indices"])
                x.append(
                    (
                        block.data[:, 32 * j : 32 * (j + 1), 12]
                        if mode == "range_pulses"
                        else results[j].rdm.data[:, :, 12]
                    )[:, cols]
                )
            x = np.concatenate(x, axis=1)
            expected = x @ x.conj().T / x.shape[1]
            np.testing.assert_allclose(
                spectrum.spatial_metadata["covariance"]["eigenvalues"],
                np.linalg.eigvalsh(expected),
                atol=1e-11,
            )
            assert point.azimuth_deg == pytest.approx(
                -20 if point.doppler_bin == 11 else 30, abs=0.5
            )


def test_no_detection_frame_still_collects_and_repeated_input_rejected():
    def delayed(data, context):
        if context["block"].pulse_times_s[0] == 0:
            return CFARResult(np.zeros(data.shape, bool), np.ones(data.shape))
        return selected_cells(data, context)

    block = capture(frames=3)
    proc = configured().with_step("detector", delayed)
    values = list(RadarRun(MemorySource(block), proc, cpi_pulses=32).iter_results())
    assert not values[0].detections
    assert values[1].angle_spectra[0].n_snapshots == 64
    session = proc.session()
    try:
        proc.process(block.slice_pulses(0, 32), session=session)
        with pytest.raises(ValueError, match="重复或倒退"):
            proc.process(block.slice_pulses(0, 32), session=session)
    finally:
        session.close()


def test_history_checkpoint_and_transport_replay(tmp_path):
    block = capture()
    proc = configured()
    expected = list(
        RadarRun(MemorySource(block, block_pulses=11), proc, cpi_pulses=32).iter_results()
    )
    path = save_recording(tmp_path / "input", [block], block_pulses=7)
    checkpoint = tmp_path / "checkpoint.json"
    first = RadarRun(
        RecordedSource(path, block_pulses=5), proc, cpi_pulses=32, checkpoint_path=checkpoint
    )
    it = first.iter_results()
    next(it)
    next(it)
    it.close()
    resumed = list(
        RadarRun(
            RecordedSource(path, block_pulses=13),
            proc,
            cpi_pulses=32,
            resume_from=checkpoint,
            output=tmp_path / "resume",
        ).iter_results()
    )
    for a, b in zip(expected[2:], resumed, strict=True):
        assert a.detections == b.detections
        assert plain(a.angle_spectra[0].spatial_metadata) == plain(
            b.angle_spectra[0].spatial_metadata
        )
    info = snapshot_view(tmp_path / "resume/cpi_000002", 11, 12, {})["spatial_metadata"]
    assert info["snapshots"]["selection"]["history"]["used_cpis"] == 3
    fresh = next(RadarRun(MemorySource(block), proc, cpi_pulses=32).iter_results())
    assert fresh.angle_spectra[0].snapshot_scope == "history_unavailable"


def test_background_uses_exact_history_frames_and_columns():
    block = capture(frames=3)
    proc = (
        configured()
        .with_step("source_count", SourceCountEstimator())
        .with_step("angle", SpatialAngleEstimator("music", "auto"))
        .with_step("noise_reference", RangeNoiseReference((0, 3, 6, 9, 15, 18, 21)))
    )
    results = list(RadarRun(MemorySource(block), proc, cpi_pulses=32).iter_results())
    spec = results[-1].angle_spectra[0]
    meta = spec.spatial_metadata["covariance"]["noise_reference"]
    x = block.data[:, :, list(meta["metadata"]["range_indices"])].reshape(8, -1)
    actual = np.array(meta["matrix_real"]) + 1j * np.array(meta["matrix_imag"])
    np.testing.assert_allclose(actual, x @ x.conj().T / x.shape[1], atol=1e-14)
    assert meta["metadata"]["sample_columns"] == 7 * 96
    assert len(meta["metadata"]["history_selection"]) == 3
    assert spec.spatial_metadata["source_count"]["n_sources"] == 2
    assert (
        "historical_stationarity_requires_validation"
        in spec.spatial_metadata["source_count"]["warnings"]
    )


def test_age_gap_metadata_invalid_history_and_roi_boundaries():
    block = capture(frames=3)
    proc = configured()
    session = proc.session()
    try:
        a = block.slice_pulses(0, 32)
        valid = a.validity.copy()
        valid[1, 0, 12] = False
        proc.process(replace(a, validity=valid), session=session)
        b = proc.process(block.slice_pulses(32, 64), session=session)
        info = b.angle_spectra[0].spatial_metadata["snapshots"]
        assert info["status"] == "history_warmup"
        assert list(info["selection"]["history"]["invalid_frame_ids"]) == [0]
        c = proc.process(
            replace(block.slice_pulses(64, 96), calibration={"iq_unit": "normalized", "epoch": 2}),
            session=session,
        )
        assert "metadata_changed" in str(c.quality_flags)
    finally:
        session.close()
    for max_age, shift, transition in [(0.01, 0, "continuous"), (1, 1, "time_gap")]:
        selector = replace(configured().steps["snapshots"], max_age_s=max_age)
        proc = configured().with_step("snapshots", selector)
        session = proc.session()
        try:
            proc.process(block.slice_pulses(0, 32), session=session)
            b = block.slice_pulses(32, 64)
            b = replace(b, pulse_times_s=b.pulse_times_s + shift)
            result = proc.process(b, session=session)
            meta = result.angle_spectra[0].spatial_metadata["snapshots"]["selection"]["history"]
            assert meta["retained_cpis"] == 1 and meta["transition"] == transition
        finally:
            session.close()
    outside = configured().with_step("snapshots", HistorySnapshotSelector(range_indices=(0, 1, 2)))
    result = outside.process(block.slice_pulses(0, 32))
    assert result.angle_spectra[0].spatial_metadata["snapshots"]["status"] == "outside_history_roi"


def test_history_configuration_resources_and_bad_checkpoint():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["plugins"] = {"snapshots": {"kind": "history_snapshots", "range_indices": list(range(24))}}
    run = build_run(cfg)
    assert run.processor.steps["snapshots"].history_cpis == 4
    base = RadarRun(
        MemorySource(capture()), run.processor, cpi_pulses=32, memory_budget_bytes=64 * 1024**2
    )
    plan = base.resource_preflight()
    assert plan["spatial_snapshot_columns"] == 128
    assert base.run().cpi_count == 5
    with pytest.raises(ValueError, match="ROI"):
        configured().with_step("noise_reference", RangeNoiseReference((25,))).preflight()
    selector = configured().steps["snapshots"]
    state = selector.prepare({})
    assert selector.restore(json.loads(json.dumps(selector.snapshot(state)))) == state
    with pytest.raises(ValueError):
        selector.restore({"version": 99, "frames": []})
    session = configured().session()
    try:
        saved = session.snapshot()
        saved["states"] = {}
        with pytest.raises(ValueError, match="有状态节点"):
            session.restore(saved)
    finally:
        session.close()


def test_external_history_observer_uses_same_protocol_without_source_branch(tmp_path):
    delegate = configured().steps["snapshots"]

    class ExternalHistory:
        def describe(self):
            return {**delegate.describe(), "implementation": "user:ObservedHistory"}

        def prepare(self, context):
            return delegate.prepare(context)

        def observe(self, value, state, context):
            assert not {"scene", "targets", "noise", "signal"} & set(context)
            return delegate.observe(value, state, context)

        def process(self, value, state, context):
            return delegate.process(value, state, context)

        def finish(self, state, context):
            delegate.finish(state, context)

        def snapshot(self, state):
            return delegate.snapshot(state)

        def restore(self, saved):
            return delegate.restore(saved)

    block = capture(frames=3)
    proc = configured().with_step("snapshots", ExternalHistory())
    a = list(RadarRun(MemorySource(block), proc, cpi_pulses=32).iter_results())
    path = save_recording(tmp_path / "data", [block])
    b = list(RadarRun(RecordedSource(path), proc, cpi_pulses=32).iter_results())
    assert [p.detections for p in a] == [p.detections for p in b]
    error = configured().with_step("snapshots", replace(delegate, discontinuity="error"))
    session = error.session()
    try:
        error.process(block.slice_pulses(0, 32), session=session)
        changed = replace(block.slice_pulses(32, 64), pulse_times_s=block.pulse_times_s[32:64] + 1)
        with pytest.raises(ValueError, match="不连续"):
            error.process(changed, session=session)
    finally:
        session.close()
