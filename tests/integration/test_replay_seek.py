"""任意脉冲读取、CPI 定位和有状态处理的顺序等价性及完整性边界。"""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.integration.test_direct_checkpoint import assert_equal
from tests.integration.test_spatial_history import capture, configured
from tests.integration.test_spatial_pipeline import processor

from radarforge import (
    MTI,
    EndOfStream,
    FMCWRadar,
    MemorySource,
    PlanarTracker,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    RecordedSource,
    Scene,
    SNRNoise,
    StreamingSimulationSource,
    UniformLinearArray,
    save_recording,
)
from radarforge.io import _digest


@pytest.mark.parametrize("legacy", [None, 1, 2])
def test_absolute_pulse_seek_dtype_coordinates_and_boundaries(tmp_path, legacy, monkeypatch):
    """定位保持原始 dtype 和时间；新索引不读取目标块之前的 IQ，旧记录仍可读。"""
    block = capture(frames=3)
    block = replace(block, data=block.data.astype(np.complex64))
    path = save_recording(tmp_path / "record", [block], block_pulses=7)
    manifest = json.loads((path / "manifest.json").read_text())
    if legacy:
        manifest.pop("pulse_index")
        if legacy == 1:
            manifest = dict(
                format="radarforge-recording",
                schema_version=1,
                complete=True,
                blocks=[json.loads(s) for s in (path / "blocks.jsonl").read_text().splitlines()],
            )
        (path / "manifest.json").write_text(json.dumps(manifest))
    source = RecordedSource(path, block_pulses=3)
    files = []
    original = source._file
    monkeypatch.setattr(
        source, "_file", lambda item: (files.append(item["file"]), original(item))[1]
    )
    source.open()
    for position in (44, 0, 95, 7, 40):
        files.clear()
        source.seek(position)
        actual = source.read()
        stop = position + actual.data.shape[1]
        np.testing.assert_array_equal(actual.data, block.data[:, position:stop])
        np.testing.assert_array_equal(actual.pulse_times_s, block.pulse_times_s[position:stop])
        np.testing.assert_array_equal(actual.validity, block.validity[:, position:stop])
        assert actual.data.dtype == np.complex64 and not actual.data.flags.writeable
        if legacy is None:
            assert [f for f in files if f.endswith("_data.npy")] == [
                f"{position // 7:08d}_data.npy"
            ]
    source.seek(96)
    assert isinstance(source.read(), EndOfStream)
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="非负整数"):
            source.seek(invalid)
    with pytest.raises(ValueError, match="超过"):
        source.seek(97)
        source.read()
    source.close()
    with pytest.raises(RuntimeError, match="open"):
        source.seek(0)


@pytest.mark.parametrize("convention", ["receive", "conjugated"])
@pytest.mark.parametrize("kind", ["mti", "history"])
def test_random_cpi_replay_preserves_state_tracking_and_absolute_indices(
    tmp_path, kind, convention
):
    """前后跳转重建历史；缓存恢复后只计算目标前剩余 CPI，不冷启动状态。"""
    block = capture(convention, frames=6)
    proc = processor().with_step("clutter", MTI(1)) if kind == "mti" else configured()
    tracker = PlanarTracker(confirmation_hits=1)
    baseline = list(
        RadarRun(MemorySource(block), proc, cpi_pulses=32, tracker=tracker).iter_results()
    )
    assert any(result.tracks for result in baseline), "必须比较实际航迹，不能用空结果验证恢复"
    path = save_recording(tmp_path / "input", [block], block_pulses=7)
    cache = tmp_path / "cache"
    for start, stop, size, expected_restored in [
        (3, 5, 19, 0),
        (1, 3, 3, 0),
        (5, 6, 11, 4),
        (4, 5, 31, 4),
    ]:
        run = RadarRun(
            RecordedSource(path, block_pulses=size),
            proc,
            cpi_pulses=32,
            tracker=tracker,
            start_cpi=start,
            stop_cpi=stop,
            checkpoint_directory=cache,
            checkpoint_interval_cpis=2,
            output=tmp_path / f"output-{start}",
        )
        results = list(run.iter_results())
        assert len(results) == stop - start
        for expected, actual in zip(baseline[start:stop], results, strict=True):
            assert_equal(expected, actual)
            assert expected.tracks == actual.tracks
            assert len(expected.angle_spectra) == len(actual.angle_spectra)
            for a, b in zip(expected.angle_spectra, actual.angle_spectra, strict=True):
                assert (a is None) == (b is None)
                if a is not None:
                    np.testing.assert_array_equal(a.power, b.power)
                    assert a.spatial_metadata == b.spatial_metadata
        assert run.metrics["restored_cpis"] == expected_restored
        assert run.metrics["warmup_cpis"] == start - expected_restored
        assert run.metrics["emitted_cpis"] == stop - start
        assert run.result_paths.start == start and run.result_paths.count == stop - start
        assert [Path(p).name for p in run.result_paths] == [
            f"cpi_{i:06d}" for i in range(start, stop)
        ]
        assert run.source._iterator is None


def test_cache_configuration_isolation_and_corrupt_prefix_rejection(tmp_path):
    """更换算法不会偷用旧状态；篡改已消费 IQ 即使清单未变也必须拒绝恢复。"""
    block = capture(frames=5)
    path = save_recording(tmp_path / "record", block, block_pulses=7)
    cache = tmp_path / "cache"
    proc = processor().with_step("clutter", MTI(1))
    first = RadarRun(
        RecordedSource(path),
        proc,
        cpi_pulses=32,
        stop_cpi=3,
        checkpoint_directory=cache,
        checkpoint_interval_cpis=2,
    )
    first.run()
    second = RadarRun(
        RecordedSource(path),
        proc.with_step("clutter", MTI(2)),
        cpi_pulses=32,
        start_cpi=3,
        stop_cpi=4,
        checkpoint_directory=cache,
    )
    second.run()
    assert not second.metrics["replay_cache_hit"] and second.metrics["warmup_cpis"] == 3
    assert first.replay_cache.path != second.replay_cache.path
    file = path / "00000000_data.npy"
    values = np.load(file)
    values[0, 0, 0] += 1
    np.save(file, values)
    run = RadarRun(
        RecordedSource(path), proc, cpi_pulses=32, start_cpi=3, checkpoint_directory=cache
    )
    with pytest.raises(ValueError, match="完整性"):
        run.run()
    assert run.status == "failed" and run.source._iterator is None


def test_bad_pulse_index_and_range_preflight(tmp_path):
    """摘要正确但语义错误的定位表也拒绝；越界 CPI 在创建输出前失败。"""
    block = capture(frames=2)
    path = save_recording(tmp_path / "record", block, block_pulses=7)
    with pytest.raises(ValueError, match="完整 CPI"):
        RadarRun(RecordedSource(path), cpi_pulses=32, start_cpi=2, output=tmp_path / "bad").run()
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="stop_cpi"):
        RadarRun(RecordedSource(path), cpi_pulses=32, stop_cpi=3).run()
    index = path / "pulse_index.npy"
    values = np.load(index)
    values[1, 0] += 1
    np.save(index, values)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["pulse_index"]["sha256"] = _digest(index)
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="不连续"):
        RecordedSource(path).open()
    for values in (
        {"start_cpi": True},
        {"start_cpi": -1},
        {"start_cpi": 2, "stop_cpi": 2},
        {"checkpoint_interval_cpis": 0},
    ):
        with pytest.raises(ValueError):
            RadarRun(MemorySource(block), cpi_pulses=32, **values)


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("legacy", [False, True])
def test_physical_record_replay_and_prefetched_cpi_restore(tmp_path, mode, legacy):
    """真实前端的相位、噪声和两阶 MTI 连续；大读取块的未消费 CPI 只恢复一次。"""
    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 1e6, 4e-6, 32e-6, 48, 4e6, 64, rx_array=array)
        if mode == "pd"
        else FMCWRadar(10e9, 1e6, 16e-6, 32e-6, 48, 4e6, rx_array=array)
    )
    source = StreamingSimulationSource(
        radar,
        Scene([PointTarget(300, radial_velocity_mps=20, azimuth_deg=-20)]),
        block_pulses=48,
        noise_seed=2026,
        noise=SNRNoise(snr_db=10, reference="window"),
        record_boundary=tmp_path / "record",
    )
    proc = RadarProcessor().with_step("clutter", MTI(2))
    baseline = list(RadarRun(source, proc, cpi_pulses=16).iter_results())
    path = tmp_path / "record"
    if legacy:
        manifest = json.loads((path / "manifest.json").read_text())
        manifest.pop("pulse_index")
        (path / "manifest.json").write_text(json.dumps(manifest))
    first = RadarRun(
        RecordedSource(path),
        proc,
        cpi_pulses=16,
        stop_cpi=2,
        checkpoint_directory=tmp_path / "cache",
        checkpoint_interval_cpis=1,
    )
    first.run()
    checkpoint = first.replay_cache.nearest(2)
    saved = json.loads(checkpoint.read_text())
    assert saved["schema_version"] == (1 if legacy else 2)
    if not legacy:
        from radarforge.checkpoint import decode_state

        state = decode_state(saved["acquisition"])
        assert state["source"]["next_pulse"] == 48
        assert sum(b["data"].shape[1] for b in state["assembler"]["pending"]) == 16
    resumed = RadarRun(
        RecordedSource(path, block_pulses=3),
        proc,
        cpi_pulses=16,
        start_cpi=2,
        checkpoint_directory=tmp_path / "cache",
    )
    values = list(resumed.iter_results())
    assert len(values) == 1
    assert_equal(values[0], baseline[2])
    assert resumed.metrics["restored_cpis"] == 2 and resumed.metrics["warmup_cpis"] == 0
    # 损坏缓存不应被静默忽略后改用另一条路径。
    checkpoint.write_text("{bad json")
    failed = RadarRun(
        RecordedSource(path),
        proc,
        cpi_pulses=16,
        start_cpi=2,
        checkpoint_directory=tmp_path / "cache",
    )
    with pytest.raises(ValueError):
        failed.run()
    assert failed.status == "failed" and failed.source._iterator is None


def test_warmup_stop_resume_and_timing_validation(tmp_path):
    """前序重演仍响应停止，恢复后结果一致；跳过的区间也必须验证脉冲时序。"""
    block = capture(frames=4)
    path = save_recording(tmp_path / "input", block)
    proc = configured()
    checkpoint = tmp_path / "checkpoint.json"
    run = RadarRun(
        RecordedSource(path), proc, cpi_pulses=32, start_cpi=2, checkpoint_path=checkpoint
    )
    run.on_event = lambda event: run.stop() if event["type"] == "warmup" else None
    assert list(run.iter_results()) == []
    assert run.status == "stopped" and run.metrics["warmup_cpis"] == 1
    resumed = RadarRun(
        RecordedSource(path), proc, cpi_pulses=32, start_cpi=2, stop_cpi=3, resume_from=checkpoint
    )
    baseline = list(RadarRun(MemorySource(block), proc, cpi_pulses=32).iter_results())
    result = list(resumed.iter_results())
    assert_equal(result[0], baseline[2])
    assert resumed.metrics["restored_cpis"] == resumed.metrics["warmup_cpis"] == 1
    times = block.pulse_times_s.copy()
    times[12:] += 0.001
    invalid = replace(block, pulse_times_s=times)
    with pytest.raises(ValueError, match="时序|均匀|脉冲"):
        RadarRun(MemorySource(invalid), proc, cpi_pulses=32, start_cpi=2).run()


def test_empty_record_and_unknown_length_request(tmp_path):
    """空记录可打开，明确请求的区间不能在未知长度来源结束时悄悄缩短。"""
    path = save_recording(tmp_path / "empty", [])
    source = RecordedSource(path)
    source.open()
    source.seek(0)
    assert isinstance(source.read(), EndOfStream)
    source.close()
    block = capture(frames=1)
    path = save_recording(tmp_path / "old", block)
    manifest = dict(
        format="radarforge-recording",
        schema_version=1,
        complete=True,
        blocks=[json.loads(s) for s in (path / "blocks.jsonl").read_text().splitlines()],
    )
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="stop_cpi"):
        RadarRun(RecordedSource(path), cpi_pulses=32, stop_cpi=2).run()


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_diagnostic_experiment_has_real_history_and_confirmed_tracks(tmp_path, mode):
    """图形实验必须包含有效训练窗内的目标和实际航迹，避免空集合等价的伪验证。"""
    script = Path(__file__).parents[2] / "examples/34_replay_seek.py"
    example = runpy.run_path(str(script))
    report, _ = example["experiment"](tmp_path / mode, mode)
    for name in ("full", "warm", "cached"):
        first = report["first_result"][name]
        assert first["history_cpis"] == 3 and first["confirmed_tracks"] > 0
        assert first["processed_shape"][1] == 32
    assert report["first_result"]["cold"]["history_cpis"] == 1
    assert report["first_result"]["cold"]["processed_shape"][1] == 31
    assert report["runs"]["cached"]["restored_cpis"] == 4
    assert report["runs"]["cached"]["max_rdm_error"] == 0
