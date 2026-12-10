"""长采集前端记录：物理连续性、状态替换、完整性及跨块来源比较。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import lfilter
from tests.integration.test_continuous_receiver import geometry
from tests.integration.test_frontend_recording import StatefulReceiver

from radarforge import (
    MTI,
    ContinuousReceiverStage,
    FrontendPipeline,
    FrontendRecordedSource,
    FrontendRecordingWriter,
    MemorySource,
    RadarProcessor,
    RadarRun,
    ReceiverChain,
    SNRNoise,
    StreamingSimulationSource,
    WaveformStage,
    iter_frontend_records,
)
from radarforge.cli import main
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.io import EndOfStream, _digest


def collect(source):
    """读取有限实验并可靠关闭；测试数组的所有权留给调用方。"""
    source.open()
    try:
        blocks = []
        while not isinstance(block := source.read(), EndOfStream):
            blocks.append(block)
        return blocks
    finally:
        source.close()


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("boundary", ["noise", "mixing", "receiver"])
def test_streaming_record_replay_has_identical_observations_and_cpis(tmp_path, mode, boundary):
    """运动三维场景、含噪完整 PRI 和连续 FIR 在 3/5 脉冲保存时完全一致。"""
    radar, scene, front, noise = geometry(mode)
    expected = radar.acquire(
        scene, frontend=front, noise=noise, noise_seed=40, noise_stream="receiver"
    ).range_profiles
    all_hashes = []
    for size in (3, 5):
        path = tmp_path / str(size)
        source = StreamingSimulationSource(
            radar,
            scene,
            frontend=front,
            noise=noise,
            noise_seed=40,
            block_pulses=size,
            record_frontend={boundary: path},
        )
        direct = collect(source)
        records = list(iter_frontend_records(path))
        assert sum(c.block.data.shape[1] for c, _ in records) == 12
        assert all(c.components is None for c, _ in records)
        hashes = [h for _, hs in records for h in hs]
        all_hashes.append(hashes)
        replay = collect(FrontendRecordedSource(path, block_pulses=2))
        np.testing.assert_array_equal(
            np.concatenate([b.data for b in replay], axis=1), expected.data
        )
        np.testing.assert_array_equal(
            np.concatenate([b.validity for b in replay], axis=1), expected.validity
        )
        a = list(RadarRun(MemorySource(direct), cpi_pulses=4).iter_results())
        b = list(RadarRun(MemorySource(replay), cpi_pulses=4).iter_results())
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            np.testing.assert_array_equal(left.rdm.data, right.rdm.data)
            assert left.detections == right.detections
            for result in (left, right):
                assert (
                    list(result.input_block.provenance["frontend_pulse_records"][boundary])
                    == hashes[i * 4 : (i + 1) * 4]
                )
    assert all_hashes[0] == all_hashes[1]


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_replacement_receiver_keeps_new_state_and_matches_flat_time_oracle(tmp_path, mode):
    """替换滤波器只初始化一次；跨块效果与整段 scipy 卷积独立基准一致。"""
    radar, scene, front, noise = geometry(mode)
    path = tmp_path / "iq"
    collect(
        StreamingSimulationSource(
            radar,
            scene,
            frontend=front,
            noise=noise,
            noise_seed=40,
            block_pulses=3,
            record_frontend={"mixing": path},
        )
    )
    taps = (0.1, 0.2, 0.4, 0.2, 0.1)
    changed = FrontendPipeline().with_step(
        "receiver", ContinuousReceiverStage(ReceiverChain(taps=taps, decimation=2))
    )
    captures = [c for c, _ in iter_frontend_records(path)]
    receivers, profiles = [], []
    with changed.resume_session(captures[0]) as session:
        for capture in captures:
            result = session.resume(capture=capture, retain_components=False)
            receivers.append(result.frontend_checkpoints["receiver"].data)
            profiles.append(result.range_profiles)
    original = np.concatenate([c.block.data for c in captures], axis=1)
    expected = lfilter(taps, [1], original.reshape(4, -1)).reshape(4, 12, 128)[..., :64:2]
    np.testing.assert_allclose(np.concatenate(receivers, axis=1), expected, rtol=1e-14, atol=1e-14)
    actual = collect(FrontendRecordedSource(path, frontend=changed, block_pulses=2))
    finite = radar.acquire(
        scene,
        frontend=front.with_step("receiver", changed.steps["receiver"]),
        noise=noise,
        noise_seed=40,
        noise_stream="receiver",
    ).range_profiles
    np.testing.assert_array_equal(np.concatenate([b.data for b in actual], axis=1), finite.data)


def test_streamed_external_state_is_restored_once_and_released(tmp_path):
    """原插件恢复首块状态，后续不回滚；同一插件正常/提前关闭都释放资源。"""
    radar, scene, front, noise = geometry()
    writer_stage = StatefulReceiver()
    path = tmp_path / "external"
    direct = collect(
        StreamingSimulationSource(
            radar,
            scene,
            frontend=front.with_step("waveform", WaveformStage()).with_step(
                "receiver", writer_stage
            ),
            noise=noise,
            noise_seed=40,
            block_pulses=3,
            record_frontend={"mixing": path},
        )
    )
    reader_stage = StatefulReceiver()
    source = FrontendRecordedSource(
        path, frontend=FrontendPipeline().with_step("receiver", reader_stage)
    )
    replay = collect(source)
    np.testing.assert_array_equal(
        np.concatenate([b.data for b in replay], axis=1),
        np.concatenate([b.data for b in direct], axis=1),
    )
    assert (reader_stage.prepared, reader_stage.restored, reader_stage.finished) == (0, 1, 1)
    source.open()
    source.read()
    source.close()
    assert (reader_stage.restored, reader_stage.finished) == (2, 2)


def test_incomplete_and_corrupt_records_are_rejected(tmp_path):
    """提前停止不冒充完整实验；后续块的损坏必须被消费路径发现。"""
    radar, scene, front, noise = geometry()
    path = tmp_path / "partial"
    source = StreamingSimulationSource(
        radar,
        scene,
        frontend=front,
        noise=noise,
        noise_seed=40,
        block_pulses=3,
        record_frontend={"noise": path},
    )
    source.open()
    source.read()
    source.close()
    assert (path / "INCOMPLETE").exists()
    with pytest.raises(ValueError, match="尚未完成"):
        FrontendRecordedSource(path).open()
    complete = tmp_path / "complete"
    source.record_frontend = {"noise": complete}
    collect(source)
    array = complete / "chunk_00000002" / "array_00000000.npy"
    with array.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="完整性|读入尺寸"):
        collect(FrontendRecordedSource(complete))


def test_discontinuity_and_changed_reference_fail_before_completion(tmp_path):
    """索引连续并不等于物理时间连续；参考和元数据变化须另开实验。"""
    radar, scene, front, _ = geometry()
    with front.session(radar, scene) as session:
        first = session.acquire(pulse_count=3, retain_frontend=True).frontend_captures["mixing"]
        second = session.acquire(
            pulse_start=3, pulse_count=3, retain_frontend=True
        ).frontend_captures["mixing"]
    cases = [
        replace(second, pulse_start=4),
        replace(
            second, block=replace(second.block, time_reference={"origin_s": 1, "clock": "relative"})
        ),
        replace(second, transmission=replace(second.transmission, bandwidth_hz=2e6)),
    ]
    for i, bad in enumerate(cases):
        writer = FrontendRecordingWriter(tmp_path / str(i))
        writer.append(first)
        with pytest.raises(ValueError, match="连续|改变"):
            writer.append(bad)
        with pytest.raises(RuntimeError, match="关闭"):
            writer.finish()
        assert (writer.path / "INCOMPLETE").exists()
    with FrontendRecordingWriter(tmp_path / "late") as writer:
        writer.append(second)
    changed = FrontendPipeline().with_step(
        "receiver", ContinuousReceiverStage(ReceiverChain(taps=(1,)))
    )
    with pytest.raises(ValueError, match="前缀状态"):
        FrontendRecordedSource(tmp_path / "late", frontend=changed).open()


def test_cli_inspect_and_index_count_validation(tmp_path, capsys):
    """CLI 识别新格式；重算摘要也不能掩盖缺失的索引项。"""
    radar, scene, front, _ = geometry()
    path = tmp_path / "record"
    collect(
        StreamingSimulationSource(
            radar, scene, frontend=front, block_pulses=3, record_frontend={"receiver": path}
        )
    )
    assert main(["inspect", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["storage"] == "radarforge-frontend-stream"
    index = path / "chunks.jsonl"
    index.write_text("".join(index.read_text().splitlines(keepends=True)[:-1]))
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["index"]["sha256"] = _digest(index)
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="不完整"):
        collect(FrontendRecordedSource(path))


def test_workbench_comparison_checks_every_pulse_across_chunk_boundaries(tmp_path):
    """更换脉压仍能比较同源 CPI；只有首块相同的两次实验不能冒充同输入。"""
    pytest.importorskip("fastapi")
    from radarforge.webapp import compare_view
    from radarforge.workbench import SavedRun

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 32
    config["source"].update(
        streaming=True, block_pulses=5, record_frontend={"receiver": str(tmp_path / "raw")}
    )
    build_run(config, output=tmp_path / "original").run()
    changed = {
        "source": {"kind": "frontend_recorded", "path": str(tmp_path / "raw"), "block_pulses": 3},
        "frontend": {"range": {"kind": "matched_filter", "window": "hann"}},
        "run": {"cpi_pulses": 32},
    }
    build_run(changed, output=tmp_path / "hann").run()
    original, replay = SavedRun(tmp_path / "original"), SavedRun(tmp_path / "hann")
    report = compare_view(original, replay, 0, 0, d=16, r=25)
    assert report["input_boundary"] == "receiver"
    assert not report["range_input_equal"] and report["rdm_max_abs_difference"] > 0
    with FrontendRecordingWriter(tmp_path / "different") as writer:
        for i, (capture, _) in enumerate(iter_frontend_records(tmp_path / "raw")):
            if i == 1:
                values = capture.block.data.copy()
                values[:, 0, 30] += 1
                capture = replace(capture, block=replace(capture.block, data=values))
            writer.append(capture)
    changed["source"]["path"] = str(tmp_path / "different")
    build_run(changed, output=tmp_path / "different_run").run()
    with pytest.raises(ValueError, match="不能作为同输入"):
        compare_view(original, SavedRun(tmp_path / "different_run"), 0, 0, d=16, r=25)


def test_replay_budget_includes_saved_chunk_even_when_delivery_is_smaller(tmp_path):
    """原记录的读入成本不能通过缩小 block_pulses 隐藏；合法预算不改变结果。"""
    radar, scene, front, _ = geometry()
    path = tmp_path / "record"
    direct = collect(
        StreamingSimulationSource(
            radar, scene, frontend=front, block_pulses=3, record_frontend={"mixing": path}
        )
    )
    source = FrontendRecordedSource(path, block_pulses=1)
    with pytest.raises(ValueError, match="预算"):
        RadarRun(source, cpi_pulses=4, memory_budget_bytes=100).run()
    run = RadarRun(source, cpi_pulses=4, memory_budget_bytes=64 * 1024**2)
    actual = list(run.iter_results())
    expected = list(RadarRun(MemorySource(direct), cpi_pulses=4).iter_results())
    assert run.resource_plan["source_chunk_pulses"] == 1
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)


def test_streamed_reference_codec_dtype_and_evaluation_are_independent(tmp_path):
    """自定义参考仅由显式解码器恢复，complex64 和可删除评估附件保持原语义。"""
    radar, scene, front, noise = geometry()
    with front.session(radar, scene, noise=noise, noise_seed=40) as session:
        capture = session.acquire(pulse_count=3, retain_frontend=True).frontend_captures["receiver"]

    class Wave:
        def evaluate(self, times):
            return capture.transmission.waveform.evaluate(times)

    custom = replace(
        capture,
        transmission=replace(capture.transmission, waveform=Wave()),
        block=replace(capture.block, data=capture.block.data.astype("complex64")),
        components=None,
    )
    path = tmp_path / "custom"
    with FrontendRecordingWriter(
        path, reference_encoder=lambda w, p: {"codec": "test_v1", "payload": [1]}
    ) as writer:
        writer.append(custom)
    with pytest.raises(ValueError, match="解码器"):
        list(iter_frontend_records(path))
    decoders = {
        "test_v1": lambda payload: (custom.transmission.waveform, custom.transmission.pulse)
    }
    loaded, _ = next(iter_frontend_records(path, reference_decoders=decoders))
    assert loaded.block.data.dtype == np.dtype("complex64")
    np.testing.assert_array_equal(loaded.block.data, custom.block.data)
    actual = collect(FrontendRecordedSource(path, reference_decoders=decoders))
    expected = FrontendPipeline().resume(custom).range_profiles
    np.testing.assert_array_equal(actual[0].data, expected.data)
    evaluation_path = tmp_path / "evaluation"
    with FrontendRecordingWriter(evaluation_path, include_evaluation=True) as writer:
        writer.append(capture)
    before = collect(FrontendRecordedSource(evaluation_path))[0]
    (evaluation_path / "chunk_00000000" / "evaluation.json").unlink()
    after = collect(FrontendRecordedSource(evaluation_path))[0]
    np.testing.assert_array_equal(before.data, after.data)


def test_global_snr_is_not_recalibrated_by_recording_blocks(tmp_path):
    """窗口 SNR 使用整次采集参考；前端保存和回放都不按传输块重抽噪声。"""
    radar, scene, front, _ = geometry()
    results, references = [], []
    for size in (3, 5):
        path = tmp_path / str(size)
        source = StreamingSimulationSource(
            radar,
            scene,
            frontend=front,
            noise=SNRNoise(snr_db=3, reference="window"),
            noise_seed=50,
            block_pulses=size,
            record_frontend={"noise": path},
        )
        direct = np.concatenate([b.data for b in collect(source)], axis=1)
        replay = np.concatenate([b.data for b in collect(FrontendRecordedSource(path))], axis=1)
        np.testing.assert_array_equal(direct, replay)
        references.append(source.global_noise_reference)
        results.append(direct)
    np.testing.assert_array_equal(*results)
    assert references[0] == references[1]


def test_stream_replay_checkpoint_preserves_receiver_and_backend_state(tmp_path):
    """检查点恢复可换交付块大小；前端连续状态和后端 MTI 都与完整回放一致。"""
    radar, scene, front, noise = geometry()
    path = tmp_path / "record"
    collect(
        StreamingSimulationSource(
            radar,
            scene,
            frontend=front,
            noise=noise,
            noise_seed=40,
            block_pulses=3,
            record_frontend={"mixing": path},
        )
    )
    processor = RadarProcessor().with_step("clutter", MTI(1))
    expected = list(RadarRun(FrontendRecordedSource(path), processor, cpi_pulses=4).iter_results())
    checkpoint = tmp_path / "checkpoint.json"
    initial = RadarRun(
        FrontendRecordedSource(path, block_pulses=2),
        processor,
        cpi_pulses=4,
        checkpoint_path=checkpoint,
    )
    iterator = initial.iter_results()
    next(iterator)
    iterator.close()
    resumed = RadarRun(
        FrontendRecordedSource(path, block_pulses=1),
        processor,
        cpi_pulses=4,
        resume_from=checkpoint,
    )
    for a, b in zip(expected[1:], resumed.iter_results(), strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
        assert (
            a.input_block.provenance["frontend_pulse_records"]
            == b.input_block.provenance["frontend_pulse_records"]
        )
    assert resumed.metrics["restore_prefix_s"] > 0  # 仍走前缀校验，未宣称直接跳转采集状态。
