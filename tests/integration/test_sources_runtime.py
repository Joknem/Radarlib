"""标准回放、CPI、运行状态与来源隔离验收；临时数据由 pytest 回收。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    EndOfStream,
    MemorySource,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    RecordedSource,
    RecordingWriter,
    Scene,
    SimulationSource,
    SNRNoise,
    save_recording,
)
from radarforge.io import plain
from radarforge.runtime import load_result_input


@pytest.fixture
def block():
    """一次连续采集含两个完整 CPI 及三个尾脉冲。"""
    radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 35, 8e6, 160)
    return radar.acquire(
        Scene([PointTarget(300, radial_velocity_mps=5)]),
        noise=SNRNoise(snr_db=5, reference="window"),
        noise_seed=19,
    ).range_profiles


def test_recording_lossless_and_different_chunks(block, tmp_path):
    """保存往返保留复数 dtype/值、有效区、物理轴及全部描述。"""
    block = replace(block, data=block.data.astype(np.complex64))
    path = save_recording(tmp_path / "capture", [block], block_pulses=7)
    replay = RecordedSource(path, block_pulses=3)
    replay.open()
    chunks = []
    try:
        while not isinstance(item := replay.read(), EndOfStream):
            chunks.append(item)
    finally:
        replay.close()
    np.testing.assert_array_equal(np.concatenate([b.data for b in chunks], axis=1), block.data)
    np.testing.assert_array_equal(
        np.concatenate([b.validity for b in chunks], axis=1), block.validity
    )
    assert chunks[0].data.dtype == np.complex64
    assert plain(chunks[0].calibration) == plain(block.calibration)
    processor = RadarProcessor.from_config({"max_detections": 2})
    direct_run = RadarRun(MemorySource(block, block_pulses=11), processor, cpi_pulses=16)
    direct = list(direct_run.iter_results())
    restored = list(RadarRun(replay, processor, cpi_pulses=16).iter_results())
    assert direct_run.dropped_tail_pulses == 3
    assert len(direct) == len(restored) == 2
    for left, right in zip(direct, restored, strict=True):
        np.testing.assert_array_equal(left.rdm.data, right.rdm.data)
        assert left.detections == right.detections


def test_tampering_and_unfinished_are_rejected(block, tmp_path):
    """未提交清单、样本及元数据被修改均明确拒绝。"""
    writer = RecordingWriter(tmp_path / "unfinished")
    writer.append(block)
    with pytest.raises(ValueError, match="未完成"):
        RecordedSource(writer.path).describe()
    writer.finish()
    path = writer.path / "00000000_metadata.json"
    path.write_text(path.read_text().replace("receive", "conjugated"))
    source = RecordedSource(writer.path)
    source.open()
    with pytest.raises(ValueError, match="完整性"):
        source.read()
    source.close()


def test_runtime_result_reload_and_no_overwrite(block, tmp_path):
    """每个 CPI 可从观测检查点继续；已有目录不能被失败运行改写。"""
    path = tmp_path / "run"
    summary = RadarRun(MemorySource(block), cpi_pulses=16, output=path).run()
    assert summary.status == "completed" and summary.cpi_count == 2
    restored = load_result_input(summary.result_paths[0])
    np.testing.assert_array_equal(restored.data, block.data[:, :16])
    saved = (path / "status.json").read_bytes()
    with pytest.raises(FileExistsError):
        RadarRun(MemorySource(block), cpi_pulses=16, output=path).run()
    assert (path / "status.json").read_bytes() == saved
    assert json.loads(saved)["dropped_tail_pulses"] == 3


def test_generator_close_releases_source(block):
    """用户停止迭代时关闭来源，而不是保留一个隐藏运行会话。"""
    source = MemorySource(block)
    run = RadarRun(source, cpi_pulses=16)
    generator = run.iter_results()
    next(generator)
    generator.close()
    assert run.status == "stopped"
    with pytest.raises(RuntimeError, match="open"):
        source.read()


def test_plugin_states_are_run_local(block):
    """共享处理配置的两次运行不能继承上一次有状态算法的记忆。"""

    class Counter:
        def describe(self):
            return {"name": "counter", "version": "1"}

        def prepare(self, context):
            return {"count": 0}

        def process(self, block, state, context):
            state["count"] += 1
            return block.with_data(block.data * state["count"])

        def finish(self, state, context):
            pass

    processor = RadarProcessor().with_step("calibration", Counter())

    def execute(size):
        return list(
            RadarRun(
                MemorySource(block, block_pulses=size), processor, cpi_pulses=16
            ).iter_results()
        )

    first, second = execute(35), execute(5)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
    np.testing.assert_array_equal(first[1].range_profiles.data, block.data[:, 16:32] * 2)


def test_simulation_source_no_reseed_by_transport_size():
    """有限全局 SNR 参考与绝对时序保持一致，不按传输块重抽噪声。"""
    radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160)
    scene = Scene([PointTarget(300, radial_velocity_mps=10)])
    results = []
    for size in (3, 32):
        source = SimulationSource(
            radar,
            scene,
            block_pulses=size,
            noise=SNRNoise(snr_db=0, reference="window"),
            noise_seed=17,
        )
        results.append(list(RadarRun(source, cpi_pulses=16).iter_results()))
    for a, b in zip(*results, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
    assert results[0][1].range_profiles.pulse_times_s[0] > 0


def test_metadata_change_refused(block):
    """不能把另一距离网格或时钟会话静默拼成同一 CPI。"""
    first, second = block.slice_pulses(0, 8), block.slice_pulses(8, 16)
    second = replace(second, range_axis_m=second.range_axis_m + 1)
    with pytest.raises(ValueError, match="网格"):
        RadarRun(MemorySource([first, second]), cpi_pulses=16).run()


def test_pause_step_resume_at_cpi_boundary(block):
    """暂停不丢失算法状态，单步恰好推进一个 CPI，继续后正常结束。"""
    import threading
    import time

    run = RadarRun(MemorySource(block), cpi_pulses=16, start_paused=True)
    worker = threading.Thread(target=run.run)
    worker.start()

    def until(predicate):
        deadline = time.monotonic() + 3
        while not predicate():
            if time.monotonic() > deadline:
                raise AssertionError("运行控制未达到预期状态")
            time.sleep(0.01)

    try:
        until(lambda: run.status == "paused")
        assert run.cpi_count == 0
        run.step()
        until(lambda: run.cpi_count == 1 and run.status == "paused")
        run.resume()
        worker.join(3)
        assert not worker.is_alive()
        assert run.status == "completed" and run.cpi_count == 2
    finally:
        run.stop()
        worker.join(3)
