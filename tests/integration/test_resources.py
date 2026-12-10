"""资源预算、流式索引、旧容器兼容与运行指标；临时观测由 pytest 管理。"""

import copy
import json
import tracemalloc
import weakref
from dataclasses import asdict, replace

import numpy as np
import pytest

from radarforge import (
    MTI,
    EndOfStream,
    MemorySource,
    MultiHypothesisPlanarTracker,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    RecordedSource,
    RecordingWriter,
    ResultPaths,
    Scene,
    SNRNoise,
    StreamingSimulationSource,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, build_run, validate_config
from radarforge.resources import plan_resources
from radarforge.workbench import SavedRun, cpi_listing


def source(pulses=64):
    """固定物理配置，仅改变总任务长度，传输粒度交由预算计划选择。"""
    return StreamingSimulationSource(
        PulsedLFMRadar(10e9, 1e6, 4e-6, 32e-6, pulses, 4e6, 64),
        Scene([PointTarget(300, radial_velocity_mps=8)]),
        block_pulses=32,
        noise=SNRNoise(snr_db=8, reference="window"),
        noise_seed=2026,
    )


def test_budget_changes_transport_not_cpi_or_observation():
    """紧预算自动缩小传输块，实际 IQ、全局 SNR 与 Doppler 结果不变。"""
    processor = RadarProcessor.from_config({"max_detections": 2})
    high = RadarRun(source(), processor, cpi_pulses=16, memory_budget_bytes=64 * 1024**2)
    plan = high.resource_preflight()
    fixed = plan["estimated_peak_working_bytes"] - plan["terms_bytes"]["source_working"]
    per_pulse = plan["terms_bytes"]["source_working"] // plan["source_chunk_pulses"]
    low = RadarRun(source(), processor, cpi_pulses=16, memory_budget_bytes=fixed + 3 * per_pulse)
    assert low.resource_preflight()["source_chunk_pulses"] == 3
    left, right = list(high.iter_results()), list(low.iter_results())
    assert low.resource_plan["estimated_peak_working_bytes"] <= low.memory_budget_bytes
    assert high.source.global_noise_reference == low.source.global_noise_reference
    assert len(left) == len(right) == 4
    for a, b in zip(left, right, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
        np.testing.assert_array_equal(a.input_block.data, b.input_block.data)
        np.testing.assert_array_equal(a.rdm.doppler_axis_hz, b.rdm.doppler_axis_hz)
    assert low.metrics["max_cpi_input_bytes"] == high.metrics["max_cpi_input_bytes"]
    assert low.metrics["input_bytes_total"] == 4 * low.metrics["max_cpi_input_bytes"]


def test_mht_path_budget_is_reserved_per_hypothesis():
    """有限多假设的持久状态按路径数计入工作集，而不是沿用单航迹预算。"""
    processor = RadarProcessor.from_config({"max_detections": 2})
    single = plan_resources(
        source(),
        processor,
        16,
        128 * 1024**2,
        tracker=MultiHypothesisPlanarTracker(max_hypotheses=1),
    )
    bounded = plan_resources(
        source(),
        processor,
        16,
        128 * 1024**2,
        tracker=MultiHypothesisPlanarTracker(max_hypotheses=8),
    )
    assert bounded["terms_bytes"]["tracking"] > single["terms_bytes"]["tracking"]


def test_insufficient_budget_fails_before_allocation_or_output(tmp_path, monkeypatch):
    """预算失败发生在生成/节点 prepare/创建实验目录之前。"""
    generated = source()
    monkeypatch.setattr(generated, "open", lambda *a: pytest.fail("不应生成观测"))
    output = tmp_path / "run"
    run = RadarRun(generated, cpi_pulses=32, output=output, memory_budget_bytes=1024)
    with pytest.raises(ValueError, match="预算不足"):
        run.run()
    assert run.status == "failed" and not output.exists()


def test_large_cfar_windows_fail_budget_before_opening_source(monkeypatch):
    """大训练窗的核与全卷积边缘也计入预算，不能只按数据平面估算。"""
    generated = source()
    monkeypatch.setattr(generated, "open", lambda: pytest.fail("预算失败前不应打开来源"))
    processor = RadarProcessor.from_config({"training_cells": (10000, 10000)})
    run = RadarRun(generated, processor, cpi_pulses=16, memory_budget_bytes=64 * 1024**2)
    with pytest.raises(ValueError, match="预算不足"):
        run.run()
    assert run.status == "failed"


def test_budget_requires_plugin_declaration_and_honors_it():
    """用户插件资源未知时不能默许；声明工作区后增加的费用进入计划。"""

    def identity(block, context):
        return block

    processor = RadarProcessor().with_step("calibration", identity)
    with pytest.raises(ValueError, match="resource_requirements"):
        plan_resources(source(), processor, 16, 64 * 1024**2)
    identity.resource_requirements = lambda context: {
        "working_bytes": 1000000,
        "persistent_bytes": 8192,
        "preserves_shape": True,
    }
    plan = plan_resources(source(), processor, 16, 64 * 1024**2)
    assert plan["terms_bytes"]["plugin_declarations"] == 1008192
    assert (
        RadarRun(source(), processor, cpi_pulses=16, memory_budget_bytes=64 * 1024**2)
        .run()
        .cpi_count
        == 4
    )


def test_source_shape_contract_is_checked_at_runtime():
    """自定义来源的实际尺寸超出声明时立即失败，不把大块继续送入 DSP。"""
    block = source(4).radar.acquire(Scene([])).range_profiles

    class External(MemorySource):
        def resource_requirements(self, context):
            return dict(
                channels=1,
                range_bins=1,
                chunk_pulses=4,
                resident_bytes=0,
                fixed_bytes=0,
                per_pulse_bytes=100,
                adjustable=False,
                dtype_bytes=16,
                adapter="external",
            )

    run = RadarRun(External(block), cpi_pulses=4, memory_budget_bytes=64 * 1024**2)
    with pytest.raises(ValueError, match="实际数据超出"):
        run.run()


def test_plugin_cannot_change_shape_after_declaring_preservation():
    """错误插件声明不能让下游按较小预算继续执行改变后的 CPI。"""

    def truncate(block, context):
        return block.slice_pulses(0, 2)

    truncate.resource_requirements = lambda context: {
        "working_bytes": 4096,
        "persistent_bytes": 0,
        "preserves_shape": True,
    }
    processor = RadarProcessor().with_step("calibration", truncate)
    run = RadarRun(source(), processor, cpi_pulses=16, memory_budget_bytes=64 * 1024**2)
    with pytest.raises(ValueError, match="calibration.*尺寸契约"):
        run.run()
    assert run.cpi_count == 0 and run.status == "failed"


def test_native_host_workspace_is_reserved_separately():
    """原生/自动路径的主机路径工作区不能遗漏；此检查不要求实际 GPU。"""
    reference = source()
    native = source()
    native.options["backend"] = "auto"
    reference_plan = plan_resources(reference, RadarProcessor(), 16, 128 * 1024**2)
    native_plan = plan_resources(native, RadarProcessor(), 16, 128 * 1024**2)
    assert (
        native_plan["terms_bytes"]["source_state"] - reference_plan["terms_bytes"]["source_state"]
        == 64 * 1024**2
    )


def test_budget_allows_mti_startup_reduction_without_changing_results():
    """内置 MTI 首次裁掉启动脉冲，预算不能误把合法缩小识别为扩张。"""
    processor = RadarProcessor().with_step("clutter", MTI(order=1))
    reference = list(RadarRun(source(32), processor, cpi_pulses=16).iter_results())
    budgeted = list(
        RadarRun(
            source(32), processor, cpi_pulses=16, memory_budget_bytes=64 * 1024**2
        ).iter_results()
    )
    assert reference[0].rdm.data.shape[1] == 15
    assert reference[1].rdm.data.shape[1] == 16
    for a, b in zip(reference, budgeted, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)


def test_recording_v2_keeps_index_on_disk_and_accepts_generator(tmp_path):
    """生产者的旧块应及时释放；记录清单不累积每块文件描述。"""
    prototype = source(4).radar.acquire(Scene([])).range_profiles
    references = []

    def blocks():
        for index in range(80):
            if len(references) >= 2:
                assert references[-2]() is None
            block = replace(
                prototype,
                data=prototype.data + index,
                pulse_times_s=prototype.pulse_times_s + index * 4 * 32e-6,
            )
            references.append(weakref.ref(block.data))
            yield block

    path = save_recording(tmp_path / "recording", blocks())
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["schema_version"] == 2 and "blocks" not in manifest
    assert manifest["block_count"] == 80
    assert (path / "manifest.json").stat().st_size < 1500
    assert len((path / "blocks.jsonl").read_text().splitlines()) == 80
    replay = RecordedSource(path)
    replay.open()
    count = 0
    while not isinstance(replay.read(), EndOfStream):
        count += 1
    replay.close()
    assert count == 80


def test_v1_migration_reader_and_v2_index_integrity(tmp_path):
    """历史 v1 不需重写观测；v2 索引损坏或块数不匹配不能冒充完整回放。"""
    block = source(4).radar.acquire(Scene([])).range_profiles
    path = save_recording(tmp_path / "recording", [block])
    manifest = json.loads((path / "manifest.json").read_text())
    legacy = {
        "format": manifest["format"],
        "schema_version": 1,
        "complete": True,
        "blocks": [json.loads(line) for line in (path / "blocks.jsonl").read_text().splitlines()],
        "metadata": {},
    }
    (path / "manifest.json").write_text(json.dumps(legacy))
    replay = RecordedSource(path)
    replay.open()
    np.testing.assert_array_equal(replay.read().data, block.data)
    replay.close()
    (path / "manifest.json").write_text(json.dumps({**manifest, "block_count": 2}))
    with pytest.raises(ValueError, match="块数"):
        replay.open()
        replay.read()
        replay.read()
    replay.close()
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "blocks.jsonl").write_text("corrupt\n")
    replay.open()
    with pytest.raises(ValueError, match="完整性"):
        replay.read()
    replay.close()


def test_replay_slices_mapped_large_block_before_copy(tmp_path):
    """大 NPY 的小块回放不能先复制整块；跟踪内存应随请求尺寸增长。"""
    prototype = source(4).radar.acquire(Scene([])).range_profiles
    block = replace(
        prototype,
        data=np.zeros((1, 256, 512), complex),
        validity=np.ones((1, 256, 512), bool),
        range_axis_m=np.arange(512.0),
        pulse_times_s=np.arange(256) * 32e-6,
    )
    path = save_recording(tmp_path / "large", [block])
    replay = RecordedSource(path, block_pulses=4)
    replay.open()
    tracemalloc.start()
    try:
        part = replay.read()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        replay.close()
    assert part.data.shape == (1, 4, 512)
    assert peak < block.data.nbytes // 2


def test_result_index_is_bounded_and_preserves_sequence_operations(tmp_path):
    """百万 CPI 路径仍为四个标量字段，切片和负索引不分配百万字符串。"""
    paths = ResultPaths(str(tmp_path), 12, 1000000)
    assert len(json.dumps(asdict(paths))) < 200
    assert paths[-1].endswith("cpi_1000011")
    assert len(paths[::2]) == 500000
    assert paths[:2] == [str(tmp_path / "cpi_000012"), str(tmp_path / "cpi_000013")]
    assert paths[::-1][0] == paths[-1]
    listing = cpi_listing(tmp_path, asdict(paths))
    assert len(listing["cpi_indices"]) == 256
    assert listing["cpi_span"] == {"start": 12, "count": 1000000}


def test_budget_metrics_and_compact_status_are_shared_by_configuration(tmp_path):
    """命令行/工作台共同配置能预检预算，最终状态和历史保留同一指标。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 32
    config["source"]["streaming"] = True
    config["run"].update(cpi_pulses=16, memory_budget_bytes=128 * 1024**2)
    checked = validate_config(config)
    assert checked["resource_plan"]["budget_bytes"] == 128 * 1024**2
    output = tmp_path / "run"
    result = build_run(config, output=output).run()
    status = json.loads((output / "status.json").read_text())
    assert status["schema_version"] == 2 and status["result_paths"]["count"] == 2
    assert result.metrics["processing_s"] > 0 and result.metrics["save_s"] > 0
    state = SavedRun(output).state()
    assert state["resource_plan"] == result.resource_plan
    assert state["cpi_span"] == {"start": 0, "count": 2}
    assert all((output / f"cpi_{i:06d}" / "result.json").exists() for i in range(2))


def test_writer_memory_does_not_contain_a_growing_entry_list(tmp_path):
    """每个已提交块只更新常数个计数器；完成前仍保留中断标记。"""
    block = source(4).radar.acquire(Scene([])).range_profiles
    writer = RecordingWriter(tmp_path / "stream")
    for _ in range(25):
        writer.append(block)
    assert not hasattr(writer, "entries") and writer.block_count == 25
    assert (writer.path / "INCOMPLETE").exists()
    writer.finish()
    assert not (writer.path / "INCOMPLETE").exists()
