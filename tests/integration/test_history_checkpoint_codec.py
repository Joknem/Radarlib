"""空间历史检查点存储升级：旧状态兼容、字节保真、损坏拒绝与连续处理。"""

import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from tests.integration.test_spatial_history import capture, configured

from radarforge import MemorySource, RadarRun
from radarforge.checkpoint import decode_state


def legacy(saved):
    """按公开 v1 契约构造旧状态；算法与运行器身份保持原样。"""
    result = copy.deepcopy(saved)
    result["version"] = 1
    for frame in result["frames"]:
        data = decode_state(frame.pop("data"))
        frame.update(real=data.real.tolist(), imag=data.imag.tolist())
        for name in ("validity", "column_indices", "column_values"):
            frame[name] = decode_state(frame[name]).tolist()
    return result


@pytest.mark.parametrize("mode", ["range_pulses", "rdm_cell", "rdm_neighborhood"])
def test_old_and_binary_checkpoints_preserve_history_and_continuation(mode):
    """三个快拍模式恢复后，历史字节、RDM、角度及检测与未中断会话一致。"""
    block, processor = capture(frames=5), configured(mode)
    with processor.session() as uninterrupted:
        for i in range(3):
            processor.process(block.slice_pulses(i * 32, (i + 1) * 32), session=uninterrupted)
        saved = json.loads(json.dumps(uninterrupted.snapshot(), allow_nan=False))
        state = saved["states"]["snapshots"]
        assert state["version"] == 2
        old = legacy(state)
        assert len(json.dumps(state)) < len(json.dumps(old))
        expected = processor.process(block.slice_pulses(96, 128), session=uninterrupted)
        for representation in (state, old):
            candidate = copy.deepcopy(saved)
            candidate["states"]["snapshots"] = representation
            with processor.session() as resumed:
                resumed.restore(candidate)
                for before, after in zip(
                    state["frames"], resumed.states["snapshots"]["frames"], strict=True
                ):
                    for name in ("data", "validity", "column_indices", "column_values"):
                        wanted = decode_state(before[name])
                        actual = getattr(after, name)
                        assert actual.dtype == wanted.dtype
                        assert actual.tobytes() == wanted.tobytes()
                        assert not actual.flags.writeable
                actual = processor.process(block.slice_pulses(96, 128), session=resumed)
                np.testing.assert_array_equal(actual.rdm.data, expected.rdm.data)
                assert actual.detections == expected.detections
                assert actual.history == expected.history
                for a, b in zip(actual.angle_spectra, expected.angle_spectra, strict=True):
                    np.testing.assert_array_equal(a.power, b.power)


@pytest.mark.parametrize("field", ["data", "validity", "column_indices", "column_values"])
def test_binary_history_rejects_corrupt_arrays(field):
    """单个数组摘要校验不能依赖外层运行器，即使外层重签也拒绝损坏。"""
    processor, block = configured(), capture(frames=1)
    with processor.session() as session:
        processor.process(block, session=session)
        state = session.snapshot()["states"]["snapshots"]
    corrupted = copy.deepcopy(state)
    corrupted["frames"][0][field]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="摘要"):
        processor.steps["snapshots"].restore(corrupted)
    corrupted = copy.deepcopy(state)
    corrupted["frames"][0][field]["shape"][0] += 1
    with pytest.raises(ValueError, match="长度"):
        processor.steps["snapshots"].restore(corrupted)


def test_binary_history_keeps_schema_and_time_checks():
    """存储升级不绕过时间连续性、容量和列坐标检查。"""
    processor, block = configured(), capture(frames=2)
    with processor.session() as session:
        for i in range(2):
            processor.process(block.slice_pulses(i * 32, (i + 1) * 32), session=session)
        saved = session.snapshot()["states"]["snapshots"]
    selector = processor.steps["snapshots"]
    for version in (True, 1.0, 0, 3):
        with pytest.raises(ValueError, match="版本"):
            selector.restore({**saved, "version": version})
    corrupted = copy.deepcopy(saved)
    corrupted["frames"][1]["start_s"] = 0
    with pytest.raises(ValueError, match="时间"):
        selector.restore(corrupted)


def test_checkpoint_metrics_partition_and_zero_without_resume(tmp_path):
    """计时细项为所属阶段子项，不重复累计；从头运行没有恢复费用。"""
    path, processor, block = tmp_path / "state.json", configured(), capture(frames=4)
    run = RadarRun(
        MemorySource(block, block_pulses=7), processor, cpi_pulses=32, checkpoint_path=path
    )
    iterator = run.iter_results()
    next(iterator)
    next(iterator)
    iterator.close()
    parts = ["checkpoint_snapshot_s", "checkpoint_hash_s", "checkpoint_write_s"]
    assert all(run.metrics[k] > 0 for k in parts)
    assert sum(run.metrics[k] for k in parts) <= run.metrics["checkpoint_s"]
    keys = ("restore_load_s", "restore_hash_s", "restore_decode_s", "restore_plugins_s")
    assert all(run.metrics[k] == 0 for k in keys)
    resumed = RadarRun(MemorySource(block), processor, cpi_pulses=32, resume_from=path)
    assert len(list(resumed.iter_results())) == 2
    assert resumed.metrics["restore_load_s"] > 0
    assert resumed.metrics["restore_plugins_s"] > 0
    assert resumed.metrics["restore_prefix_s"] > 0
    # MemorySource 使用 v1 前缀重演，只有直接恢复 v2 才解码采集状态和校验外层摘要。
    assert resumed.metrics["restore_hash_s"] == resumed.metrics["restore_decode_s"] == 0


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_cost_experiment_changes_only_storage_and_checks_complete_products(tmp_path, mode):
    """实验确实写两种格式，公共处理结果一致；直接恢复的各阶段费用显式出现。"""
    scripts = Path(__file__).parents[2] / "examples"
    scale = runpy.run_path(scripts / "42_record_scale.py")
    experiment = runpy.run_path(scripts / "43_checkpoint_cost.py")
    scale["generate"](tmp_path, mode, 8)
    scale["replay"](tmp_path, 8, "baseline", 127, 2)
    for encoding, version in (("legacy", 1), ("binary", 2)):
        for branch, block in (("seed_cache", 127), ("cached", 31)):
            spec = tmp_path / f"{encoding}-{branch}.json"
            spec.write_text(
                json.dumps(
                    dict(
                        mode=mode,
                        cpis=8,
                        branch=branch,
                        block_pulses=block,
                        cache_interval=2,
                        encoding=encoding,
                    )
                )
            )
            experiment["codec_worker"](spec)
            measured = json.loads(spec.with_suffix(".report.json").read_text())
            assert measured["status"] == "completed" and measured["products_equal"]
            assert sum(measured["cost_parts_s"].values()) == pytest.approx(measured["wall_s"])
            assert min(measured["cost_parts_s"].values()) >= 0
            if branch == "cached":
                assert measured["metrics"]["restored_cpis"] == 6
                for key in (
                    "restore_load_s",
                    "restore_hash_s",
                    "restore_decode_s",
                    "restore_plugins_s",
                ):
                    assert measured["metrics"][key] > 0
        files = list((tmp_path / "cache").rglob("cpi_*.json"))
        assert files
        for file in files:
            assert (
                json.loads(file.read_text())["processor"]["states"]["snapshots"]["version"]
                == version
            )
