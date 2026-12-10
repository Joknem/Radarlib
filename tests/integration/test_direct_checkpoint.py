"""直接采集恢复：绝对时间、滤波/噪声状态、CPI 余量与记录续写。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from tests.integration.test_continuous_receiver import geometry
from tests.integration.test_frontend_recording import StatefulReceiver
from tests.integration.test_joint_noise import configuration

from radarforge import (
    MTI,
    FrontendRecordedSource,
    RadarProcessor,
    RadarRun,
    RecordedSource,
    Scene,
    SNRNoise,
    StreamingSimulationSource,
    WaveformStage,
)
from radarforge.checkpoint import decode_state, encode_state
from radarforge.frontend_stages import PropagationStage
from radarforge.frontend_stream import _hash_value


def read_state(path):
    """读取显式编码供独立计数检查，不调用来源恢复实现。"""
    value = json.loads(path.read_text())
    return value, decode_state(value["acquisition"])


def assert_equal(left, right):
    """同时检查观测、物理坐标、滤波后产品和点迹，避免只比较某个峰。"""
    np.testing.assert_array_equal(left.input_block.data, right.input_block.data)
    np.testing.assert_array_equal(left.input_block.pulse_times_s, right.input_block.pulse_times_s)
    np.testing.assert_array_equal(left.input_block.validity, right.input_block.validity)
    np.testing.assert_array_equal(left.rdm.data, right.rdm.data)
    np.testing.assert_array_equal(left.cfar.threshold_power, right.cfar.threshold_power)
    assert left.detections == right.detections


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("size", [3, 11, 12])
def test_direct_resume_keeps_prefetched_pulses_and_never_replays_physics(
    tmp_path, monkeypatch, mode, size
):
    """分别覆盖小余量、多 CPI 余量和已生成至 EOF；两次恢复保留未指定种子。"""
    radar, scene, frontend, _ = geometry(mode)
    noise = SNRNoise(snr_db=8, reference="window")
    processor = RadarProcessor().with_step("clutter", MTI(1))

    def source(chunk, seed=None):
        return StreamingSimulationSource(
            radar, scene, frontend=frontend, noise=noise, noise_seed=seed, block_pulses=chunk
        )

    first = source(size)
    path = tmp_path / "checkpoint.json"
    iterator = RadarRun(first, processor, cpi_pulses=4, checkpoint_path=path).iter_results()
    observed = [next(iterator)]
    iterator.close()
    saved, acquisition = read_state(path)
    assert saved["schema_version"] == 2
    location = acquisition["source"]["next_pulse"]
    pending = acquisition["assembler"]["pending"]
    assert location == 4 + sum(b["data"].shape[1] for b in pending)
    baseline = list(
        RadarRun(source(12, first.options["noise_seed"]), processor, cpi_pulses=4).iter_results()
    )

    original, generated = PropagationStage.process, []

    def guarded(stage, value, state, context):
        assert context["pulse_start"] >= location, "恢复不能重新传播此前脉冲或重新计算 SNR 前缀"
        generated.extend(
            range(context["pulse_start"], context["pulse_start"] + context["pulse_count"])
        )
        return original(stage, value, state, context)

    monkeypatch.setattr(PropagationStage, "process", guarded)
    second_path = tmp_path / "second.json"
    second = RadarRun(
        source(2), processor, cpi_pulses=4, resume_from=path, checkpoint_path=second_path
    )
    iterator = second.iter_results()
    observed.append(next(iterator))
    iterator.close()
    final = RadarRun(
        source(1), processor, cpi_pulses=4, resume_from=second_path, checkpoint_path=second_path
    )
    observed.extend(final.iter_results())
    assert generated == list(range(location, 12))
    assert second.metrics["restore_prefix_s"] == final.metrics["restore_prefix_s"] == 0
    assert second.metrics["restore_direct_s"] > 0
    assert final.cpi_count == 3
    for a, b in zip(baseline, observed, strict=True):
        assert_equal(a, b)
    assert first.global_noise_reference == final.source.global_noise_reference
    # 相同 CPI 的摘要链与恢复次数、来源块大小无关。
    direct_path = tmp_path / "baseline.json"
    monkeypatch.setattr(PropagationStage, "process", original)
    RadarRun(
        source(5, first.options["noise_seed"]), processor, cpi_pulses=4, checkpoint_path=direct_path
    ).run()
    assert (
        read_state(direct_path)[0]["input_chain_sha256"]
        == read_state(second_path)[0]["input_chain_sha256"]
    )


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_correlated_noise_and_continuous_filter_restore_without_prefix(tmp_path, mode):
    """空间/慢时间相关噪声和跨 PRI FIR 一起恢复，恢复前后仍使用绝对创新索引。"""
    radar, noise, frontend = configuration(mode, statistics=False, pulses=16)

    def source(size):
        return StreamingSimulationSource(
            radar, Scene([]), frontend=frontend, noise=noise, noise_seed=91, block_pulses=size
        )

    baseline = list(RadarRun(source(16), cpi_pulses=4).iter_results())
    checkpoint = tmp_path / "state.json"
    iterator = RadarRun(source(3), cpi_pulses=4, checkpoint_path=checkpoint).iter_results()
    next(iterator)
    iterator.close()
    resumed = list(RadarRun(source(1), cpi_pulses=4, resume_from=checkpoint).iter_results())
    for a, b in zip(baseline[1:], resumed, strict=True):
        assert_equal(a, b)


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_recording_append_resume_and_completed_record_eof(tmp_path, mode):
    """同尾部的距离像和三处 IQ 可继续追加；最终完成标记和回放均有效。"""
    radar, scene, frontend, noise = geometry(mode)
    records = {name: tmp_path / name for name in ("noise", "mixing", "receiver")}
    profile = tmp_path / "profiles"

    def source(size):
        return StreamingSimulationSource(
            radar,
            scene,
            frontend=frontend,
            noise=noise,
            noise_seed=17,
            block_pulses=size,
            record_frontend=records,
            record_boundary=profile,
        )

    checkpoint = tmp_path / "state.json"
    iterator = RadarRun(source(3), cpi_pulses=4, checkpoint_path=checkpoint).iter_results()
    actual = [next(iterator)]
    iterator.close()
    assert all((p / "INCOMPLETE").exists() for p in [profile, *records.values()])
    run = RadarRun(source(5), cpi_pulses=4, resume_from=checkpoint, checkpoint_path=checkpoint)
    actual.extend(run.iter_results())
    assert all(not (p / "INCOMPLETE").exists() for p in [profile, *records.values()])
    for replay in [
        RecordedSource(profile, block_pulses=1),
        *[FrontendRecordedSource(p, block_pulses=2) for p in records.values()],
    ]:
        for a, b in zip(actual, RadarRun(replay, cpi_pulses=4).iter_results(), strict=True):
            assert_equal(a, b)
    # 完成之后从最后的块后状态恢复仅返回 EOF，不追加任何样本。
    eof = RadarRun(source(1), cpi_pulses=4, resume_from=checkpoint)
    assert list(eof.iter_results()) == []
    assert eof.status == "completed" and eof.cpi_count == 3


def test_changed_record_tail_is_rejected_without_overwriting(tmp_path):
    """检查点之后又有新观测落盘时明确拒绝，不隐式截断用户记录。"""
    radar, scene, frontend, noise = geometry()
    path = tmp_path / "iq"

    def source():
        return StreamingSimulationSource(
            radar,
            scene,
            frontend=frontend,
            noise=noise,
            noise_seed=17,
            block_pulses=3,
            record_frontend={"mixing": path},
        )

    checkpoint = tmp_path / "state.json"
    src = source()
    iterator = RadarRun(src, cpi_pulses=4, checkpoint_path=checkpoint).iter_results()
    next(iterator)
    src.read()  # 模拟检查点提交之后、下一次提交之前写入了额外前端块。
    iterator.close()
    before = (path / "chunks.jsonl").read_bytes()
    with pytest.raises(ValueError, match="尾部"):
        RadarRun(source(), cpi_pulses=4, resume_from=checkpoint).run()
    assert (path / "chunks.jsonl").read_bytes() == before


def test_checkpoint_identity_integrity_and_budget_fail_before_propagation(tmp_path, monkeypatch):
    """配置不匹配、损坏余量及不足预算都不能触发新的物理计算。"""
    radar, scene, frontend, noise = geometry()

    def source(**kw):
        return StreamingSimulationSource(
            kw.pop("radar", radar),
            scene,
            frontend=frontend,
            noise=noise,
            noise_seed=kw.pop("noise_seed", 17),
            block_pulses=3,
            **kw,
        )

    checkpoint = tmp_path / "state.json"
    iterator = RadarRun(source(), cpi_pulses=4, checkpoint_path=checkpoint).iter_results()
    next(iterator)
    iterator.close()
    original = checkpoint.read_text()
    monkeypatch.setattr(PropagationStage, "process", lambda *args: pytest.fail("不应传播"))
    for src, message in [
        (source(noise_seed=18), "种子"),
        (source(radar=replace(radar, radar=replace(radar.radar, fc_hz=9e9))), "物理配置"),
    ]:
        with pytest.raises(ValueError, match=message):
            RadarRun(src, cpi_pulses=4, resume_from=checkpoint).run()
    broken = json.loads(original)
    broken["completed_cpis"] = 2
    checkpoint.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="摘要"):
        RadarRun(source(), cpi_pulses=4, resume_from=checkpoint).run()
    # 即使重新计算整文件摘要，不自洽的 CPI 位置也应由语义检查拒绝。
    broken.pop("checkpoint_sha256")
    broken["checkpoint_sha256"] = _hash_value(broken)
    checkpoint.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="余量"):
        RadarRun(source(), cpi_pulses=4, resume_from=checkpoint).run()
    checkpoint.write_text(original + " " * (2 * 1024**2))
    with pytest.raises(ValueError, match="解码工作区"):
        RadarRun(
            source(), cpi_pulses=4, resume_from=checkpoint, memory_budget_bytes=64 * 1024**2
        ).run()


def test_external_stateful_stage_restores_once_without_prepare_or_prefix(tmp_path):
    """可直接恢复的插件不必允许从头重演；restore 负责资源而非先 prepare 再覆盖。"""

    class DirectOnlyReceiver(StatefulReceiver):
        def describe(self):
            return {**super().describe(), "replay_safe": False}

    radar, scene, frontend, noise = geometry()

    def source(stage):
        return StreamingSimulationSource(
            radar,
            scene,
            frontend=frontend.with_step("waveform", WaveformStage()).with_step("receiver", stage),
            noise=noise,
            noise_seed=17,
            block_pulses=3,
        )

    first, second = DirectOnlyReceiver(), DirectOnlyReceiver()
    baseline = list(RadarRun(source(DirectOnlyReceiver()), cpi_pulses=4).iter_results())
    path = tmp_path / "state.json"
    iterator = RadarRun(source(first), cpi_pulses=4, checkpoint_path=path).iter_results()
    next(iterator)
    iterator.close()
    restored = list(RadarRun(source(second), cpi_pulses=4, resume_from=path).iter_results())
    assert (first.prepared, first.restored, first.finished) == (1, 0, 1)
    assert (second.prepared, second.restored, second.finished) == (0, 1, 1)
    for a, b in zip(baseline[1:], restored, strict=True):
        assert_equal(a, b)


def test_completed_record_with_pending_cpis_can_be_checkpointed_again(tmp_path):
    """已保存整条观测但只处理第一 CPI 的检查点仍有余量，恢复不重复追加。"""
    radar, scene, frontend, noise = geometry()
    path, checkpoint = tmp_path / "mixing", tmp_path / "state.json"

    def source(size):
        return StreamingSimulationSource(
            radar,
            scene,
            frontend=frontend,
            noise=noise,
            noise_seed=4,
            block_pulses=size,
            record_frontend={"mixing": path},
        )

    iterator = RadarRun(source(12), cpi_pulses=4, checkpoint_path=checkpoint).iter_results()
    next(iterator)
    earlier = checkpoint.read_bytes()
    expected = list(iterator)
    index = (path / "chunks.jsonl").read_bytes()
    checkpoint.write_bytes(earlier)
    continued = list(
        RadarRun(
            source(1), cpi_pulses=4, resume_from=checkpoint, checkpoint_path=checkpoint
        ).iter_results()
    )
    for a, b in zip(expected, continued, strict=True):
        assert_equal(a, b)
    assert index == (path / "chunks.jsonl").read_bytes()


def test_direct_recovery_budget_accounts_for_checkpoint_copies(tmp_path):
    """预算明确包含状态序列化副本；改变可用预算不能改变物理采样或结果。"""
    radar, scene, frontend, noise = geometry()

    def source(size):
        return StreamingSimulationSource(
            radar, scene, frontend=frontend, noise=noise, noise_seed=4, block_pulses=size
        )

    expected = list(RadarRun(source(12), cpi_pulses=4).iter_results())
    path = tmp_path / "state.json"
    first = RadarRun(
        source(3), cpi_pulses=4, checkpoint_path=path, memory_budget_bytes=48 * 1024**2
    )
    iterator = first.iter_results()
    next(iterator)
    iterator.close()
    assert first.resource_plan["terms_bytes"]["checkpoint_serialization"] > 0
    second = RadarRun(source(1), cpi_pulses=4, resume_from=path, memory_budget_bytes=64 * 1024**2)
    for a, b in zip(expected[1:], second.iter_results(), strict=True):
        assert_equal(a, b)


def test_state_codec_preserves_binary_values_and_checks_checksum():
    """复杂状态不使用 pickle；包括非连续复数数组、元组、标量和空数组。"""
    value = {
        "iq": (np.arange(20) * (1 + 2j)).astype("complex64")[::2],
        "tuple": (np.int64(8), 2j),
        "empty": np.empty((2, 0)),
    }
    encoded = encode_state(value)
    result = decode_state(json.loads(json.dumps(encoded)))
    np.testing.assert_array_equal(value["iq"], result["iq"])
    assert result["iq"].dtype == np.complex64 and result["tuple"] == (8, 2j)
    assert result["empty"].shape == (2, 0)
    broken = copy.deepcopy(encoded)
    broken["items"]["iq"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="摘要"):
        decode_state(broken)
    with pytest.raises(TypeError, match="隐式保存"):
        encode_state(object())


@pytest.mark.parametrize("entry", ["cli", "web"])
@pytest.mark.parametrize("record", [False, True])
def test_cli_and_workbench_resume_preserve_recording_choice(tmp_path, entry, record):
    """恢复入口不能把已有采集重定向到新输出目录，也不能凭空启用记录。"""
    from radarforge.cli import main
    from radarforge.config import DEFAULT_CONFIG, build_run

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 64
    config["source"] = {"kind": "simulation", "streaming": True, "block_pulses": 7}
    config["processor"]["max_detections"] = 2
    if record:
        config["source"]["record_boundary"] = str(tmp_path / "capture")
    config["run"]["checkpoint_path"] = str(tmp_path / "state.json")
    iterator = build_run(config).iter_results()
    next(iterator)
    iterator.close()
    config["run"]["resume_from"] = config["run"]["checkpoint_path"]
    config["source"]["block_pulses"] = 3
    if entry == "cli":
        file = tmp_path / "resume.json"
        file.write_text(json.dumps(config))
        output = tmp_path / "cli"
        assert main(["run", str(file), "--output", str(output)]) == 0
        status = json.loads((output / "status.json").read_text())
    else:
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from radarforge.webapp import create_app

        with TestClient(create_app(tmp_path / "web")) as client:
            response = client.post("/api/runs", json=config)
            assert response.status_code == 200, response.text
            identity = response.json()["id"]
            with client.websocket_connect(f"/api/runs/{identity}/events") as ws:
                while True:
                    status = ws.receive_json()
                    if status["status"] in {"completed", "failed"}:
                        break
            assert status["capture"] == config["source"].get("record_boundary")
            output = tmp_path / "web" / identity
    assert status["status"] == "completed", status
    assert status["cpi_count"] == 2
    assert status["metrics"]["restore_prefix_s"] == 0
    if record:
        assert not (tmp_path / "capture" / "INCOMPLETE").exists()
    from radarforge.workbench import SavedRun

    assert SavedRun(output).state()["capture"] == config["source"].get("record_boundary")
