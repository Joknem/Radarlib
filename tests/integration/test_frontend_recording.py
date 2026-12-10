"""前端实际观测的文件续算、状态、完整性及共同运行入口验收。"""

import copy
import json
import time
from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    FMCWRadar,
    FrontendPipeline,
    FrontendRecordedSource,
    MatchedFilterStage,
    MemorySource,
    PointTarget,
    PulsedLFMRadar,
    RadarRun,
    ReceiverChain,
    ReceiverStage,
    Scene,
    SNRNoise,
    WaveformStage,
    load_frontend_record,
    save_frontend_record,
)
from radarforge.cli import main
from radarforge.config import DEFAULT_CONFIG, build_run, validate_config
from radarforge.stages import StatelessStage


def acquisition(mode="pd", frontend=None):
    """有限含噪采集，接收 FIR 使距离处理必须传播非对角协方差。"""
    radar = (
        PulsedLFMRadar(10e9, 1e6, 2e-6, 32e-6, 16, 4e6, 64)
        if mode == "pd"
        else FMCWRadar(10e9, 2e6, 16e-6, 32e-6, 16, 4e6)
    )
    front = frontend or FrontendPipeline().with_step(
        "receiver", ReceiverStage(ReceiverChain(taps=(0.25, 0.5, 0.25)))
    )
    return radar.simulate(
        Scene([PointTarget(300, radial_velocity_mps=3)]),
        frontend=front,
        retain_frontend=True,
        noise=SNRNoise(snr_db=5, reference="fixed", reference_power=1, power_unit="normalized"),
        noise_seed=41,
    )


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("boundary", ["noise", "mixing", "receiver"])
def test_all_observation_boundaries_roundtrip_and_independent_evaluation(tmp_path, mode, boundary):
    """三处真实 IQ 保存后续算逐样本一致；删除评估不改变正常处理。"""
    result = acquisition(mode)
    path = save_frontend_record(
        tmp_path / "capture", result.frontend_captures[boundary], include_evaluation=True
    )
    loaded = load_frontend_record(path, read_evaluation=True)
    np.testing.assert_array_equal(loaded.block.data, result.frontend_checkpoints[boundary].data)
    assert not loaded.block.data.flags.writeable
    resumed = FrontendPipeline().resume(loaded, process_doppler=True)
    np.testing.assert_array_equal(resumed.range_profiles.data, result.range_profiles.data)
    np.testing.assert_array_equal(resumed.rdm.data[0], result.rdm.data)
    label = "range_compressed" if mode == "pd" else "range_fft"
    np.testing.assert_allclose(
        resumed.components[label].expected_noise_power,
        np.broadcast_to(
            result.components[label].expected_noise_power, resumed.range_profiles.data.shape
        ),
    )
    assert resumed.snr_reports[label].expected_snr_db == pytest.approx(
        result.snr_reports[label].expected_snr_db
    )
    (path / "evaluation.json").unlink()
    assert load_frontend_record(path).components is None
    normal = FrontendPipeline().resume(load_frontend_record(path), process_doppler=True)
    np.testing.assert_array_equal(normal.rdm.data, resumed.rdm.data)
    assert normal.snr_reports == {}
    assert "scene" not in loaded.description


@pytest.mark.parametrize("old_version", ["1", "999"])
def test_range_implementation_version_requires_explicit_reprocessing(old_version):
    """新节点按真实版本自动恢复；旧版本记录需显式替换，不猜测数值实现兼容。"""
    from radarforge.data import plain

    original = acquisition()
    capture = original.frontend_captures["receiver"]
    assert capture.description["steps"]["range"]["version"] == "2"
    description = plain(capture.description)
    description["steps"]["range"]["version"] = old_version
    changed = replace(capture, description=description)
    with pytest.raises(ValueError, match="显式提供兼容插件"):
        FrontendPipeline().resume(changed)
    processed = FrontendPipeline().with_step("range", MatchedFilterStage()).resume(changed)
    np.testing.assert_array_equal(processed.range_profiles.data, original.range_profiles.data)


def test_recorded_source_cpi_and_replaced_range_are_source_independent(tmp_path, capsys):
    """一份保存的 IQ 可改脉压窗；内存、文件来源和传输粒度共用后端。"""
    original = acquisition()
    path = save_frontend_record(tmp_path / "raw", original.frontend_captures["receiver"])
    front = FrontendPipeline().with_step(
        "range", MatchedFilterStage(window="hann", normalization="unit_response")
    )
    changed = front.resume(load_frontend_record(path)).range_profiles
    assert not np.allclose(changed.data, original.range_profiles.data)
    expected = list(RadarRun(MemorySource(changed), cpi_pulses=8).iter_results())
    for size in (3, 7, 16):
        actual = list(
            RadarRun(
                FrontendRecordedSource(path, frontend=front, block_pulses=size), cpi_pulses=8
            ).iter_results()
        )
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
            assert a.detections == b.detections
    config = {
        "source": {"kind": "frontend_recorded", "path": str(path)},
        "frontend": {
            "range": {"kind": "matched_filter", "window": "hann", "normalization": "unit_response"}
        },
        "run": {"cpi_pulses": 8},
    }
    assert validate_config(config)["frontend_preflight"]["resumed_from"] == "receiver"
    actual = list(build_run(config).iter_results())
    np.testing.assert_array_equal(actual[0].rdm.data, expected[0].rdm.data)
    assert main(["inspect", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["saved_boundary"] == "receiver"
    with pytest.raises(ValueError, match="已完成步骤"):
        FrontendPipeline().with_step("receiver", ReceiverStage()).resume(load_frontend_record(path))


def test_configuration_saves_frontend_and_preserves_complex64(tmp_path):
    """配置运行保留实际前端观测，文件保存不把输入 complex64 自动扩成双精度。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["source"]["record_frontend"] = {"receiver": "raw"}
    run = build_run(config, base_dir=tmp_path)
    run.run()
    loaded = load_frontend_record(tmp_path / "raw")
    small = replace(loaded, block=replace(loaded.block, data=loaded.block.data.astype("complex64")))
    path = save_frontend_record(tmp_path / "float32", small)
    assert load_frontend_record(path).block.data.dtype == np.dtype("complex64")
    np.testing.assert_array_equal(load_frontend_record(path).block.data, small.block.data)


class StatefulReceiver(StatelessStage):
    """验收插件：相邻脉冲记忆和绝对索引调相，要求恢复块开始之前的状态。"""

    def __init__(self):
        self.prepared = self.restored = self.finished = 0

    def describe(self):
        return {
            **super().describe(),
            "stateful": True,
            "checkpoint": True,
            "replay_safe": True,
            "partition_invariant": True,
            "contract": {"input": "processing_iq", "output": "receiver_samples"},
        }

    def prepare(self, context):
        self.prepared += 1
        return {"last": None}

    def snapshot(self, state):
        return copy.deepcopy(state)

    def restore(self, state):
        self.restored += 1
        return state

    def process(self, block, state, context):
        assert not {"scene", "noise", "radar"} & set(context)
        values = block.data.copy()
        for p in range(values.shape[1]):
            if state["last"] is not None:
                values[:, p] += 0.25 * state["last"]
            state["last"] = block.data[:, p].copy()
            values[:, p] *= np.exp(0.17j * (context["pulse_start"] + p))
        return ReceiverStage().process(block.with_data(values, operation="stateful"), None, context)

    def finish(self, state, context):
        self.finished += 1


def test_mid_acquisition_snapshot_absolute_index_and_resource_lifecycle(tmp_path):
    """恢复不用重演前缀，也不先分配一个立即被覆盖的 prepare 状态。"""
    stage = StatefulReceiver()
    front = FrontendPipeline().with_step("receiver", stage)
    radar = PulsedLFMRadar(10e9, 1e6, 2e-6, 32e-6, 16, 4e6, 64)
    with front.session(radar, Scene([PointTarget(300)])) as session:
        session.acquire(pulse_start=0, pulse_count=8, retain_frontend=True)
        result = session.acquire(pulse_start=8, pulse_count=8, retain_frontend=True)
    path = save_frontend_record(tmp_path / "chunk", result.frontend_captures["mixing"])
    capture = load_frontend_record(path)
    assert capture.pulse_start == 8
    with pytest.raises(ValueError, match="显式提供"):
        FrontendPipeline().resume(capture)
    resumed = front.resume(capture)
    np.testing.assert_array_equal(result.range_profiles.data, resumed.range_profiles.data)
    assert (stage.prepared, stage.restored, stage.finished) == (1, 1, 2)
    with pytest.raises(ValueError, match="可恢复状态"):
        front.resume(replace(capture, states={}))
    assert stage.prepared == 1  # 缺状态在执行任何 prepare 前失败。


def test_discrete_reference_codec_and_explicit_custom_decoder(tmp_path):
    """离散波形保留插值策略；自定义参考只通过显式编码/解码器恢复。"""
    front = FrontendPipeline().with_step(
        "waveform", WaveformStage((1, 1j, -1, -1j, 1, 1j, -1, -1j), 4e6, "zero_order")
    )
    result = acquisition(frontend=front)
    path = save_frontend_record(tmp_path / "discrete", result.frontend_captures["noise"])
    resumed = FrontendPipeline().resume(load_frontend_record(path))
    np.testing.assert_array_equal(resumed.range_profiles.data, result.range_profiles.data)
    capture = result.frontend_captures["noise"]

    class CustomWave:
        def evaluate(self, t):
            return capture.transmission.waveform.evaluate(t)

    custom = replace(capture, transmission=replace(capture.transmission, waveform=CustomWave()))
    with pytest.raises(ValueError, match="reference_encoder"):
        save_frontend_record(tmp_path / "missing", custom)
    assert not (tmp_path / "missing").exists()
    path = save_frontend_record(
        tmp_path / "custom",
        custom,
        reference_encoder=lambda w, p: {"codec": "user_v1", "payload": [1, 2]},
    )
    with pytest.raises(ValueError, match="显式提供解码器"):
        load_frontend_record(path)
    loaded = load_frontend_record(
        path,
        reference_decoders={
            "user_v1": lambda payload: (custom.transmission.waveform, custom.transmission.pulse)
        },
    )
    np.testing.assert_array_equal(
        FrontendPipeline().resume(loaded).range_profiles.data, result.range_profiles.data
    )


def test_incomplete_corrupt_and_existing_records_are_rejected(tmp_path):
    """有完成标记仍逐个校验数组，未完成和已存在目录不能冒充正常记录。"""
    capture = acquisition().frontend_captures["receiver"]
    path = save_frontend_record(tmp_path / "raw", capture)
    with pytest.raises(FileExistsError):
        save_frontend_record(path, capture)
    (path / "INCOMPLETE").touch()
    with pytest.raises(ValueError, match="尚未完成"):
        load_frontend_record(path)
    (path / "INCOMPLETE").unlink()
    array = next(path.glob("array_*.npy"))
    array.write_bytes(array.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="完整性"):
        load_frontend_record(path)


@pytest.mark.parametrize("streaming", [False, True])
def test_workbench_frontend_resume_comparison_and_history(tmp_path, streaming):
    """HTTP 运行同一前端记录的两种脉压；重启后按观测摘要比较，拒绝不同噪声。"""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from radarforge.webapp import compare_view, create_app
    from radarforge.workbench import SavedRun

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 32
    config["source"].update(streaming=streaming, block_pulses=5)
    config["source"]["record_frontend"] = {"receiver": str(tmp_path / "raw")}
    states = []
    with TestClient(create_app(tmp_path / "runs")) as client:
        for changed in (False, True):
            if changed:
                config["source"] = {"kind": "frontend_recorded", "path": str(tmp_path / "raw")}
                config["frontend"] = {"range": {"kind": "matched_filter", "window": "hann"}}
            assert client.post("/api/validate", json=config).status_code == 200
            for _ in range(100):
                response = client.post("/api/runs", json=config)
                if response.status_code != 409:
                    break
                time.sleep(0.01)
            assert response.status_code == 200, response.text
            identity = response.json()["id"]
            with client.websocket_connect(f"/api/runs/{identity}/events") as ws:
                while True:
                    state = ws.receive_json()
                    if state["status"] in {"completed", "failed"}:
                        break
            assert state["status"] == "completed", state
            states.append((identity, state))
        comparison = client.post(
            "/api/compare",
            json={
                "left": states[0][0],
                "right": states[1][0],
                "left_index": 0,
                "right_index": 0,
            },
        )
        assert comparison.status_code == 200, comparison.text
        report = comparison.json()
        assert report["input_boundary"] == "receiver" and not report["range_input_equal"]
        assert report["rdm_max_abs_difference"] > 1
        assert states[1][1]["capture_kind"] == "frontend_recorded"
    original, changed = [SavedRun(state["output"]) for _, state in states]
    assert changed.state()["capture_kind"] == "frontend_recorded"
    assert compare_view(original, changed, 0, 0)["input_boundary"] == "receiver"
    other = copy.deepcopy(DEFAULT_CONFIG)
    other["radar"]["n_pulses"] = 32
    other["simulation"]["noise_seed"] += 1
    other["source"]["record_frontend"] = {"receiver": str(tmp_path / "other_raw")}
    build_run(other, output=tmp_path / "other").run()
    with pytest.raises(ValueError, match="不能作为同输入"):
        compare_view(original, SavedRun(tmp_path / "other"), 0, 0)
