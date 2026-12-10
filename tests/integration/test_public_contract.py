"""配置版本、公开会话生命周期与旧记录消费者的兼容验收。"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    MemorySource,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    RecordedSource,
    Scene,
    load_frontend_record,
    save_recording,
)
from radarforge.config import DEFAULT_CONFIG, build_run, normalize_config, validate_config


@pytest.fixture
def observation():
    """真实 PD 产生两 CPI，保持旧单通道入口与新的三维数据布局。"""
    radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160)
    return radar.acquire(Scene([PointTarget(300, 4)])).range_profiles


def test_unversioned_configuration_same_input_result_and_stamped_snapshot(tmp_path):
    """旧 JSON 不需用户迁移；新快照显式版本化且不改变实际观测。"""
    old = copy.deepcopy(DEFAULT_CONFIG)
    old.pop("config_version")
    old["radar"]["n_pulses"] = 32
    before = copy.deepcopy(old)
    normalized = normalize_config(old)
    assert old == before and normalized["config_version"] == 1
    normalized["radar"]["n_pulses"] = 64
    assert old["radar"]["n_pulses"] == 32
    direct = list(build_run(old, output=tmp_path / "legacy").iter_results())
    current = list(build_run({**old, "config_version": 1}).iter_results())
    np.testing.assert_array_equal(direct[0].range_profiles.data, current[0].range_profiles.data)
    np.testing.assert_array_equal(direct[0].rdm.data, current[0].rdm.data)
    assert direct[0].detections == current[0].detections
    saved = json.loads((tmp_path / "legacy/config_snapshot.json").read_text())
    assert saved["config_version"] == 1
    assert validate_config(old)["config_version"] == 1


@pytest.mark.parametrize("version", [True, 1.0, "1", None, 0, 2])
def test_bad_config_version_rejected_before_import_or_output(tmp_path, monkeypatch, version):
    """未来版本和错误类型不能按当前默认解释，也不能先运行用户模块。"""
    from radarforge import config as module

    def unexpected_import(*args):
        raise AssertionError("结构错误的配置不应导入插件")

    monkeypatch.setattr(module.importlib, "import_module", unexpected_import)
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["config_version"] = version
    config["plugins"] = {"detector": "user_package:detect"}
    with pytest.raises(ValueError, match="config_version"):
        build_run(config, output=tmp_path / "never-created")
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize(
    "update,field",
    [
        ({"processor": []}, "processor"),
        ({"targets": [1]}, "targets"),
        ({"plugins": {"angl": "some_module:estimate"}}, "plugins.angl"),
        ({"plugins": {"angle": 2}}, "plugins.angle"),
        ({"frontend": {"receiver": "missing_symbol"}}, "frontend.receiver"),
        ({"frontend": {"receiver": {"taps": [1]}}}, "frontend.receiver.kind"),
        ({"unknown_section": {}}, "未知配置字段"),
    ],
)
def test_structural_config_errors_are_actionable(update, field):
    """CLI/HTTP 共用 ValueError，不把用户输入错误泄漏成 AttributeError 或 500。"""
    with pytest.raises(ValueError, match=field):
        build_run({**DEFAULT_CONFIG, **update})


def test_http_invalid_structure_is_422_without_output(tmp_path):
    """实际工作台入口显示结构问题，配置加载不运行外部插件。"""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from radarforge.webapp import create_app

    with TestClient(create_app(tmp_path / "runs")) as client:
        for config in [
            {**DEFAULT_CONFIG, "config_version": 2},
            {**DEFAULT_CONFIG, "plugins": {"angle": 123}},
        ]:
            for endpoint in ("/api/validate", "/api/runs"):
                response = client.post(endpoint, json=config)
                assert response.status_code == 422, response.text
                assert response.json()["detail"]
        assert client.get("/api/config").json()["config_version"] == 1
        assert not client.get("/api/runs").json()["runs"]


class Counter:
    """外部有状态节点，用观测增益证明会话复用并记录资源释放。"""

    def __init__(self, fail_finish=False):
        self.closed = []
        self.fail_finish = fail_finish

    def describe(self):
        return {"implementation": "user:Counter", "version": "1", "stateful": True}

    def prepare(self, context):
        return {"count": 0}

    def process(self, block, state, context):
        state["count"] += 1
        return block.with_data(block.data * state["count"])

    def finish(self, state, context):
        self.closed.append(state["count"])
        if self.fail_finish:
            raise RuntimeError("user finish error")


def test_public_session_context_reuses_state_and_releases_on_exception(observation):
    """with 内累积、不同 with 隔离；用户异常原样传播，关闭后的会话不再可用。"""
    node = Counter()
    processor = RadarProcessor().with_step("calibration", node)
    with pytest.raises(LookupError, match="user error"):
        with processor.session() as session:
            processor.process(observation.slice_pulses(0, 16), session=session)
            result = processor.process(observation.slice_pulses(16, 32), session=session)
            np.testing.assert_array_equal(result.range_profiles.data, observation.data[:, 16:] * 2)
            raise LookupError("user error")
    assert session.closed and node.closed == [2]
    session.close()
    assert node.closed == [2]
    with pytest.raises(ValueError, match="关闭"):
        with session:
            pass
    with pytest.raises(ValueError, match="关闭"):
        processor.process(observation, session=session)
    with processor.session() as new_session:
        result = processor.process(observation, session=new_session)
        np.testing.assert_array_equal(result.range_profiles.data, observation.data)
    assert node.closed == [2, 1]


def test_context_finish_error_still_releases_other_nodes():
    """资源释放异常必须上报，同时关闭其他节点；不能留下继续使用的会话。"""
    first, second = Counter(fail_finish=True), Counter()
    processor = RadarProcessor().with_step("calibration", first).with_step("clutter", second)
    with pytest.raises(RuntimeError, match="插件结束失败"):
        with processor.session() as session:
            pass
    assert session.closed and first.closed == [0] and second.closed == [0]


@pytest.mark.parametrize("version", [True, 1.0, "1", 3])
def test_versions_are_integers_and_unknown_schemas_reject(tmp_path, observation, version):
    """Python 的 True==1 不表示它是合法协议版本，三个输入边界均需拒绝。"""
    with pytest.raises(ValueError, match="schema_version"):
        replace(observation, schema_version=version)
    folder = save_recording(tmp_path / "capture", [observation])
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["schema_version"] = version
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="版本"):
        RecordedSource(folder).describe()
    # 前端先检查版本，不需要尝试读取不存在的观测文件。
    manifest["format"] = "radarforge-frontend"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="版本"):
        load_frontend_record(folder)


def test_old_recording_schema_and_checkpoint_identity_remain_readable(tmp_path, observation):
    """v1 内嵌块清单可迁移成 v2；配置语法版本不改变算法执行身份。"""
    folder = save_recording(tmp_path / "v1", [observation], block_pulses=7)
    entries = [json.loads(s) for s in (folder / "blocks.jsonl").read_text().splitlines()]
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "format": "radarforge-recording",
                "schema_version": 1,
                "complete": True,
                "blocks": entries,
                "metadata": {},
            }
        )
    )
    source = RecordedSource(folder, block_pulses=3)
    processor = RadarProcessor()
    checkpoint = tmp_path / "state.json"
    original = list(
        RadarRun(
            MemorySource(observation),
            processor,
            cpi_pulses=16,
            checkpoint_path=checkpoint,
        ).iter_results()
    )
    replay = list(RadarRun(source, processor, cpi_pulses=16).iter_results())
    for a, b in zip(original, replay, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
        assert a.detections == b.detections
    saved = json.loads(checkpoint.read_text())
    assert saved["schema_version"] == 1 and saved["processor"]["identity"]["pipeline_version"] == 2
    resumed = RadarRun(source, processor, cpi_pulses=16, resume_from=checkpoint)
    assert list(resumed.iter_results()) == [] and resumed.cpi_count == 2
    saved["schema_version"] = True
    checkpoint.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="schema"):
        list(RadarRun(source, processor, cpi_pulses=16, resume_from=checkpoint).iter_results())


def test_future_frontend_contract_and_saved_result_are_not_guessed(tmp_path):
    """前端续算与界面解释分别核对各自版本；读取原始 JSON 不等于兼容。"""
    radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 16, 8e6, 160)
    capture = radar.acquire(Scene([PointTarget(300)]), retain_frontend=True).frontend_captures[
        "receiver"
    ]
    with pytest.raises(ValueError, match="frontend_version"):
        replace(capture, description={**capture.description, "frontend_version": 2})
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from radarforge.webapp import create_app, result_view, snapshot_view
    from radarforge.workbench import SavedRun

    for version in (True, 1.0, 3):
        (tmp_path / "result.json").write_text(json.dumps({"schema_version": version}))
        for call in (lambda: result_view(tmp_path), lambda: snapshot_view(tmp_path, 0, 0, {})):
            with pytest.raises(ValueError, match="schema_version"):
                call()  # 版本检查发生在访问任何数组之前。
        (tmp_path / "run.json").write_text("{}")
        (tmp_path / "status.json").write_text(json.dumps({"schema_version": version}))
        with pytest.raises(ValueError, match="schema_version"):
            SavedRun(tmp_path).state()
    catalog = tmp_path / "catalog"
    future = catalog / "future"
    future.mkdir(parents=True)
    (future / "run.json").write_text("{}")
    (future / "status.json").write_text('{"schema_version": 3}')
    with TestClient(create_app(catalog)) as client:
        assert client.get("/api/runs").json()["runs"][0]["status"] == "unreadable"
        response = client.get("/api/runs/future")
        assert response.status_code == 422 and "schema_version" in response.json()["detail"]
        with client.websocket_connect("/api/runs/future/events") as socket:
            with pytest.raises(WebSocketDisconnect) as error:
                socket.receive_json()
            assert error.value.code == 1008
