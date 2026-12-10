"""命令行与浏览器服务的同一运行入口验收。"""

import copy
import json
import subprocess
import time

import numpy as np
import pytest

from radarforge.cli import main
from radarforge.config import DEFAULT_CONFIG


def test_offline_views_import_without_optional_http_dependencies(tmp_path):
    """离线显示查询可在核心环境导入；仅启动 HTTP 服务需要可选依赖。"""
    script = """
import importlib.abc
import sys
class NoHttpDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'fastapi', 'starlette'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, NoHttpDependencies())
from radarforge.webapp import compare_view, create_app, result_view, snapshot_view
assert all(callable(f) for f in (compare_view, result_view, snapshot_view))
try:
    create_app(sys.argv[1])
except ImportError as error:
    assert 'uv sync --extra ui' in str(error)
else:
    raise AssertionError('缺 UI 依赖必须明确失败')
"""
    subprocess.run(["uv", "run", "--no-sync", "python", "-c", script, str(tmp_path)], check=True)


def test_cli_roundtrip(tmp_path, capsys):
    """命令行配置→仿真→保存→回放，复用相同处理配置。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 32
    config["processor"]["max_detections"] = 2
    file = tmp_path / "config.json"
    file.write_text(json.dumps(config))
    assert main(["validate", str(file)]) == 0
    assert main(["run", str(file), "--output", str(tmp_path / "simulation")]) == 0
    config["source"] = {
        "kind": "recorded",
        "path": str(tmp_path / "simulation" / "capture"),
        "block_pulses": 3,
    }
    file.write_text(json.dumps(config))
    assert main(["run", str(file), "--output", str(tmp_path / "replay")]) == 0
    left = np.load(tmp_path / "simulation" / "cpi_000000" / "rdm.npy")
    right = np.load(tmp_path / "replay" / "cpi_000000" / "rdm.npy")
    np.testing.assert_array_equal(left, right)
    assert main(["inspect", str(tmp_path / "replay")]) == 0
    assert "completed" in capsys.readouterr().out


def test_web_run_inspect_and_replay(tmp_path):
    """HTTP 配置、WebSocket 状态、单元查询和标准回放端到端。"""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from radarforge.webapp import create_app

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 32
    config["processor"]["max_detections"] = 2
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/assets/plotly.min.js").status_code == 200
        assert client.post("/api/validate", json=config).status_code == 200
        start = client.post("/api/runs", json=config)
        assert start.status_code == 200, start.text
        identity = start.json()["id"]
        with client.websocket_connect(f"/api/runs/{identity}/events") as ws:
            while True:
                state = ws.receive_json()
                if state["status"] in {"completed", "failed"}:
                    break
        assert state["status"] == "completed", state
        product = client.get(f"/api/runs/{identity}/results/0").json()
        assert product["detections"]
        point = product["detections"][0]
        detail = client.get(
            f"/api/runs/{identity}/results/0/snapshot",
            params={"d": point["doppler_bin"], "r": point["range_bin"]},
        )
        assert detail.status_code == 200, detail.text
        assert len(detail.json()["phase_rad"]) == 8
        assert len(detail.json()["angles_deg"]) > 1
        assert detail.json()["snapshot_scope"] == "rdm_cell"
        assert client.get(f"/api/runs/{identity}/config").status_code == 200
        # 最终状态发布与工作线程退出之间有很短的保存窗口。
        for _ in range(100):
            config["source"] = {"kind": "recorded", "path": state["capture"]}
            response = client.post("/api/runs", json=config)
            if response.status_code != 409:
                break
            time.sleep(0.01)
        assert response.status_code == 200, response.text
        replay_id = response.json()["id"]
        with client.websocket_connect(f"/api/runs/{replay_id}/events") as ws:
            while ws.receive_json()["status"] not in {"completed", "failed"}:
                pass
        replay = client.get(f"/api/runs/{replay_id}/results/0").json()
        assert replay["power_db"] == product["power_db"]
        assert replay["detections"] == product["detections"]
