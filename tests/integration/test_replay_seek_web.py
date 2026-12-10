"""CPI 区间通过 CLI、HTTP 和历史重开使用同一个运行器，保存可复现配置。"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pytest

from radarforge.cli import main
from radarforge.config import DEFAULT_CONFIG


def test_seek_cli_http_history_and_configuration(tmp_path):
    """CLI 完整采集后从工作台定位；更换算法隔离缓存，服务重启仍保留全局索引。"""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from radarforge.webapp import create_app

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["plugins"] = {"clutter": {"kind": "mti", "order": 1}}
    config["processor"]["max_detections"] = 2
    file = tmp_path / "config.json"
    file.write_text(json.dumps(config))
    assert main(["run", str(file), "--output", str(tmp_path / "full")]) == 0
    config["source"] = {
        "kind": "recorded",
        "path": str(tmp_path / "full/capture"),
        "block_pulses": 3,
    }
    config["run"].update(
        start_cpi=2,
        stop_cpi=4,
        checkpoint_directory=str(tmp_path / "cache"),
        checkpoint_interval_cpis=1,
    )

    def execute(client, configuration):
        response = client.post("/api/runs", json=configuration)
        assert response.status_code == 200, response.text
        identity = response.json()["id"]
        with client.websocket_connect(f"/api/runs/{identity}/events") as ws:
            while True:
                state = ws.receive_json()
                if state["status"] in {"completed", "failed"}:
                    break
        assert state["status"] == "completed", state
        deadline = time.monotonic() + 5
        while state["live"] and time.monotonic() < deadline:
            time.sleep(0.01)
            state = client.get(f"/api/runs/{identity}").json()
        assert not state["live"]
        return identity, state

    with TestClient(create_app(tmp_path / "web")) as client:
        check = client.post("/api/validate", json=config)
        assert check.status_code == 200, check.text
        assert check.json()["replay"]["start_cpi"] == 2
        first_id, first = execute(client, config)
        assert first["cpi_indices"] == [2, 3] and first["metrics"]["warmup_cpis"] == 2
        for index in (2, 3):
            expected = np.load(tmp_path / "full" / f"cpi_{index:06d}" / "rdm.npy")
            actual = np.load(Path(first["output"]) / f"cpi_{index:06d}" / "rdm.npy")
            np.testing.assert_array_equal(actual, expected)
        config["run"]["start_cpi"] = 3
        second_id, second = execute(client, config)
        assert second["metrics"]["restored_cpis"] == 3 and second["metrics"]["warmup_cpis"] == 0
        saved = client.get(f"/api/runs/{second_id}/config").json()
        assert saved["run"]["start_cpi"] == 3 and saved["run"]["stop_cpi"] == 4
        config["plugins"]["clutter"]["order"] = 2
        _, changed = execute(client, config)
        assert not changed["metrics"]["replay_cache_hit"] and changed["metrics"]["warmup_cpis"] == 3
        config["run"]["stop_cpi"] = 5
        assert client.post("/api/runs", json=config).status_code == 422
    with TestClient(create_app(tmp_path / "web")) as client:
        state = client.get(f"/api/runs/{second_id}").json()
        assert state["cpi_span"] == {"start": 3, "count": 1}
        assert state["metrics"]["restored_cpis"] == 3
        comparison = client.post(
            "/api/compare",
            json={"left": first_id, "right": second_id, "left_index": 3, "right_index": 3},
        )
        assert comparison.status_code == 200, comparison.text
        assert comparison.json()["rdm_max_abs_difference"] == 0
