"""持久实验管理与同输入算法对比的产品流程验收。"""

import copy
import json
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from radarforge.config import DEFAULT_CONFIG, build_run, load_config
from radarforge.webapp import create_app
from radarforge.workbench import SavedRun


def run_job(client, config):
    """等待有限测试实验完成，覆盖最终状态与线程退出之间的保存窗口。"""
    for _ in range(200):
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
    return identity, state


def small_config():
    """两 CPI、八通道配置；足够检查相位、算法替换和历史导航。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 64
    config["processor"]["max_detections"] = 2
    return config


def test_history_survives_restart_and_comparison_checks_observations(tmp_path):
    """重建整个服务后，旧 IQ/配置/角度可查；不同噪声实现拒绝作为同输入。"""
    config = small_config()
    root = tmp_path / "runs"
    with TestClient(create_app(root)) as client:
        original, state = run_job(client, config)
        config["source"] = {"kind": "recorded", "path": state["capture"], "block_pulses": 7}
        config["plugins"] = {"angle": {"kind": "angle", "algorithm": "music", "n_sources": 1}}
        other, _ = run_job(client, config)
    with TestClient(create_app(root)) as client:
        history = client.get("/api/runs").json()["runs"]
        assert {item["id"] for item in history} == {original, other}
        assert all(item["status"] == "completed" and not item["live"] for item in history)
        assert client.get(f"/api/runs/{other}").json()["cpi_indices"] == [0, 1]
        restored = client.get(f"/api/runs/{other}/config").json()
        assert restored["plugins"]["angle"]["algorithm"] == "music"
        assert (
            client.post(f"/api/runs/{other}/control", json={"action": "resume"}).status_code == 409
        )
        request = {"left": original, "right": other, "left_index": 0, "right_index": 0}
        response = client.post("/api/compare", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["same_input"] and result["rdm_max_abs_difference"] == 0
        assert result["detection_mask_equal"] and result["threshold_equal"]
        assert result["left"]["snapshot"]["n_snapshots"] == 1
        assert result["right"]["snapshot"]["n_snapshots"] == 32
        assert result["warnings"]  # 不能把快拍范围差异掩盖成纯算法优势。
        assert max(result["right"]["snapshot"]["relative_angle_db"]) == 0
        assert client.post("/api/compare", json={**request, "right_index": 1}).status_code == 422
        different = small_config()
        different["simulation"]["noise_seed"] += 1
        changed, _ = run_job(client, different)
        rejected = client.post("/api/compare", json={**request, "right": changed})
        assert rejected.status_code == 422 and "IQ" in rejected.json()["detail"]
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/style.css").status_code == 200


def test_external_import_and_incomplete_history(tmp_path):
    """索引不移动外部数据；中断运行保留完整 CPI；损坏记录不拖垮列表。"""
    output = tmp_path / "external"
    config = small_config()
    build_run(config, output=output).run()
    original = (output / "cpi_000001/rdm.npy").read_bytes()
    # 模拟进程在提交最终状态前退出，且仅后缀结果可用的恢复目录。
    (output / "status.json").unlink()
    (output / "cpi_000000/result.json").unlink()
    root = tmp_path / "catalog"
    with TestClient(create_app(root)) as client:
        response = client.post("/api/runs/import", json={"path": str(output)})
        assert response.status_code == 200, response.text
        identity = response.json()["id"]
        assert response.json()["status"] == "interrupted"
        assert response.json()["cpi_indices"] == [1]
        assert client.get(f"/api/runs/{identity}/results/0").status_code == 404
        assert client.get(f"/api/runs/{identity}/results/1").status_code == 200
    with TestClient(create_app(root)) as client:
        assert client.get(f"/api/runs/{identity}").status_code == 200
        broken = root / "broken"
        broken.mkdir()
        (broken / "run.json").write_text("{")
        rows = client.get("/api/runs").json()["runs"]
        assert any(row["id"] == "broken" and row["status"] == "unreadable" for row in rows)
        assert client.get("/api/runs/unknown").status_code == 404
    assert (output / "cpi_000001/rdm.npy").read_bytes() == original


def test_legacy_status_without_schema_version_remains_readable(tmp_path):
    """读取版本字段加入前的历史摘要，但不放宽显式版本校验。"""
    output = tmp_path / "legacy"
    output.mkdir()
    (output / "run.json").write_text(json.dumps({"cpi_pulses": 4}))
    (output / "status.json").write_text(
        json.dumps({"status": "completed", "cpi_count": 0, "dropped_tail_pulses": 0})
    )

    state = SavedRun(output).state()
    assert state["status"] == "completed"
    assert state["cpi_count"] == 0


def test_load_configuration_resolves_paths_without_executing_plugins(tmp_path):
    """文件加载只解析 JSON/TOML；相对路径锚定配置所在目录。"""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    file = config_dir / "replay.TOML"
    file.write_text(
        '[source]\nkind="recorded"\npath="../capture"\n'
        '[run]\ncpi_pulses=32\n[plugins]\nangle="does_not_exist:Angle"\n'
    )
    with TestClient(create_app(tmp_path / "runs")) as client:
        response = client.post("/api/config/load", json={"path": str(file)})
        assert response.status_code == 200
        assert response.json()["source"]["path"] == str(tmp_path / "capture")
        bad = config_dir / "invalid.json"
        bad.write_text("[]")
        assert client.post("/api/config/load", json={"path": str(bad)}).status_code == 422


@pytest.mark.parametrize(
    "mode,channels", [("pd", 1), ("pd", 4), ("fmcw", 1), ("fmcw", 4), ("pd_300mhz", 4)]
)
def test_product_source_matrix_and_reopened_results(tmp_path, mode, channels):
    """PD/FMCW、单/多通道与完整 300 MHz 基准走同一保存回放及历史入口。"""
    from pathlib import Path

    if mode == "pd":
        config = small_config()
    else:
        config = load_config(Path(__file__).parents[2] / f"examples/configs/{mode}.toml")
    config["array"]["n_elements"] = channels
    config["processor"]["max_detections"] = 2
    root = tmp_path / "runs"
    with TestClient(create_app(root)) as client:
        identity, first = run_job(client, config)
        config["source"] = {"kind": "recorded", "path": first["capture"], "block_pulses": 3}
        replay, _ = run_job(client, config)
    with TestClient(create_app(root)) as client:
        view = client.get(f"/api/runs/{identity}/results/0").json()
        assert view["input_shape"][0] == channels
        report = client.post(
            "/api/compare",
            json={"left": identity, "right": replay, "left_index": 0, "right_index": 0},
        )
        assert report.status_code == 200, report.text
        assert report.json()["rdm_max_abs_difference"] == 0
        if channels == 1:
            assert not report.json()["left"]["snapshot"]["angles_deg"]
        if mode == "pd_300mhz":
            assert np.diff(view["range_m"])[0] >= 0.2498  # 大图可能仅做显示抽样。
            stored = np.load(root / identity / "cpi_000000/range_axis_m.npy")
            assert np.diff(stored)[0] == pytest.approx(299792458 / (2 * 6e8))
        snapshot = json.loads((root / replay / "config_snapshot.json").read_text())
        assert snapshot["source"]["path"] == first["capture"]
