"""异常退出的恢复分支：保留原文件、确认前缀、可重复执行及同观测续算。"""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from tests.integration.test_continuous_receiver import geometry
from tests.integration.test_direct_checkpoint import assert_equal

import radarforge.recovery as recovery
from radarforge import (
    FrontendRecordedSource,
    RadarRun,
    RecordedSource,
    StreamingSimulationSource,
    recover_checkpoint,
)
from radarforge.checkpoint import decode_state
from radarforge.config import DEFAULT_CONFIG, build_run


def file_hashes(directory):
    """完整记录字节指纹，验证恢复前后原文件和半写后缀都不变。"""
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


def interrupted(root, mode="pd", fault="full"):
    """运动几何、连续接收和四个保存边界；在第二块后形成有效检查点。"""
    root.mkdir()
    radar, scene, front, noise = geometry(mode)
    record = root / "records"
    record.mkdir()

    def source(base=record, size=3):
        return StreamingSimulationSource(
            radar,
            scene,
            frontend=front,
            noise=noise,
            noise_seed=31,
            block_pulses=size,
            record_boundary=base / "range",
            record_frontend={name: base / name for name in ("noise", "mixing", "receiver")},
        )

    expected = list(
        RadarRun(
            StreamingSimulationSource(
                radar, scene, frontend=front, noise=noise, noise_seed=31, block_pulses=12
            ),
            cpi_pulses=4,
        ).iter_results()
    )
    checkpoint = root / "state.json"
    src = source()
    iterator = RadarRun(src, cpi_pulses=4, checkpoint_path=checkpoint).iter_results()
    first = next(iterator)
    assert_equal(expected[0], first)
    saved = checkpoint.read_bytes()
    if fault in {"full", "mixed", "completed"}:
        if fault == "completed":
            list(iterator)
            checkpoint.write_bytes(saved)
        else:
            src.read()
    iterator.close()
    if fault == "range_partial":
        (record / "range" / "00000002_data.npy").write_bytes(b"\x93NUMPY\x00partial")
    if fault == "frontend_partial":
        chunk = record / "mixing" / "chunk_00000002"
        chunk.mkdir()
        (chunk / "INCOMPLETE").write_text("崩溃时尚未完成")
        (chunk / "array_00000000.npy").write_bytes(b"partial-iq")
    if fault in {"index_torn", "mixed"}:
        for name in ("range", "noise", "mixing", "receiver"):
            index = record / name / ("blocks.jsonl" if name == "range" else "chunks.jsonl")
            if fault == "mixed":
                lines = index.read_bytes().splitlines(keepends=True)
                index.write_bytes(b"".join(lines[:2]) + lines[2][:17])
            else:
                with index.open("ab") as stream:
                    stream.write(b'{"half":\xff')
    return checkpoint, expected, source


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize(
    "fault", ["full", "range_partial", "frontend_partial", "index_torn", "mixed", "completed"]
)
def test_recovery_branch_retains_every_original_byte_and_replays_identically(tmp_path, mode, fault):
    """各种后缀不影响已确认前缀；恢复包含所有边界、未消费 IQ 和连续状态。"""
    original = tmp_path / "original"
    checkpoint, expected, factory = interrupted(original, mode, fault)
    before = file_hashes(original)
    branch = tmp_path / "branch"
    report = recover_checkpoint(checkpoint, branch)
    assert report["status"] == "ready"
    assert report["processed_pulses"] == 4 and report["acquired_pulses"] == 6
    assert len(report["records"]) == 4
    saved = decode_state(json.loads(Path(report["checkpoint"]).read_text())["acquisition"])
    assert saved["source"]["next_pulse"] == 6
    run = RadarRun(
        factory(branch, 1),
        cpi_pulses=4,
        resume_from=report["checkpoint"],
        checkpoint_path=branch / "continued.json",
    )
    actual = list(run.iter_results())
    for a, b in zip(expected[1:], actual, strict=True):
        assert_equal(a, b)
    assert run.metrics["restore_prefix_s"] == 0
    for source in [
        RecordedSource(branch / "range", block_pulses=2),
        *[
            FrontendRecordedSource(branch / name, block_pulses=5)
            for name in ("noise", "mixing", "receiver")
        ],
    ]:
        for a, b in zip(expected, RadarRun(source, cpi_pulses=4).iter_results(), strict=True):
            assert_equal(a, b)
    assert file_hashes(original) == before
    # 已使用的分支重试仅返回报告，不能再次把索引回滚到原检查点。
    branch_before = file_hashes(branch)
    assert recover_checkpoint(checkpoint, branch) == report
    assert file_hashes(branch) == branch_before


@pytest.mark.parametrize("point", ["copy", "commit"])
def test_interrupted_recovery_retries_without_resetting_original_or_ready_branch(
    tmp_path, monkeypatch, point
):
    """复制中途或最终提交前再次失败，恢复分支可重试；未提交分支不能启动。"""
    checkpoint, expected, factory = interrupted(tmp_path / "original", fault="mixed")
    before = file_hashes(tmp_path / "original")
    branch = tmp_path / "branch"
    copy_real, write_real = recovery._copy_verified, recovery._json_write
    calls = []

    def copying(*args):
        calls.append(args[0])
        if len(calls) == 5:
            raise OSError("模拟复制中断")
        return copy_real(*args)

    def writing(path, value):
        if Path(path).name == "recovery.json" and value.get("status") == "ready":
            raise OSError("模拟提交中断")
        return write_real(path, value)

    monkeypatch.setattr(
        recovery,
        "_copy_verified" if point == "copy" else "_json_write",
        copying if point == "copy" else writing,
    )
    with pytest.raises(OSError, match="中断"):
        recover_checkpoint(checkpoint, branch)
    assert json.loads((branch / "recovery.json").read_text())["status"] == "copying"
    if point == "commit":
        with pytest.raises(ValueError, match="尚未完整提交"):
            RadarRun(factory(branch), cpi_pulses=4, resume_from=branch / "checkpoint.json").run()
    monkeypatch.setattr(recovery, "_copy_verified", copy_real)
    monkeypatch.setattr(recovery, "_json_write", write_real)
    report = recover_checkpoint(checkpoint, branch)
    if point == "commit":
        assert sum(r["copied_bytes_this_attempt"] for r in report["records"]) == 0
    for a, b in zip(
        expected[1:],
        RadarRun(
            factory(branch), cpi_pulses=4, resume_from=branch / "checkpoint.json"
        ).iter_results(),
        strict=True,
    ):
        assert_equal(a, b)
    assert file_hashes(tmp_path / "original") == before


@pytest.mark.parametrize("damage", ["checkpoint", "index", "array", "symlink"])
def test_damaged_confirmed_prefix_cannot_be_mistaken_for_crash_suffix(tmp_path, damage):
    """确认前缀损坏必须报错，不通过重生仿真样本掩盖已经丢失的实际观测。"""
    checkpoint, _, _ = interrupted(tmp_path / "original")
    if damage == "checkpoint":
        data = json.loads(checkpoint.read_text())
        data["completed_cpis"] = 2
        checkpoint.write_text(json.dumps(data))
    elif damage == "index":
        file = checkpoint.parent / "records/range/blocks.jsonl"
        file.write_bytes(b" " + file.read_bytes())
    else:
        file = checkpoint.parent / "records/range/00000000_data.npy"
        if damage == "array":
            with file.open("ab") as stream:
                stream.write(b"bad")
        else:
            actual = tmp_path / "outside.npy"
            file.rename(actual)
            file.symlink_to(actual)
    before = file_hashes(checkpoint.parent)
    with pytest.raises(ValueError):
        recover_checkpoint(checkpoint, tmp_path / "branch")
    marker = tmp_path / "branch/recovery.json"
    assert not marker.exists() or json.loads(marker.read_text())["status"] != "ready"
    assert file_hashes(checkpoint.parent) == before


def test_recovery_rejects_overlap_foreign_destination_and_small_budget(tmp_path):
    """输出不能混入原记录，也不能接管另一个恢复身份或用户已有目录。"""
    checkpoint, _, _ = interrupted(tmp_path / "original")
    for directory in (checkpoint.parent, checkpoint.parent / "records/range/branch"):
        with pytest.raises(ValueError, match="重叠"):
            recover_checkpoint(checkpoint, directory)
    existing = tmp_path / "user"
    existing.mkdir()
    (existing / "note.txt").write_text("保留")
    with pytest.raises(ValueError, match="已有目标"):
        recover_checkpoint(checkpoint, existing)
    branch = tmp_path / "branch"
    recover_checkpoint(checkpoint, branch)
    different, _, _ = interrupted(tmp_path / "other")
    with pytest.raises(ValueError, match="不同检查点"):
        recover_checkpoint(different, branch)
    checkpoint.write_text(checkpoint.read_text() + " " * 200_000)
    with pytest.raises(ValueError, match="工作区"):
        recover_checkpoint(checkpoint, tmp_path / "tiny", memory_budget_bytes=1024**2)


def test_recovery_lease_excludes_a_second_process(tmp_path):
    """操作系统文件锁避免同一恢复分支被两个进程同时复制；退出后可重新获取。"""
    with recovery._lease(tmp_path):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; from radarforge.recovery import _lease; "
                "import sys;\nwith _lease(Path(sys.argv[1])): print('unexpected')",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
    assert result.returncode != 0 and "另一进程" in result.stderr
    with recovery._lease(tmp_path):
        pass


def test_explicit_reference_scan_does_not_interpret_metadata_as_files():
    """用户元数据可以恰好使用 type/file 键，只有编码节点能引用文件。"""
    from radarforge.frontend_io import _ArrayCodec

    encoded = _ArrayCodec(".").encode({"type": "array", "file": "not-a-file", "sha256": "data"})
    assert list(recovery._encoded_arrays(encoded)) == []


def test_physical_identity_survives_browser_number_roundtrip():
    """JSON 中 10 GHz 的整数/浮点写法等价，数组 dtype 和有意义的数值变化不等价。"""
    from radarforge.checkpoint import configuration_identity

    original = {"frequency": 10e9, "gain": 1 + 0j, "taps": [0.25, np.float64(1.0)]}
    normalized = configuration_identity(original)
    assert normalized == configuration_identity(normalized)
    assert normalized == configuration_identity(
        {"frequency": 10_000_000_000, "gain": 1 + 0j, "taps": [0.25, 1]}
    )
    assert normalized != configuration_identity({**original, "frequency": 10e9 + 1})
    assert configuration_identity(np.array([1], dtype="float64")) != configuration_identity(
        np.array([1], dtype="float32")
    )


def config_for_crash(root):
    """独立进程使用显式配置及全部记录路径，无测试模块插件。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["radar"]["n_pulses"] = 64
    config["processor"]["max_detections"] = 2
    config["source"] = {
        "kind": "simulation",
        "streaming": True,
        "block_pulses": 7,
        "record_boundary": str(root / "range"),
        "record_frontend": {"mixing": str(root / "mixing")},
    }
    config["run"]["checkpoint_path"] = str(root / "state.json")
    return config


def test_earlier_v2_float_identity_restores_without_changing_observations(tmp_path):
    """旧检查点的实数身份保留浮点写法；浏览器兼容修正不能使其失效。"""
    from radarforge.checkpoint import encode_state
    from radarforge.frontend_stream import _hash_value

    original = tmp_path / "original"
    original.mkdir()
    config = config_for_crash(original)
    iterator = build_run(config).iter_results()
    next(iterator)
    iterator.close()
    checkpoint = original / "state.json"
    saved = json.loads(checkpoint.read_text())
    source = decode_state(saved["acquisition"])
    physics = source["source"]["identity"]["physics"]
    physics["radar"]["fields"]["fc_hz"] = float(config["radar"]["fc_hz"])
    for target in physics["scene"]["fields"]["targets"]:
        target["fields"]["complex_scattering"] = {"complex": [1.0, 0.0]}
    saved["acquisition"] = encode_state(source)
    saved.pop("checkpoint_sha256")
    saved["checkpoint_sha256"] = _hash_value(saved)
    checkpoint.write_text(json.dumps(saved))
    report = recover_checkpoint(checkpoint, tmp_path / "branch", configuration=config)
    actual = list(build_run(json.loads(Path(report["configuration"]).read_text())).iter_results())
    config["source"] = {"kind": "simulation", "streaming": True}
    config["run"].pop("checkpoint_path")
    expected = list(build_run(config).iter_results())
    assert_equal(expected[1], actual[0])


@pytest.mark.parametrize("entry", ["cli", "web"])
def test_process_exit_then_product_entry_recovers_to_same_observations(tmp_path, entry):
    """真实 os._exit 丢失进程状态后，通过 CLI 或 HTTP 分支恢复及保存回放。"""
    original = tmp_path / "original"
    original.mkdir()
    config = config_for_crash(original)
    config_file = original / "config.json"
    config_file.write_text(json.dumps(config))
    worker = """from radarforge.config import build_run, load_config
import os, sys
r=build_run(load_config(sys.argv[1])); it=r.iter_results(); next(it)
r.source.read()
os._exit(23)
"""
    exited = subprocess.run([sys.executable, "-c", worker, str(config_file)], timeout=30)
    assert exited.returncode == 23
    before = file_hashes(original)
    baseline_config = copy.deepcopy(config)
    baseline_config["source"] = {"kind": "simulation", "streaming": True, "block_pulses": 3}
    baseline_config["run"].pop("checkpoint_path")
    expected = list(build_run(baseline_config).iter_results())
    branch = tmp_path / "branch"
    if entry == "cli":
        from radarforge.cli import main

        assert (
            main(
                [
                    "recover",
                    str(original / "state.json"),
                    "--output",
                    str(branch),
                    "--config",
                    str(config_file),
                ]
            )
            == 0
        )
        assert main(["run", str(branch / "resume.json")]) == 0
        output = branch / "run"
    else:
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from radarforge.webapp import create_app

        with TestClient(create_app(tmp_path / "web")) as client:
            response = client.post(
                "/api/recovery",
                json={
                    "checkpoint": str(original / "state.json"),
                    "destination": str(branch),
                    "configuration": config,
                },
            )
            assert response.status_code == 200, response.text
            response = client.post("/api/runs", json=response.json()["configuration"])
            assert response.status_code == 200, response.text
            identity = response.json()["id"]
            with client.websocket_connect(f"/api/runs/{identity}/events") as ws:
                while True:
                    state = ws.receive_json()
                    if state["status"] in {"completed", "failed"}:
                        break
            assert state["status"] == "completed", state
            output = Path(state["output"])
    np.testing.assert_array_equal(np.load(output / "cpi_000001/rdm.npy"), expected[1].rdm.data)
    assert file_hashes(original) == before
    assert not (branch / "range/INCOMPLETE").exists()
    assert not (branch / "mixing/INCOMPLETE").exists()
