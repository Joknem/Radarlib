"""规模验收必须验证真实状态恢复，且不能把输出损坏记录为性能成功。"""

import json
import runpy
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def experiment():
    return runpy.run_path(Path(__file__).parents[2] / "examples/42_record_scale.py")


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_stateful_interval_and_reblocked_results(experiment, tmp_path, mode):
    """两体制使用同一完整观测，重切块后验证 MTI、历史、点迹与航迹摘要。"""
    generated = experiment["generate"](tmp_path, mode, 8)
    assert generated["pulses"] == 256
    assert generated["physical_duration_s"] == pytest.approx(256 * 32e-6)
    assert generated["record_bytes"] > generated["index_bytes"] > 0
    assert not (tmp_path / "capture/INCOMPLETE").exists()
    replay = experiment["replay"]
    baseline = replay(tmp_path, 8, "baseline", 127, 2)
    assert baseline["checked_cpis"] == 8
    prepared = replay(tmp_path, 8, "seed_cache", 127, 2)
    warm = replay(tmp_path, 8, "uncached", 3, 2)
    cached = replay(tmp_path, 8, "cached", 17, 2)
    assert prepared["products_equal"] and prepared["cache_bytes"] > 0
    assert warm["products_equal"] and cached["products_equal"]
    assert warm["requested"] == cached["requested"] == [6, 8]
    assert warm["metrics"]["warmup_cpis"] == 6
    assert warm["metrics"]["restored_cpis"] == 0
    assert cached["metrics"]["warmup_cpis"] == 0
    assert cached["metrics"]["restored_cpis"] == 6
    assert cached["metrics"]["restore_direct_s"] > 0
    assert cached["metrics"]["emitted_cpis"] == 2
    spec = tmp_path / "timed-cached.json"
    spec.write_text(
        json.dumps({"branch": "cached", "cpis": 8, "block_pulses": 31, "cache_interval": 2})
    )
    experiment["worker"](spec)
    measured = json.loads(spec.with_suffix(".report.json").read_text())
    assert measured["status"] == "completed" and measured["products_equal"]
    assert min(measured["cost_parts_s"].values()) >= 0
    assert sum(measured["cost_parts_s"].values()) == pytest.approx(measured["wall_s"])
    # 损坏参考摘要不能被记录为成功，保留原始观测供诊断。
    original = tmp_path / "baseline-products.json"
    hashes = json.loads(original.read_text())
    hashes["6"] = "0" * 64
    original.write_text(json.dumps(hashes))
    with pytest.raises(AssertionError, match="CPI 6"):
        replay(tmp_path, 8, "cached", 17, 2)


def test_worker_preserves_failure_and_releases_monitor(experiment, tmp_path):
    """错误保留在报告，不生成 completed；监测线程在异常后也必须释放。"""
    import threading

    spec = tmp_path / "missing.json"
    spec.write_text(
        json.dumps({"branch": "uncached", "cpis": 8, "block_pulses": 3, "cache_interval": 2})
    )
    before = {t.ident for t in threading.enumerate()}
    with pytest.raises(FileNotFoundError):
        experiment["worker"](spec)
    report = json.loads(spec.with_suffix(".report.json").read_text())
    assert report["status"] == "failed"
    assert "FileNotFoundError" in report["error"]
    assert report["sampled_peak_rss_bytes"] >= report["baseline_rss_bytes"]
    assert sum(report["cost_parts_s"].values()) == pytest.approx(report["wall_s"])
    assert {t.ident for t in threading.enumerate()} == before
