"""CFAR 成本实验必须使用相同观测，检查舍入字段及其他完整产品。"""

import json
import runpy
import threading
from pathlib import Path

import pytest


@pytest.mark.parametrize("profile", ["wide-pd", "wide-fmcw"])
def test_cfar_comparison_checks_whole_pipeline_and_releases_failures(tmp_path, profile):
    """真实 300 MHz 短采集；损坏参考摘要时必须失败并释放工作线程。"""
    examples = Path(__file__).parents[2] / "examples"
    original = runpy.run_path(examples / "44_long_capture.py")
    comparison = runpy.run_path(examples / "45_cfar_cost.py")
    generated = tmp_path / "generated"
    generated.mkdir()
    request = generated / "task.json"
    request.write_text(
        json.dumps(
            dict(profile=profile, cpis=4, branch="baseline", block_pulses=29, budget_mib=2048)
        )
    )
    original["worker"](request)
    reference = tmp_path / "reference.jsonl"
    for mode, algorithm in [
        ("replay", "direct"),
        ("replay", "rectangles"),
        ("simulation", "rectangles"),
    ]:
        folder = tmp_path / f"{mode}-{algorithm}"
        folder.mkdir()
        request = folder / "task.json"
        request.write_text(
            json.dumps(
                dict(
                    profile=profile,
                    mode=mode,
                    algorithm=algorithm,
                    cpis=4,
                    capture=str(generated / "capture"),
                    reference=str(reference),
                    write_reference=algorithm == "direct",
                )
            )
        )
        comparison["worker"](request)
        result = json.loads(request.with_suffix(".report.json").read_text())
        assert result["status"] == "completed" and result["checked_cpis"] == 4
        assert result["products_equal"] and result["max_relative_threshold_error"] < 3e-14
        assert result["excluding_verification_s"] + result["verification_s"] == pytest.approx(
            result["wall_s"]
        )
        assert sum(result["cost_parts_s"].values()) == pytest.approx(result["wall_s"])
        assert min(result["cost_parts_s"].values()) >= 0
    rows = reference.read_text().splitlines()
    rows[0] = json.dumps({"cpi": 0, "sha256": "0" * 64})
    reference.write_text("\n".join(rows) + "\n")
    before = {t.ident for t in threading.enumerate()}
    with pytest.raises(AssertionError, match="非舍入字段不同"):
        comparison["worker"](tmp_path / "replay-rectangles/task.json")
    assert {t.ident for t in threading.enumerate()} == before
    assert (
        json.loads((tmp_path / "replay-rectangles/task.report.json").read_text())["status"]
        == "failed"
    )
