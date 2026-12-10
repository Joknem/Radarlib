"""双目标观测先验注册表和可替换测角步骤的端到端验收。"""

import json
import runpy
from pathlib import Path


def test_two_target_prior_bank_reuses_observation_and_replaces_angle(tmp_path):
    """同一复数距离像应产生相同先验选择计数和可审计角度谱。"""
    example = runpy.run_path(str(Path(__file__).parents[2] / "examples/48_motion_prior_bank.py"))
    report = example["run_experiment"](tmp_path / "bank")
    assert report["input_shape"] == [8, 256, 671]
    assert report["first_pass_cpis"] == report["second_pass_cpis"] == 8
    assert len(report["prior_bank"]["track_ids"]) == 2
    assert report["selection_counts"]["music"] == report["selection_counts"]["bartlett"]
    assert report["representative_cell"]["music_spectrum_shape"] == [301]
    assert report["representative_cell"]["bartlett_spectrum_shape"] == [301]
    saved = json.loads((tmp_path / "bank" / "report.json").read_text())
    assert saved["data_semantics"]["snapshots"].startswith("(channel, selected_pulse)")
    assert (tmp_path / "bank" / "motion-prior-bank.png").stat().st_size > 10_000
