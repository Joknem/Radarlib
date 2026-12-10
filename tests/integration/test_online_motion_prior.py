"""在线因果先验、启动快拍和检查点恢复的端到端验收。"""

import runpy
from pathlib import Path


def test_online_prior_uses_previous_cpi_and_restores_state(tmp_path):
    example = runpy.run_path(str(Path(__file__).parents[2] / "examples/49_online_motion_prior.py"))
    report = example["run_experiment"](tmp_path / "online")
    assert report["input_shape"] == [8, 256, 671]
    assert report["cpi_count"] == 8
    assert report["bootstrap_count"][:5] == [4, 4, 4, 4, 4]
    assert report["aligned_count"][5:] == [1, 0, 1]
    assert any(report["ambiguous_track_count"])
    assert report["resumed_cpis"] == 4
    assert report["resumed_equal"] is True
    assert "下一 CPI" in report["causal_rule"]
    assert (tmp_path / "online" / "online-motion-prior.png").stat().st_size > 10_000
