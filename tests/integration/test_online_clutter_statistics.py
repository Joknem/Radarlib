"""在线虚警与未知目标数统计实验的协议和图形验收。"""

import runpy
from pathlib import Path


def test_online_clutter_statistics_reports_quality_gate_and_clutter(tmp_path):
    """实验必须保留相同观测分支、质量门配置和逐帧虚警诊断。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/54_online_clutter_statistics.py")
    )
    report = module["run_experiment"](
        tmp_path / "clutter",
        trials=8,
        frames=12,
        clutter_mean=2.0,
        drop_rate=0.15,
        seed=20261027,
    )
    assert report["schema_version"] == 1
    assert report["trials"] == 8
    assert report["frames"] == 12
    assert set(report["configs"]) == {"legacy_birth", "quality_gated"}
    assert report["configs"]["quality_gated"]["birth_ratio_db"] == 6.0
    assert report["configs"]["quality_gated"]["clutter_penalty"] == 10.0
    for branch in report["means"].values():
        assert len(branch["clutter_count"]) == 12
        assert len(branch["coverage"]) == 12
        assert all(value >= 0 for value in branch["false_tracks"])
    assert sum(report["means"]["quality_gated"]["clutter_count"]) > sum(
        report["means"]["legacy_birth"]["clutter_count"]
    )
    assert (tmp_path / "clutter/online-clutter-statistics.png").stat().st_size > 10_000
