"""在线关联漏检统计实验的分母、形状和失败保留验收。"""

import runpy
from pathlib import Path


def test_online_association_statistics_keeps_same_observation_branches(tmp_path):
    """统计报告必须同时保留最近邻和 MHT 的身份、覆盖、歧义和航迹数量。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/53_online_association_statistics.py")
    )
    report = module["run_experiment"](tmp_path / "association", trials=8, frames=11, seed=20261027)
    assert report["trials"] == 8
    assert report["schema_version"] == 2
    assert report["frames"] == 11
    assert report["drop_rates"] == [0.0, 0.2, 0.4]
    assert set(report["branches"]) == {"nearest_neighbor", "finite_mht"}
    assert report["branch_config"]["finite_mht"]["confirmation_hits"] == 2
    assert report["branch_config"]["finite_mht"]["tentative_max_misses"] == 1
    assert report["branch_config"]["finite_mht"]["miss_penalty"] == 2.0
    assert report["branch_config"]["finite_mht"]["birth_penalty"] == 10.0
    for branch in report["branches"].values():
        for row in branch.values():
            probability = row["probabilities"]["identity_switch_trial"]
            assert probability["trials"] == 8
            assert 0 <= probability["rate"] <= 1
            assert row["mean_coverage"] >= 0
            assert row["mean_ambiguous_frames"] >= 0
            assert row["mean_track_count"] >= 0
    assert len(report["records"]["finite_mht"]["0.4"]["records"]) == 8
    assert (tmp_path / "association/online-association-statistics.png").stat().st_size > 10_000
