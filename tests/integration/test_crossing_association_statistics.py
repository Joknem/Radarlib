"""交叉目标 Monte Carlo 统计示例的独立分母与图形验收。"""

import runpy
from pathlib import Path


def test_crossing_association_statistics_keeps_independent_trials(tmp_path):
    """统计报告必须保留试验数、Wilson 区间和身份切换指标。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/51_crossing_association_statistics.py")
    )
    report = module["run_experiment"](tmp_path / "statistics", trials=16, seed=20261027)
    assert report["schema_version"] == 2
    assert report["trials"] == 16
    assert report["measurement_shape_per_trial"] == [13, 2, 2]
    for branch in report["branches"].values():
        assert branch["probabilities"]["identity_switch_trial"]["trials"] == 16
        assert 0 <= branch["probabilities"]["identity_switch_trial"]["rate"] <= 1
        offline = branch["probabilities"]["offline_identity_switch_trial"]
        assert offline["trials"] == 16
        assert offline["rate"] == 0
        assert branch["mean_offline_identity_switches"] == 0
    assert len(report["records"]["guarded_margin_0.5"]) == 16
    assert all(
        record["metrics"]["offline_status"] in {"resolved", "ambiguous"}
        for record in report["records"]["guarded_margin_0.5"]
    )
    assert (tmp_path / "statistics/crossing-association-statistics.png").stat().st_size > 10_000
