"""在线有限多假设关联的可视化与统计协议验收。"""

import runpy
from pathlib import Path

from tests.integration.test_spatial_history import capture
from tests.integration.test_spatial_pipeline import processor

from radarforge import MemorySource, MultiHypothesisPlanarTracker, RadarRun


def test_online_mht_example_reports_shapes_budget_and_switches(tmp_path):
    """示例必须保留形状、路径预算、歧义帧和身份切换诊断。"""
    module = runpy.run_path(str(Path(__file__).parents[2] / "examples/52_online_mht_crossing.py"))
    report = module["run_experiment"](tmp_path / "online-mht", frames=9, seed=20261027)
    assert report["measurement_shape"] == [9, 2, 2]
    assert report["mht_track_shape"] == [9, 2]
    assert report["mht_max_hypotheses"] <= 16
    assert report["mht_ambiguous_frames"] >= 1
    assert report["mht_identity_switches"] == 0
    assert (tmp_path / "online-mht/online-mht-crossing.png").stat().st_size > 10_000


def test_online_mht_radar_run_checkpoint_replays_same_tracks(tmp_path):
    """MHT 的全部候选路径进入 RadarRun 检查点，恢复后逐 CPI 结果一致。"""
    block = capture(frames=4)

    def create(**options):
        return RadarRun(
            MemorySource(block, block_pulses=7),
            processor(),
            cpi_pulses=32,
            tracker=MultiHypothesisPlanarTracker(confirmation_hits=1, max_hypotheses=8),
            **options,
        )

    expected = list(create().iter_results())
    checkpoint = tmp_path / "mht-state.json"
    pending = create(checkpoint_path=checkpoint).iter_results()
    next(pending)
    pending.close()
    resumed = list(create(resume_from=checkpoint).iter_results())
    assert len(resumed) == len(expected) - 1
    for reference, actual in zip(expected[1:], resumed, strict=True):
        assert reference.detections == actual.detections
        assert reference.tracks == actual.tracks
