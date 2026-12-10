"""交叉目标关联歧义的图形与检查点验收。"""

import runpy
from pathlib import Path


def test_crossing_association_diagnostic_example(tmp_path):
    """示例必须保留歧义事件、数据形状和恢复一致性。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/50_track_association_ambiguity.py")
    )
    report = module["run_experiment"](tmp_path / "crossing")
    assert report["measurement_shape"] == [9, 2, 2]
    assert report["ambiguity_counts"][:3] == [0, 2, 2]
    assert report["restored_equal"] is True
    assert (tmp_path / "crossing/track-association-ambiguity.png").stat().st_size > 10_000
