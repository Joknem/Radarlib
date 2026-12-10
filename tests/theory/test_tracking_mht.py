"""在线有限多假设跟踪的因果、歧义和漏检边界测试。"""

import json
from types import SimpleNamespace

import numpy as np

from radarforge import MultiHypothesisPlanarTracker


def _detection(x, y):
    """把二维点转换成跟踪器公开的极坐标检测。"""
    return SimpleNamespace(
        range_m=float(np.hypot(x, y)),
        azimuth_deg=float(np.rad2deg(np.arctan2(y, x))),
    )


def _detection_with_ratio(x, y, ratio_db):
    """附加 CFAR 背景比，模拟真实 Detection 的新生质量。"""
    detection = _detection(x, y)
    detection.background_ratio_db = float(ratio_db)
    return detection


def test_mht_keeps_crossing_id_and_marks_unresolvable_overlap():
    """交叉前后保留逻辑 ID，精确重合帧及其候选路径必须标记歧义。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=1.0,
        acceleration_std_mps2=0.2,
        confirmation_hits=1,
        max_hypotheses=16,
    )
    initial_ids = None
    outputs = []
    for frame in range(13):
        truth = np.asarray(
            [[100 + 4 * frame, -24 + 4 * frame], [148 - 4 * frame, 24 - 4 * frame]],
            dtype=float,
        )
        # 检测列表顺序不是身份；跟踪器只能依赖几何和历史。
        truth = truth[[1, 0]] if frame % 2 else truth
        output = tracker.update([_detection(*point) for point in truth], float(frame))
        outputs.append(output)
        if initial_ids is None:
            initial_ids = {
                int(
                    np.argmin(np.linalg.norm(truth - estimate.position_m, axis=1))
                ): estimate.track_id
                for estimate in output
            }

    assert any(item.association_status == "ambiguous" for item in outputs[6])
    for frame, output in enumerate(outputs):
        truth = np.asarray(
            [[100 + 4 * frame, -24 + 4 * frame], [148 - 4 * frame, 24 - 4 * frame]],
            dtype=float,
        )
        if np.linalg.norm(truth[0] - truth[1]) <= 1.0:
            continue
        for estimate in output:
            truth_id = int(np.argmin(np.linalg.norm(truth - estimate.position_m, axis=1)))
            assert estimate.track_id == initial_ids[truth_id]


def test_mht_keeps_a_missed_track_and_restores_all_hypotheses():
    """一次漏检不应立即新建替代 ID，JSON 检查点恢复后下一帧完全一致。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=0.5,
        acceleration_std_mps2=0.1,
        confirmation_hits=1,
        max_misses=3,
        max_hypotheses=8,
    )
    for frame in range(3):
        tracker.update(
            [
                _detection(100 + 2 * frame, -12 + 2 * frame),
                _detection(125 - 2 * frame, 12 - 2 * frame),
            ],
            float(frame),
        )
    tracker.update([_detection(106, -6)], 3.0)
    snapshot = json.loads(json.dumps(tracker.snapshot()))
    restored = MultiHypothesisPlanarTracker.restore(snapshot)
    detections = [_detection(108, -4), _detection(117, 4)]
    expected = tracker.update(detections, 4.0)
    actual = restored.update(detections, 4.0)
    assert expected == actual
    assert {item.track_id for item in actual} == {1, 2}
    assert any(item.association_status == "missed" for item in actual) is False


def test_mht_drops_unconfirmed_track_after_tentative_miss_limit():
    """未确认航迹采用更短的漏检寿命，避免单帧杂波长期占用路径预算。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=0.5,
        acceleration_std_mps2=0.1,
        confirmation_hits=2,
        tentative_max_misses=1,
        max_misses=3,
        max_hypotheses=4,
    )
    first = tracker.update([_detection(100.0, 0.0)], 0.0)
    assert first[0].status == "tentative"
    assert tracker.update([], 1.0) == ()
    second_birth = tracker.update([_detection(102.0, 0.0)], 2.0)
    assert second_birth[0].track_id == 2


def test_mht_confirmed_track_uses_longer_miss_limit():
    """达到确认门槛后，航迹才允许使用较长的确认态漏检寿命。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=0.5,
        acceleration_std_mps2=0.1,
        confirmation_hits=2,
        tentative_max_misses=1,
        max_misses=3,
        max_hypotheses=4,
    )
    tracker.update([_detection(100.0, 0.0)], 0.0)
    confirmed = tracker.update([_detection(101.0, 0.0)], 1.0)
    assert confirmed[0].status == "confirmed"
    coasting = tracker.update([], 2.0)
    assert coasting[0].status == "coasting"
    assert coasting[0].track_id == confirmed[0].track_id


def test_mht_only_charges_births_that_fit_track_budget():
    """达到 max_tracks 后被丢弃的量测不能虚增路径出生代价。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=0.5,
        acceleration_std_mps2=0.1,
        confirmation_hits=1,
        max_tracks=1,
        max_hypotheses=1,
        birth_penalty=10.0,
    )
    tracker.update([_detection(100.0, 0.0)], 0.0)
    output = tracker.update(
        [_detection(100.0, 0.0), _detection(300.0, 0.0)],
        1.0,
    )
    assert [item.track_id for item in output] == [1]
    assert tracker.snapshot()["hypotheses"][0]["score"] < 1.0


def test_mht_quality_gate_classifies_low_ratio_unmatched_measurement_as_clutter():
    """低于新生质量门的未匹配量测进入 clutter 统计，不占用航迹 ID。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=0.5,
        acceleration_std_mps2=0.1,
        confirmation_hits=1,
        max_tracks=2,
        max_hypotheses=4,
        birth_penalty=2.0,
        clutter_penalty=10.0,
        birth_ratio_db=6.0,
    )
    tracker.update([_detection_with_ratio(100.0, 0.0, 12.0)], 0.0)
    output = tracker.update(
        [
            _detection_with_ratio(102.0, 0.0, 12.0),
            _detection_with_ratio(300.0, 0.0, 2.0),
        ],
        1.0,
    )
    assert [item.track_id for item in output] == [1]
    assert tracker.diagnostics()["birth_count"] == 0
    assert tracker.diagnostics()["clutter_count"] == 1


def test_mht_quality_gate_allows_high_ratio_new_target_and_rejects_clutter():
    """高背景比的新目标允许出生，同时低背景比虚警被保留为 clutter。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=0.5,
        acceleration_std_mps2=0.1,
        confirmation_hits=1,
        max_tracks=3,
        max_hypotheses=4,
        birth_penalty=2.0,
        clutter_penalty=10.0,
        birth_ratio_db=6.0,
    )
    tracker.update([_detection_with_ratio(100.0, 0.0, 12.0)], 0.0)
    output = tracker.update(
        [
            _detection_with_ratio(102.0, 0.0, 12.0),
            _detection_with_ratio(300.0, 0.0, 2.0),
            _detection_with_ratio(150.0, 0.0, 12.0),
        ],
        1.0,
    )
    assert {item.track_id for item in output} == {1, 2}
    assert tracker.diagnostics()["birth_count"] == 1
    assert tracker.diagnostics()["clutter_count"] == 1
    restored = MultiHypothesisPlanarTracker.restore(json.loads(json.dumps(tracker.snapshot())))
    future = [
        _detection_with_ratio(103.0, 0.0, 12.0),
        _detection_with_ratio(301.0, 0.0, 2.0),
    ]
    assert tracker.update(future, 2.0) == restored.update(future, 2.0)
    assert tracker.diagnostics() == restored.diagnostics()


def test_mht_clutter_action_enumeration_is_bounded():
    """大量候选量测时，出生/杂波组合枚举受路径预算限制。"""
    tracker = MultiHypothesisPlanarTracker(
        measurement_std_m=0.5,
        acceleration_std_mps2=0.1,
        confirmation_hits=1,
        max_tracks=8,
        max_hypotheses=4,
        max_assignment_candidates=4,
        birth_penalty=2.0,
        clutter_penalty=1.0,
        birth_ratio_db=0.0,
    )
    tracker.update([_detection_with_ratio(100.0, 0.0, 12.0)], 0.0)
    detections = [_detection_with_ratio(102.0, 0.0, 12.0)] + [
        _detection_with_ratio(200.0 + 3.0 * index, 0.0, 12.0) for index in range(20)
    ]
    tracker.update(detections, 1.0)
    assert tracker.diagnostics()["hypothesis_count"] <= 4
