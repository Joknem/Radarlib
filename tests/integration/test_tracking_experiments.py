"""跟踪、检查点恢复和独立试验记录的行为验收。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from radarforge import PlanarTracker
from radarforge.config import build_run
from radarforge.experiments import monte_carlo, parameter_grid


def detection(x, y):
    """按真实量测定义构造极坐标，不暴露目标标识给跟踪器。"""
    return SimpleNamespace(
        range_m=float(np.hypot(x, y)), azimuth_deg=float(np.rad2deg(np.arctan2(y, x)))
    )


def test_crossing_tracks_missing_and_restore():
    """双目标交叉、一次漏检和 JSON 恢复，保持 ID 与预测连续。"""
    tracker = PlanarTracker(
        measurement_std_m=0.5, acceleration_std_mps2=0.05, confirmation_hits=3, max_misses=3
    )
    for index in range(12):
        points = [
            detection(100 + 2 * index, -12 + 2 * index),
            detection(125 - 2 * index, 12 - 2 * index),
        ]
        output = tracker.update(points, float(index))
    assert len(output) == 2 and all(t.status == "confirmed" for t in output)
    np.testing.assert_allclose(output[0].velocity_mps, [2, 2], atol=0.05)
    np.testing.assert_allclose(output[1].velocity_mps, [-2, -2], atol=0.05)
    restored = PlanarTracker.restore(json.loads(json.dumps(tracker.snapshot())))
    original_missing = tracker.update([], 12.0)
    restored_missing = restored.update([], 12.0)
    assert original_missing == restored_missing
    assert all(t.status == "coasting" for t in original_missing)
    tracker.update([], 13.0)
    assert tracker.update([], 14.0) == ()
    with pytest.raises(ValueError, match="递增"):
        restored.update([], 12.0)


def test_crossing_assignment_reports_ambiguity_and_restores_diagnostics():
    """交叉附近保留 Kalman 更新，但把近代价关联标成 ambiguous。"""
    tracker = PlanarTracker(
        measurement_std_m=1.0,
        acceleration_std_mps2=0.1,
        confirmation_hits=1,
        association_ambiguity_margin=0.5,
    )
    outputs = []
    for index in range(3):
        outputs.append(
            tracker.update(
                [
                    detection(100 + 2 * index, -4 + 2 * index),
                    detection(108 - 2 * index, 4 - 2 * index),
                ],
                float(index),
            )
        )
    assert any(item.association_status == "ambiguous" for item in outputs[1])
    snapshot = json.loads(json.dumps(tracker.snapshot()))
    restored = PlanarTracker.restore(snapshot)
    expected = tracker.update(
        [detection(106, 2), detection(102, -2)],
        3.0,
    )
    actual = restored.update(
        [detection(106, 2), detection(102, -2)],
        3.0,
    )
    assert expected == actual


def test_configured_geometry_uses_common_source_and_processor():
    """三维场景通过同一配置、数据源和 RadarRun，未引入第二套后端。"""
    config = {
        "source": {"kind": "simulation", "block_pulses": 7},
        "radar": {
            "mode": "pd",
            "fc_hz": 1e10,
            "bandwidth_hz": 2e6,
            "pulse_width_s": 8e-6,
            "pri_s": 32e-6,
            "n_pulses": 32,
            "fs_adc_hz": 8e6,
            "n_fast_samples": 160,
        },
        "array": {"n_elements": 4, "spacing_m": 299792458 / 1e10 / 2},
        "targets": [{"trajectory": {"position_m": [300, 40, 0]}}],
        "geometry": {"model": "wideband"},
        "processor": {"max_detections": 4},
        "run": {"cpi_pulses": 16},
        "tracking": {"confirmation_hits": 1},
    }
    run = build_run(config)
    results = list(run.iter_results())
    assert len(results) == 2
    assert results[0].tracks
    assert results[0].range_profiles.calibration["array_model"] == "wideband"
    assert run.processor.config.group_detections


def test_trials_preserve_failures_and_seeds():
    """每次独立试验有可复现种子；失败不能作为零误差进入均值。"""
    calls = []

    def experiment(seed):
        calls.append(seed)
        if len(calls) == 2:
            raise ValueError("可控失败")
        return {"error": np.random.default_rng(seed).normal()}

    report = monte_carlo(experiment, trials=4, seed=5)
    assert report["failed_trials"] == 1
    assert report["summary"]["error"]["n_trials"] == 3
    assert len(set(calls)) == 4
    calls.clear()
    repeat = monte_carlo(experiment, trials=4, seed=5)
    assert repeat["summary"] == report["summary"]
    assert list(parameter_grid({"a": [1, 2], "b": [3]})) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]
