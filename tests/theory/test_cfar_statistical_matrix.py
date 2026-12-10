"""CFAR 背景矩阵的随机流、形状和统计分母验收。"""

import numpy as np

from radarforge import CFARMatrixConfig, generate_background, run_cfar_matrix
from radarforge.cfar_statistics import BACKGROUND_MODELS, METHODS


def small_config(**changes):
    """返回适合单元测试的小矩阵；标定样本仍满足 Pfa 的次序统计要求。"""
    values = {
        "shape": (9, 81),
        "training_cells": (1, 5),
        "guard_cells": (1, 1),
        "cut": (4, 40),
        "target_pfa": 0.1,
        "calibration_trials": 32,
        "validation_trials": 8,
        "seed": 19,
    }
    values.update(changes)
    return CFARMatrixConfig(**values)


def test_background_stream_is_reproducible_and_models_have_expected_shape():
    """相同具名随机流必须完全复现，不同背景不能静默退化为同一模型。"""
    values = []
    for model in BACKGROUND_MODELS:
        left = generate_background(model, np.random.default_rng(7), (9, 81), (4, 40))
        right = generate_background(model, np.random.default_rng(7), (9, 81), (4, 40))
        np.testing.assert_array_equal(left, right)
        assert left.shape == (9, 81)
        assert np.isfinite(left).all() and np.all(left >= 0)
        values.append(left)
    assert any(not np.array_equal(values[0], value) for value in values[1:])


def test_matrix_keeps_method_and_independent_trial_denominators():
    """三种算法共享背景配置，但每个方法保留自己的标定与完整图分母。"""
    report = run_cfar_matrix(small_config())
    assert report["methods"] == list(METHODS)
    assert report["background_models"] == list(BACKGROUND_MODELS)
    for model in report["background_models"]:
        entry = report["models"][model]
        assert set(entry["methods"]) == set(METHODS)
        for method in METHODS:
            branch = entry["methods"][method]
            summary = branch["summary"]
            assert branch["validation"]["trials"] == 8
            assert summary["h0_cut_false_alarm"]["trials"] == 8
            assert summary["h0_map_false_alarm_fraction"]["n_trials"] == 8
            assert summary["h1_cut_detection"]["trials"] == 8
            assert branch["threshold_scale"] > 0
        for method in METHODS:
            assert entry["calibration"][method]["n_trials"] == 32
            assert entry["calibration"][method]["stream"] == "calibration"


def test_trimmed_matrix_does_not_reuse_ca_calibration():
    """Trimmed 的门限倍率必须独立估计，不能复制 CA 的统计身份。"""
    report = run_cfar_matrix(small_config(seed=23))
    for model in report["background_models"]:
        calibration = report["models"][model]["calibration"]
        assert calibration["Trimmed"]["stream"] == "calibration"
        assert calibration["Trimmed"]["threshold_scale"] > 0
        assert calibration["Trimmed"]["threshold_scale"] != calibration["CA"]["threshold_scale"]
