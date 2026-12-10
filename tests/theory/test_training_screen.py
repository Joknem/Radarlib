"""训练一致性筛选的独立矩阵反例与统计边界，不以图形外观代替验收。"""

import numpy as np
import pytest

from radarforge import NoiseReferenceUnavailable, TrainingScreen


def cells():
    """五格同背景、一格高功率、一格等功率但空间结构改变。"""
    return np.array(
        [x * np.eye(4) for x in (1, 1.05, 0.95, 1.02, 0.98, 20)] + [np.diag([4, 0, 0, 0])],
        dtype=complex,
    )


@pytest.mark.parametrize("factor", [1e-200, 1.0, 1e200])
def test_power_and_equal_trace_shape_are_separately_screened(factor):
    selected, diagnostic = TrainingScreen("trim").select(cells() * factor, list(range(7)), 64)
    np.testing.assert_array_equal(selected, [True] * 5 + [False] * 2)
    assert diagnostic["power_rejected_indices"] == [5]
    assert diagnostic["shape_rejected_indices"] == [6]
    assert diagnostic["shape_distance"][6] == pytest.approx(np.sqrt(0.75))
    assert diagnostic["power_deviation_db"][5] == pytest.approx(10 * np.log10(20))
    assert diagnostic["calibrated_probability"] is None


def test_unitary_channel_basis_and_training_order_invariance():
    rng = np.random.default_rng(19)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    original = cells()
    order = rng.permutation(7)
    transformed = q @ original[order] @ q.conj().T
    mask, report = TrainingScreen("trim").select(transformed, order, 64)
    assert set(order[mask]) == set(range(5))
    assert set(report["rejected_indices"]) == {5, 6}


def test_reject_excessive_trim_and_data_shortage_are_different():
    with pytest.raises(NoiseReferenceUnavailable) as failure:
        TrainingScreen().select(cells(), list(range(7)), 64)
    assert failure.value.status == "inconsistent_training"
    with pytest.raises(NoiseReferenceUnavailable) as failure:
        TrainingScreen("trim", max_rejected_fraction=0.1).select(cells(), list(range(7)), 64)
    assert failure.value.status == "excessive_training_rejection"
    with pytest.raises(NoiseReferenceUnavailable) as failure:
        TrainingScreen("trim").select(cells(), list(range(7)), 8)
    assert failure.value.status == "insufficient_training"
    with pytest.raises(NoiseReferenceUnavailable) as failure:
        TrainingScreen().select(np.zeros((4, 3, 3)), list(range(4)), 64)
    assert failure.value.status == "degenerate_training"


def test_shared_contamination_is_not_identifiable_from_training_alone():
    # 全部训练区携带相同定向分量时，没有外部信息就无法证明背景是干净的。
    polluted = np.eye(4) + 10 * np.ones((4, 4))
    selected, report = TrainingScreen().select(np.tile(polluted, (5, 1, 1)), list(range(5)), 64)
    assert selected.all() and report["status"] == "consistent"
    assert report["contamination_proven_absent"] is False


def test_homogeneous_noise_rejection_in_independent_trials():
    successes = 0
    for seed in range(128):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(6, 8, 64)) + 1j * rng.normal(size=(6, 8, 64))
        matrices = x @ x.conj().transpose(0, 2, 1) / 64
        accepted, _ = TrainingScreen().select(matrices, list(range(6)), 64)
        successes += int(accepted.all())
    assert successes >= 125


def test_configuration_and_matrix_errors_are_not_local_data_failures():
    for args in [
        {"policy": "guess"},
        {"max_power_deviation_db": 0},
        {"max_shape_distance": np.inf},
        {"min_training_cells": 2},
        {"min_cell_snapshots": True},
        {"max_rejected_fraction": 0.5},
    ]:
        with pytest.raises(ValueError):
            TrainingScreen(**args)
    with pytest.raises(ValueError, match="Hermitian"):
        TrainingScreen().select(cells() + 1j, list(range(7)), 64)
    with pytest.raises(ValueError, match="半正定"):
        TrainingScreen().select(-cells(), list(range(7)), 64)
