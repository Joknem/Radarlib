"""历史二阶矩的数学边界：逐帧公共相位、样本加权与禁止重复取样。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import HistorySnapshotSelector, SpatialHistoryFrame, SpatialHistoryWindow


def frames():
    """不同列数用于独立验证按样本加权，避免把每帧等权平均当成全体二阶矩。"""
    rng = np.random.default_rng(2026)
    result = []
    for i, k in enumerate((2, 3, 4)):
        x = rng.normal(size=(4, k, 2)) + 1j * rng.normal(size=(4, k, 2))
        result.append(
            SpatialHistoryFrame(
                i,
                x,
                np.ones(x.shape, bool),
                np.arange(k),
                i * 10 + np.arange(k),
                float(i * 10),
                float(i * 10 + k - 1),
            )
        )
    return result


def test_column_weighted_second_moment_and_per_frame_common_phase():
    observed = frames()
    selection = [
        dict(frame_id=f.frame_id, column_indices=f.column_indices.tolist()) for f in observed
    ]
    x = SpatialHistoryWindow(tuple(observed), (5, 9), "continuous", ()).read(5, selection)
    expected = sum(f.data[:, :, 0] @ f.data[:, :, 0].conj().T for f in observed) / 9
    np.testing.assert_allclose(x @ x.conj().T / 9, expected, atol=1e-14)
    changed = [
        replace(f, data=f.data * np.exp(1j * phase))
        for f, phase in zip(observed, [0.3, -1.9, 2.1], strict=True)
    ]
    y = SpatialHistoryWindow(tuple(changed), (5, 9), "continuous", ()).read(5, selection)
    np.testing.assert_allclose(y @ y.conj().T / 9, expected, atol=1e-14)
    assert x.shape == (4, 9) and not x.flags.writeable


def test_invalid_history_and_duplicate_columns_are_never_filled_as_valid_zero():
    observed = frames()
    mask = observed[1].validity.copy()
    mask[0, 0, 0] = False
    observed[1] = replace(observed[1], validity=mask)
    window = SpatialHistoryWindow(tuple(observed), (5, 9), "continuous", ())
    selection = [
        dict(frame_id=f.frame_id, column_indices=f.column_indices.tolist()) for f in observed
    ]
    assert window.read(5, selection) is None
    assert window.read(9, selection).shape == (4, 9)
    for bad in [
        [selection[0], selection[0]],
        [dict(frame_id=0, column_indices=[0, 0])],
        [dict(frame_id=0, column_indices=[2])],
        [dict(frame_id=99, column_indices=[0])],
    ]:
        with pytest.raises(ValueError):
            window.read(9, bad)
    with pytest.raises(ValueError):
        SpatialHistoryWindow((observed[0], observed[0]), (5, 9), "continuous", ())


def test_configuration_and_restored_history_are_validated():
    for kwargs in [
        {},
        {"range_indices": (2, 1)},
        {"range_indices": (1,), "history_cpis": 1},
        {"range_indices": (1,), "max_age_s": 0},
        {"range_indices": (1,), "discontinuity": "guess"},
    ]:
        with pytest.raises(ValueError):
            HistorySnapshotSelector(**kwargs)
